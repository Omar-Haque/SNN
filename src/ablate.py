"""Ablation harness: accuracy AND runtime for each runtime hypothesis.

Every hypothesis is a flag of one configurable network (AblNet), so a config differs from its parent by exactly one thing.

  Equivalent-by-construction changes (accuracy should not move, runtime should):
    H1 where_mask       torch.where instead of v[mask] = E_rest
    H2 inh_sum          lateral inhibition by sum instead of a 400x400 matmul
    H3 eval_precompute  evaluation computes all input currents in one matmul
    H4 fused            STDP written with fewer passes over the 400x784 weights (equal up to float rounding)
  Dynamics-changing changes (accuracy and runtime both matter):
    N1 norm='batch'     normalize weights once per presentation instead of after every update
    N2 stdp_every=k     apply STDP every k steps from the accumulated interactions
    N3 T=250            shorter presentation
    N4 B=128            larger batch (with and without lr x4)
  Diagnostics:
    norm='none'         no weight normalization at all
    learn=False         no STDP and no theta update (runtime floor; accuracy of an untrained network)

Data: --data digits (sklearn 8x8 digits, resized to 20x20 and padded to 28x28; offline surrogate) or --data mnist
(torchvision; needs a download, not testable in the sandbox this was written in).
Poisson spikes are drawn with torch.rand(...) < 0.1 * pixel (same distribution as spikegen.rate).
"""
import argparse, ast, json, math, statistics, sys, time
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

N_NEURONS = 400


@dataclass(frozen=True)
class Cfg:
    name: str
    inh_sum: bool = False          # H2
    where_mask: bool = False       # H1
    eval_precompute: bool = False  # H3
    fused: bool = False            # H4
    norm: str = "step"             # 'step' | 'batch' | 'none'
    stdp_every: int = 1            # N2
    T: int = 350                   # N3
    B: int = 32                    # N4
    lr_scale: float = 1.0
    learn: bool = True


def make_configs() -> list[Cfg]:
    base = Cfg("base (original)")
    h1 = replace(base, name="+H1 where", where_mask=True)
    h2 = replace(base, name="+H2 inh-sum", inh_sum=True)
    h12 = replace(base, name="+H1+H2", where_mask=True, inh_sum=True)
    h123 = replace(h12, name="+H1+H2+H3 eval", eval_precompute=True)
    fast = replace(h123, name="fast = +H1..H4", fused=True)
    return [
        base, h1, h2, h12, h123, fast,
        replace(fast, name="fast + N1 norm/batch", norm="batch"),
        replace(fast, name="fast + N2 stdp/5 steps", stdp_every=5),
        replace(fast, name="fast + N1 + N2", norm="batch", stdp_every=5),
        replace(fast, name="fast + N3 T=250", T=250),
        replace(fast, name="fast + N4 B=128", B=128),
        replace(fast, name="fast + N4 B=128, lr x4", B=128, lr_scale=4.0),
        replace(fast, name="diag: no normalization", norm="none"),
        replace(fast, name="diag: no learning", learn=False),
    ]


ACC_EQUIVALENT = {"+H1 where", "+H2 inh-sum", "+H1+H2", "+H1+H2+H3 eval"}


class AblNet:
    def __init__(self, cfg: Cfg, device: torch.device):
        self.cfg, self.dev = cfg, device
        N = N_NEURONS
        self.theta_base, self.theta_plus = -52.0, 0.05
        self.theta_decay = math.exp(-1.0 / 1e7)
        self.E_rest, self.decay = -65.0, math.exp(-1.0 / 100)
        self.w_max, self.lr_plus, self.lr_minus = 1.0, 1e-2 * cfg.lr_scale, 1e-4 * cfg.lr_scale
        self.decay_x = self.decay_y = math.exp(-1.0 / 20.0)
        self.inh = 200.0
        W = torch.empty(N, 784).uniform_(0.01, 0.3)
        self.W = (W * (78.4 / W.sum(dim=1, keepdim=True))).to(device)
        self.theta = (torch.ones(N) * self.theta_base).to(device)
        self.inh_matrix = (torch.ones(N, N) * self.inh).fill_diagonal_(0.0).to(device)

    def _normalize(self):
        self.W.mul_(78.4 / self.W.sum(dim=1, keepdim=True))

    def _stdp(self, Sp, X, Y, I, B):
        W = self.W
        if self.cfg.fused:
            A_lhs = Sp.t() * (self.lr_plus / B)
            P = (Y.t() * (self.lr_minus / B)) @ I
            S = torch.addmm(P, A_lhs, X)
            A = A_lhs @ X
            W.addcmul_(W, S, value=-1.0)
            W.add_(A, alpha=self.w_max)
        else:
            post = torch.matmul(Sp.t(), X) / B
            pre = torch.matmul(Y.t(), I) / B
            W.add_(self.lr_plus * post * (self.w_max - W) - self.lr_minus * pre * W)
        W.clamp_(min=0.0, max=self.w_max)
        if self.cfg.norm == "step":
            self._normalize()

    @torch.no_grad()
    def present(self, spikes: torch.Tensor, learning: bool) -> torch.Tensor:
        """spikes [T, B, 784] -> total spike count per neuron [B, N]."""
        c = self.cfg
        T, B, _ = spikes.shape
        N, dev = N_NEURONS, self.dev
        learning = learning and c.learn
        v = torch.full((B, N), self.E_rest, device=dev)
        prev = torch.zeros(B, N, device=dev)
        x_tr = torch.zeros(B, 784, device=dev)
        y_tr = torch.zeros(B, N, device=dev)
        counts = torch.zeros(B, N, device=dev)
        x_exc_all = None
        if not learning and c.eval_precompute:
            x_exc_all = (spikes.reshape(T * B, 784) @ self.W.t()).view(T, B, N)
        buf = []
        for t in range(T):
            inp = spikes[t]
            x_exc = x_exc_all[t] if x_exc_all is not None else F.linear(inp, self.W)
            if c.inh_sum:
                x_inh = self.inh * (prev.sum(dim=1, keepdim=True) - prev)
            else:
                x_inh = torch.matmul(prev, self.inh_matrix)
            v = self.decay * (v - self.E_rest) + self.E_rest
            if learning:
                self.theta = self.theta_base + (self.theta - self.theta_base) * self.theta_decay
            v = v + (x_exc - x_inh)
            spk = (v >= self.theta).float()
            if c.where_mask:
                v = torch.where(spk > 0, torch.full_like(v, self.E_rest), v)
            else:
                v[spk == 1.0] = self.E_rest
            if learning:
                self.theta = self.theta + (spk.sum(dim=0) * self.theta_plus) / 16
                x_tr = x_tr * self.decay_x + inp
                y_tr = y_tr * self.decay_y + spk
                if c.stdp_every == 1:
                    self._stdp(spk, x_tr, y_tr, inp, B)
                else:
                    buf.append((spk, x_tr, y_tr, inp))
                    if len(buf) == c.stdp_every or t == T - 1:
                        Sp, X, Y, I = (torch.cat([b[i] for b in buf], dim=0) for i in range(4))
                        self._stdp(Sp, X, Y, I, B)
                        buf = []
            prev = spk
            counts += spk
        if learning and c.norm == "batch":
            self._normalize()
        return counts


def poisson(x: torch.Tensor, T: int, gen: torch.Generator) -> torch.Tensor:
    return (torch.rand(T, x.shape[0], 784, generator=gen, device=x.device) < x * 0.1).float()


def load_data(kind: str, device: torch.device, args):
    if kind == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        X = torch.tensor(d.images, dtype=torch.float32).unsqueeze(1) / 16.0           # [n,1,8,8]
        X = F.interpolate(X, size=(20, 20), mode="bilinear", align_corners=False)
        X = F.pad(X, (4, 4, 4, 4)).clamp(0, 1).reshape(-1, 784)                        # centered in 28x28
        y = torch.tensor(d.target)
        g = torch.Generator().manual_seed(1234)
        p = torch.randperm(len(X), generator=g)
        X, y = X[p], y[p]
        n_train = args.n_train or 1024
        n_assign = args.n_assign or n_train
        n_test = args.n_test or (len(X) - n_train)
        Xtr, ytr, Xte, yte = X[:n_train], y[:n_train], X[n_train:n_train + n_test], y[n_train:n_train + n_test]
    else:
        from torchvision import datasets
        tr = datasets.MNIST("./data", train=True, download=True)
        te = datasets.MNIST("./data", train=False, download=True)
        n_train, n_assign, n_test = args.n_train or 10000, args.n_assign or 2000, args.n_test or 1000
        Xtr, ytr = tr.data[:n_train].float().reshape(-1, 784) / 255.0, tr.targets[:n_train]
        Xte, yte = te.data[:n_test].float().reshape(-1, 784) / 255.0, te.targets[:n_test]
    return (Xtr.to(device), ytr.to(device), Xte.to(device), yte.to(device), min(n_assign, len(Xtr)))


def class_counts(net, X, T, gen, bs=128):
    return torch.cat([net.present(poisson(X[i:i + bs], T, gen), learning=False) for i in range(0, len(X), bs)])


def evaluate(net, cfg, data, seed, tag, device):
    Xtr, ytr, Xte, yte, n_assign = data
    egen = torch.Generator(device=device).manual_seed(seed + 10_000 + tag)
    t0 = time.perf_counter()
    c_as = class_counts(net, Xtr[:n_assign], cfg.T, egen)
    ya = ytr[:n_assign]
    rates = torch.stack([c_as[ya == k].mean(0) if (ya == k).any() else torch.zeros(N_NEURONS, device=device)
                         for k in range(10)], dim=1)                                  # [N, 10] mean spikes per class
    assign = rates.argmax(dim=1)
    dead = rates.sum(dim=1) == 0
    A = F.one_hot(assign, 10).float() * (~dead).float().unsqueeze(1)
    c_te = class_counts(net, Xte, cfg.T, egen)
    pred = (c_te @ A).argmax(dim=1)
    eval_s = time.perf_counter() - t0
    return dict(acc=100.0 * (pred == yte).float().mean().item(), dead_neurons=int(dead.sum()),
                spikes_per_img=c_te.sum(1).mean().item(), eval_ms_per_img=1e3 * eval_s / (n_assign + len(Xte)))


def run_one(cfg: Cfg, seed: int, data, epochs: int, eval_at: list[int], device: torch.device) -> dict:
    Xtr = data[0]
    torch.manual_seed(seed)
    net = AblNet(cfg, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    n = (len(Xtr) // cfg.B) * cfg.B
    train_s, traj = 0.0, {}
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(seed * 100 + ep)).to(device)[:n]
        t0 = time.perf_counter()
        for i in range(0, n, cfg.B):
            net.present(poisson(Xtr[perm[i:i + cfg.B]], cfg.T, gen), learning=True)
        train_s += time.perf_counter() - t0
        if ep in eval_at:
            traj[ep] = evaluate(net, cfg, data, seed, ep, device)
    last = traj[max(traj)]
    return dict(config=cfg.name, seed=seed, acc=last["acc"], dead_neurons=last["dead_neurons"],
                spikes_per_img=last["spikes_per_img"], eval_ms_per_img=last["eval_ms_per_img"],
                train_ms_per_img=1e3 * train_s / (epochs * n),
                acc_traj={k: v["acc"] for k, v in traj.items()}, dead_traj={k: v["dead_neurons"] for k, v in traj.items()},
                w_max=net.W.max().item(), theta_mean=net.theta.mean().item())


def selftest(device):
    """base config must equal the original network (snn_simplified.py); fast config must match to rounding."""
    import torch.nn as nn
    src = open("snn_simplified.py").read()
    wanted = [n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name in ("excitatory_neurons", "DiehlAndCookNetwork")]
    ns = {"torch": torch, "nn": nn, "math": math}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "orig", "exec"), ns)
    cfgs = {c.name: c for c in make_configs()}
    ok = True
    for name in ("base (original)", "fast = +H1..H4"):
        torch.manual_seed(0)
        ref = ns["DiehlAndCookNetwork"]().to(device)
        net = AblNet(cfgs[name], device)
        net.W = ref.synapses.weight.data.clone()
        T, B = 350, 32
        g = torch.Generator(device=device).manual_seed(5)
        mism = 0
        for b in range(3):
            x = (torch.rand(B, 784, generator=g, device=device) < 0.19).float() * torch.rand(B, 784, generator=g, device=device)
            sp = poisson(x, T, g)
            ref.reset(B, device)
            cr = torch.zeros(B, N_NEURONS, device=device)
            for t in range(T):
                cr += ref(sp[t])
            cn = net.present(sp, learning=True)
            mism += int((cr != cn).sum())
        dW = (ref.synapses.weight - net.W).abs().max().item()
        dth = (ref.neurons.theta - net.theta).abs().max().item()
        print(f"[selftest] {name:18s}: spike-count mismatches={mism}  max|dW|={dW:.2e}  max|dtheta|={dth:.2e}")
        ok &= (mism == 0 and dW < (1e-12 if name.startswith("base") else 1e-5))
    print("[selftest]", "PASS" if ok else "FAIL")
    return ok


def summarize(rows: list[dict], names: list[str]):
    def ms(xs): return (statistics.mean(xs), statistics.pstdev(xs) if len(xs) > 1 else 0.0)
    by = {n: [r for r in rows if r["config"] == n] for n in names}
    base = by[names[0]]
    bt = statistics.mean(r["train_ms_per_img"] for r in base)
    be = statistics.mean(r["eval_ms_per_img"] for r in base)
    out = ["| config | acc % (mean ± sd) | Δacc vs base (paired) | train ms/img | train speedup | eval ms/img | eval speedup | dead neurons | spikes/img |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n in names:
        rs = by[n]
        if not rs:
            continue
        a, asd = ms([r["acc"] for r in rs])
        d = {r["seed"]: r["acc"] for r in base}
        dd = [r["acc"] - d[r["seed"]] for r in rs if r["seed"] in d]
        dm, dsd = ms(dd) if dd else (float("nan"), 0.0)
        t = statistics.mean(r["train_ms_per_img"] for r in rs)
        e = statistics.mean(r["eval_ms_per_img"] for r in rs)
        out.append(f"| {n} | {a:.1f} ± {asd:.1f} | {dm:+.1f} ± {dsd:.1f} | {t:.1f} | {bt / t:.2f}x | {e:.1f} | {be / e:.2f}x | "
                   f"{statistics.mean(r['dead_neurons'] for r in rs):.0f} | {statistics.mean(r['spikes_per_img'] for r in rs):.0f} |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data", default="digits", choices=["digits", "mnist"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--eval_at", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--n_assign", type=int, default=0)
    ap.add_argument("--n_test", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=None, help="substrings of config names to run (base is always run)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="ablation_results.json")
    args = ap.parse_args()
    dev = torch.device(args.device)
    if args.selftest:
        sys.exit(0 if selftest(dev) else 1)
    cfgs = make_configs()
    if args.only:
        cfgs = [cfgs[0]] + [c for c in cfgs[1:] if any(s in c.name for s in args.only)]
    data = load_data(args.data, dev, args)
    print(f"device={dev} data={args.data} train={len(data[0])} assign={data[4]} test={len(data[2])} epochs={args.epochs} "
          f"threads={torch.get_num_threads()} configs={len(cfgs)} seeds={args.seeds}", flush=True)
    rows = []
    for seed in args.seeds:
        for c in cfgs:
            if c.name in ACC_EQUIVALENT and seed != args.seeds[0]:
                continue   # accuracy-identical to its parent by construction (see --selftest); runtime-only, one seed
            r = run_one(c, seed, data, args.epochs, [e for e in args.eval_at if e <= args.epochs] or [args.epochs], dev)
            rows.append(r)
            print(f"seed {seed} | {c.name:26s} acc={r['acc']:5.1f}  train={r['train_ms_per_img']:5.1f} ms/img  "
                  f"eval={r['eval_ms_per_img']:5.1f} ms/img  dead={r['dead_neurons']}", flush=True)
            json.dump(rows, open(args.out, "w"))
    print("\n" + summarize(rows, [c.name for c in cfgs]))
    print("\nAccuracy trajectory (mean over seeds, %):")
    eps = sorted({int(e) for r in rows for e in r["acc_traj"]})
    print("| config | " + " | ".join(f"epoch {e}" for e in eps) + " |\n| --- |" + " --- |" * len(eps))
    for c in cfgs:
        rs = [r for r in rows if r["config"] == c.name]
        if rs:
            print(f"| {c.name} | " + " | ".join(f"{statistics.mean(r['acc_traj'][str(e)] if str(e) in r['acc_traj'] else r['acc_traj'][e] for r in rs):.1f}" for e in eps) + " |")
