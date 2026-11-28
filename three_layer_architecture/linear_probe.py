"""linear_probe.py -- a SUPERVISED measurement on frozen three-layer networks (curiosity only; the network itself stays
unsupervised and nothing here changes it or its results).

Question: how much digit information do each layer's spike counts carry when they are combined with learned weights, as a
CNN's final linear layer combines its features -- instead of the label vote (each neuron labelled with one digit, all firing
neurons voting) that the network itself uses?

For each run folder given:
  1. rebuild the trained network from run.json / run.npz (layer 1 and 2 templates and thresholds, layer 3 weights and
     thresholds), in its stage-B readout settings (layer 1 / layer 2 readout inhibition, layer-3 k winners if any);
  2. replay it, learning off, on the first --n-train training images, the 1,000 test digits and their ±2 px shifted copies,
     recording every neuron's spike count per image in layers 1, 2 and 3;
  3. fit a multinomial logistic regression (a 10 x N weight table + biases, fitted WITH THE LABELS -- this is the supervised
     part) on log(1 + spike counts), standardised, for: raw pixels (reference), layer 1, layer 2, layer 3. The L2 penalty is
     picked on the last 20 % of the training images (validation);
  4. report test and shifted accuracy per layer, next to the network's own label-vote accuracy (recomputed from the replay as
     a check that the rebuild is right), and write linear_probe.json into the run folder.

    python three_layer_architecture/linear_probe.py <run dir> [<run dir> ...]  [--n-train 10000] [--device auto|cpu|mps|cuda]
    python three_layer_architecture/linear_probe.py --smoke <run dir>             # tiny settings, nothing written: checks the code path

Run folders may be given relative to the current folder or to the repo root. Needs torch (the network replay) like
three_layer.py. The replay takes most of the time (~12,000 images x 350 ms per run).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from torch.utils.data import DataLoader, Subset
from snntorch import spikegen

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "new_architecture_testing" / "snn_multi_layered_unshared"))
sys.path.insert(0, str(HERE))
from multi_layer_unshared import FeatureLayer, DiehlAndCookNetwork, shifted_test_set, train_dataset, test_dataset   # noqa: E402
from three_layer import BlockLayer, ThreeLayerNetwork                                                                 # noqa: E402


def rebuild(run: Path, device: torch.device) -> tuple[ThreeLayerNetwork, dict, np.ndarray]:
    """The trained network of a three_layer.py run, frozen, in its stage-B readout settings."""
    c = json.loads((run / "run.json").read_text()); z = np.load(run / "run.npz")
    l1 = FeatureLayer(c["l1_patch"], c["l1_stride"], c["l1_features"], False, c["l1_theta_plus"], 1e7, False,
                      c["l1_norm"], c["l1_wmax"], 1e-2, 1e-4, float(c["l1_readout_inhibition"]), "sum", wta=bool(c["l1_wta"]))
    l2_rd = c["l2_readout_inhibition"] if c.get("l2_readout_inhibition") is not None else c["l2_inhibition"]
    l2 = BlockLayer(l1.side, l1.F, c["l2_block"], c["l2_stride"], c["l2_features"], c["l2_theta_plus"], 1e7,
                    inhibition_mV=float(l2_rd), wta=bool(c["l2_wta"]))
    skip = bool(c.get("l3_skip"))
    n_in3 = l1.N + l2.N if skip else l2.N
    l3 = DiehlAndCookNetwork(n_in3, c["l3_neurons"], c["l3_theta_plus"], c["l3_inhibition"], 1e7, None, 1.0, 1.0,
                             wta=bool(c["l3_wta"]))
    if c.get("l3_k"): l3.neurons.k_winners = int(c["l3_k"])
    with torch.no_grad():
        l1.W.copy_(torch.tensor(z["W1"], dtype=torch.float32)); l1.theta = torch.tensor(z["th1"], dtype=torch.float32)
        l2.W.copy_(torch.tensor(z["W2"], dtype=torch.float32)); l2.theta = torch.tensor(z["th2"], dtype=torch.float32)
        l3.synapses.weight.copy_(torch.tensor(z["W3"].astype(np.float32))); l3.neurons.theta = torch.tensor(z["th3"], dtype=torch.float32)
    model = ThreeLayerNetwork(l1, l2, l3, skip=skip).to(device)
    model.learn_l1 = model.learn_l2 = model.learn_l3 = False
    return model, c, z["labels"].astype(np.int64)


@torch.no_grad()
def record(model: ThreeLayerNetwork, loader: DataLoader, device: torch.device, steps: int) -> dict:
    """Spike counts per image of every neuron in layers 1-3, plus the pixels and labels, learning off."""
    out: dict = {k: [] for k in ("px", "l1", "l2", "l3", "y")}
    l1, l2, l3 = model.l1, model.l2, model.l3
    for data, y in loader:
        B = data.shape[0]; data = data.to(device)
        sd = spikegen.rate(data * 0.1, num_steps=steps).view(steps, B, 784)   # type: ignore
        model.reset(B, device)
        c1 = torch.zeros(B, l1.N, device=device); c2 = torch.zeros(B, l2.N, device=device); c3 = torch.zeros(B, l3.num_neurons, device=device)
        for t in range(steps):
            s1 = l1(sd[t], learning=False); s2 = l2(s1, learning=False); s3 = l3(model.l3_input(s1, s2), learning=False)
            c1 += s1; c2 += s2; c3 += s3
        out["px"].append(data.view(B, 784).cpu()); out["l1"].append(c1.cpu()); out["l2"].append(c2.cpu()); out["l3"].append(c3.cpu())
        out["y"].append(torch.as_tensor(y).long().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def fit_probe(Xtr: torch.Tensor, ytr: torch.Tensor, evals: dict, lams=(1e-4, 1e-3, 1e-2)) -> dict:
    """Multinomial logistic regression on log(1 + x), standardised with the training statistics. The L2 penalty is chosen on
    the last 20 % of the training rows; returns accuracy (%) on each evaluation set and the chosen penalty."""
    f = lambda X: torch.log1p(X.float())
    Xtr = f(Xtr); n_va = max(1, len(Xtr) // 5)
    mu, sd = Xtr[:-n_va].mean(0), Xtr[:-n_va].std(0).clamp(min=1e-3)
    Z = (Xtr - mu) / sd; Ztr, Zva, yt, yv = Z[:-n_va], Z[-n_va:], ytr[:-n_va], ytr[-n_va:]
    best = None
    for lam in lams:
        torch.manual_seed(0)
        W = torch.zeros(Z.shape[1], 10, requires_grad=True); b = torch.zeros(10, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=300, history_size=20, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); loss = Fn.cross_entropy(Ztr @ W + b, yt) + lam * (W ** 2).sum(); loss.backward(); return loss
        opt.step(closure)
        with torch.no_grad():
            va = float(((Zva @ W + b).argmax(1) == yv).float().mean()) * 100
        if best is None or va > best[0]: best = (va, lam, W.detach().clone(), b.detach().clone())
    va, lam, W, b = best
    res = {"lambda": lam, "validation": va}
    for name, (X, y) in evals.items():
        res[name] = float((((f(X) - mu) / sd @ W + b).argmax(1) == y).float().mean()) * 100
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+"); p.add_argument("--n-train", type=int, default=10000)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"); p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.device != "auto": device = torch.device(a.device)
    elif torch.backends.mps.is_available(): device = torch.device("mps")
    elif torch.cuda.is_available(): device = torch.device("cuda")
    else: device = torch.device("cpu")
    n_tr, n_te = (300, 100) if a.smoke else (a.n_train, 1000)
    print(f"device {device} | {n_tr} training images (last 20 % for validation), {n_te} test digits and their shifted copies")
    for r in a.runs:
        run = Path(r) if Path(r).exists() else REPO / r
        if not (run / "run.npz").exists(): print("skip (no run.npz):", r); continue
        t0 = time.time(); torch.manual_seed(0)
        model, c, labels = rebuild(run, device)
        steps = 25 if a.smoke else int(c["num_steps"])
        bs = 256
        tr = record(model, DataLoader(Subset(train_dataset, range(n_tr)), batch_size=bs), device, steps)
        te = record(model, DataLoader(Subset(test_dataset, range(n_te)), batch_size=bs), device, steps)
        sh = record(model, DataLoader(shifted_test_set(n_te, int(c.get("shift", 2))), batch_size=bs), device, steps)
        # check: the network's own label vote (its stored layer-3 labels) on the replayed test digits
        onehot = torch.zeros(len(labels), 10)
        idx = np.where(labels >= 0)[0]; onehot[torch.as_tensor(idx), torch.as_tensor(labels[idx])] = 1.0
        vote = lambda d: float(((d["l3"] @ onehot).argmax(1) == d["y"]).float().mean()) * 100
        res = {"run": run.name, "n_train": n_tr, "n_test": n_te, "steps": steps, "smoke": bool(a.smoke),
               "label_vote_layer3": {"test": vote(te), "shifted": vote(sh)},
               "run_json_last3_epochs": [c.get("last3_epochs_accuracy"), c.get("last3_epochs_accuracy_shifted")],
               "neurons": {"px": 784, "l1": int(tr["l1"].shape[1]), "l2": int(tr["l2"].shape[1]), "l3": int(tr["l3"].shape[1])},
               "probe": {}}
        for layer in ("px", "l1", "l2", "l3"):
            res["probe"][layer] = fit_probe(tr[layer], tr["y"], {"test": (te[layer], te["y"]), "shifted": (sh[layer], sh["y"])})
        res["minutes"] = (time.time() - t0) / 60
        if not a.smoke: (run / "linear_probe.json").write_text(json.dumps(res, indent=2))   # smoke: print only
        print(f"\n{run.name}  ({res['minutes']:.1f} min)")
        print(f"  network's own label vote (layer 3): {res['label_vote_layer3']['test']:.1f} / {res['label_vote_layer3']['shifted']:.1f} %"
              f"   (run.json, mean of epochs 4-6: {c.get('last3_epochs_accuracy', float('nan')):.1f})")
        for layer, name in (("px", "pixels"), ("l1", "layer 1"), ("l2", "layer 2"), ("l3", "layer 3")):
            q = res["probe"][layer]
            print(f"  linear probe on {name:8s} ({res['neurons'][layer]:5d} inputs): test {q['test']:5.1f} %  shifted {q['shifted']:5.1f} %"
                  f"   (L2 penalty {q['lambda']:g}, validation {q['validation']:.1f} %)")


if __name__ == "__main__":
    main()
