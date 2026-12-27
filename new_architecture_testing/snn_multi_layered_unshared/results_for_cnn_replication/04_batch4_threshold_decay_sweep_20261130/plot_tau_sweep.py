"""Batch 4's threshold-decay sweep: tau_sweep.csv and tau_sweep.png in this folder.

Reads every two-layer run of batch 4 and of batch 3 (the tau = 30,000 reference) from their run.json / run.npz, and plots,
against the threshold decay time tau: held-out accuracy (mean of the last 3 epochs' snapshots) and the number of top-layer
neurons that fired on the 1,000 test digits. Needs numpy, pandas, matplotlib.

    python plot_tau_sweep.py
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # results_for_cnn_replication/


def load() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(ROOT / "0[34]_*" / "unshared*" / "run.npz"))):
        d = json.load(open(f.replace("run.npz", "run.json")))
        # MNIST, seed 0, k = 2 or 3, 1,600 or 6,400 neurons (batch 3 also holds controls, seed 1 and Fashion-MNIST runs)
        if (d.get("l2_k") not in (2, 3) or d.get("num_neurons") not in (1600, 6400)
                or d.get("dataset", "mnist") != "mnist" or d.get("seed") != 0):
            continue
        z = np.load(f)
        E = d["num_epochs"]; p, a, s = z["points"], z["accuracy"], z["accuracy_shifted"]
        last3 = p > (E - 3) * 60000
        th = z["theta_snap"][-1]; used = z["sta2_count"] > 0
        rows.append(dict(source="batch " + os.path.basename(os.path.dirname(os.path.dirname(f)))[1],
                         neurons=d["num_neurons"], k=d["l2_k"], tau=int(d["theta_tau"]), epochs=E,
                         acc_last3=float(a[last3].mean()), shifted_last3=float(np.nanmean(s[last3])), best=float(a.max()),
                         used=int(d["test_neurons_fired"]), unmoved=int(z["reservoir_init"][-1]),
                         theta_used_med=float(np.median(th[used]) + 52), spikes_per_img=float(d["test_spikes_per_image"]),
                         purity=d["class_purity_median"], hours=d["minutes"] / 60))
    return pd.DataFrame(rows).sort_values(["neurons", "k", "tau"]).reset_index(drop=True)


def main() -> None:
    df = load()
    df.round(3).to_csv(HERE / "tau_sweep.csv", index=False)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
    col = {2: "#1f5fa8", 3: "#d9822b"}
    taus = [3000, 10000, 30000, 60000, 100000, 200000, 500000, 1500000]
    ticklab = ["3k", "10k", "30k", "60k", "100k", "200k", "500k", "1.5M"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for k in (2, 3):
        s = df[(df.neurons == 1600) & (df.k == k)]
        ax1.plot(s.tau, s.acc_last3, "-o", color=col[k], ms=4, lw=1.6, label=f"1,600 neurons, k = {k}")
        ax2.plot(s.tau, s.used, "-o", color=col[k], ms=4, lw=1.6)
    s64 = df[df.neurons == 6400]
    ax1.plot(s64.tau, s64.acc_last3, "--s", color="#555555", mfc="white", ms=4.5, lw=1.0, label="6,400 neurons, k = 2 (20 epochs)")
    ax2.plot(s64.tau, s64.used, "--s", color="#555555", mfc="white", ms=4.5, lw=1.0)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(taus)); ax.xaxis.set_major_formatter(FixedFormatter(ticklab))
        ax.xaxis.set_minor_locator(NullLocator()); ax.tick_params(axis="x", labelrotation=45)
        ax.set_xlabel("Threshold decay time τ (training images)")
        ax.axvline(30000, color="#bbbbbb", lw=0.8, zorder=0); ax.margins(x=0.04)
    ax1.set_ylim(0, 100); ax1.set_ylabel("Held-out accuracy (%)"); ax1.set_title("Accuracy peaks at τ = 60k–100k")
    ax2.set_ylim(0, 1700); ax2.set_ylabel("Neurons used on test digits"); ax2.set_title("Slower decay recruits more neurons")
    ax1.text(30000, 3, " batch 3", color="#888888", fontsize=7, va="bottom")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.32, 0.12))
    for ax, letter in ((ax1, "a"), (ax2, "b")):
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(HERE / "tau_sweep.png")
    print(df.to_string())


if __name__ == "__main__":
    main()
