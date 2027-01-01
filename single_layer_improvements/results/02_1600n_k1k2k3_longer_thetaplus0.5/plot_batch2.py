"""Batches 1-2 (single layer, 1,600 neurons): recruitment and accuracy for every combination of k, theta_plus and theta decay.

Reads the run folders of this batch and of batch 1 (../01_batch1_*) and writes
  batch2_runs.csv                    one row per run: settings, final test, when the last untrained neuron was recruited,
                                     neurons recruited / unassigned, threshold at the end, minutes per epoch
  batch2_recruitment_accuracy.png    columns k = 1, 2, 3; top: untrained neurons, bottom: held-out accuracy (snapshots);
                                     colour = theta_plus, line style = theta decay; the final test is printed at each line's end

    python plot_batch2.py            # from this folder (or pass the folder that holds both batch folders)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COL = {0.05: "#0072B2", 0.5: "#D55E00"}          # theta_plus: blue 0.05, vermillion 0.5
STYLE = {"slow": "-", "100k": "--"}               # the script's decay (~914k images) / tau = 100k images


def load(results: Path) -> list:
    runs = []
    for d in sorted(list(results.glob("01_batch1_*/single_n1600*")) + list(results.glob("02_*/single_n1600*"))):
        if not (d / "hijack.npz").exists():
            continue
        j = json.loads((d / "run.json").read_text()); h = np.load(d / "hijack.npz"); s = j["settings"]; f = j["final_test"]
        pts, res, rec = h["points"].astype(float), h["reservoir"], h["recruit"]
        zero = np.flatnonzero(res == 0)
        runs.append(dict(batch=d.parent.name[:2], run=d.name, k=s.get("k") or 1, theta_plus=s["theta_plus"],
                         decay="100k" if s["theta_tau_images"] < 2e5 else "slow", tau_images=round(s["theta_tau_images"]),
                         epochs=j["args"]["epochs"], final_test=round(f["accuracy"], 2), standard_error=round(f["standard_error"], 2),
                         recruitment_ended_at=int(pts[zero[0]]) if len(zero) else None, recruited=int(np.isfinite(rec).sum()),
                         untrained_at_end=int(res[-1]), unassigned_at_end=f["unassigned_neurons"],
                         theta_median_mV=round(j["theta_above_base"]["median"], 1),
                         minutes_per_epoch=round(float(np.mean(j["history"]["epoch_seconds"])) / 60, 1),
                         _pts=pts, _res=res, _ap=np.array(j["history"]["points"], float), _acc=np.array(j["history"]["accuracy"], float)))
    # batch 1's k = 1 (7 epochs) is the same configuration as batch 2's 9-epoch run; keep the longer one
    return [r for r in runs if not (r["batch"] == "01" and r["k"] == 1)]


def figure(runs: list):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4), sharex="col", sharey="row")
    for c, k in enumerate((1, 2, 3)):
        top, bot = axes[0, c], axes[1, c]
        mine = sorted([r for r in runs if r["k"] == k], key=lambda r: (r["theta_plus"], r["decay"]))
        ends = []
        for r in mine:
            kw = dict(color=COL[r["theta_plus"]], linestyle=STYLE[r["decay"]], linewidth=1.3)
            top.plot(r["_pts"] / 1000, r["_res"], **kw)
            bot.plot(r["_ap"] / 1000, r["_acc"], **kw)
            ends.append((r["final_test"], r["_ap"][-1] / 1000, COL[r["theta_plus"]]))
        # final test values, stacked at the right edge so they do not collide
        for i, (v, x, col) in enumerate(sorted(ends, reverse=True)):
            bot.text(0.98, 0.04 + 0.09 * i, f"{v:.1f}", transform=bot.transAxes, ha="right", va="bottom", color=col, fontsize=7)
        top.set_title(f"k = {k}", fontsize=9)
        bot.set_ylim(0, 100)
        bot.set_xlabel("Training images (k)")
    axes[0, 0].set_ylabel("Untrained neurons")
    axes[1, 0].set_ylabel("Held-out accuracy (%)")
    for ax, letter in zip(axes.flat, "abcdef"):
        ax.text(-0.16 if letter in "ad" else -0.06, 1.03, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    handles = [Line2D([], [], color=COL[0.05], label="θ⁺ 0.05"), Line2D([], [], color=COL[0.5], label="θ⁺ 0.5"),
               Line2D([], [], color="0.3", linestyle="-", label="script's decay (~914k images)"),
               Line2D([], [], color="0.3", linestyle="--", label="τ = 100k images")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.005, "numbers at the bottom right: final test (%), 10,000 test images", ha="right", fontsize=6.5, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    return fig


if __name__ == "__main__":
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    runs = load(results)
    keys = [k for k in runs[0] if not k.startswith("_")]
    with open("batch2_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows([{k: r[k] for k in keys} for r in runs])
    fig = figure(runs)
    fig.savefig("batch2_recruitment_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
