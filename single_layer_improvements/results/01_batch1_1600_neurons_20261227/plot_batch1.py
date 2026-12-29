"""Batch 1 (single layer, 1,600 neurons, k = 1 and k = 2): recruitment, hijacking and accuracy on one time axis.

Reads the two run folders next to this script (run.json and hijack.npz) and writes
  batch1_per_epoch.csv              per run and epoch: held-out accuracy (mean of the epoch's snapshots), untrained neurons at
                                    the epoch's end, neurons recruited during it, % of window spikes from neurons recruited
                                    < 10k images ago, hijacker index (mean over the epoch's windows)
  batch1_hijacking_vs_accuracy.png  (a) held-out accuracy, (b) untrained neurons, (c) % of window spikes from young recruits

    python plot_batch1.py                 # from this folder (or pass the folder holding the run folders)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

YOUNG = 10_000           # a neuron recruited less than this many images ago counts as young (as in hypo_1)
IMAGES_PER_EPOCH = 60_000
COLORS = {1: "#0072B2", 2: "#D55E00"}   # k = 1 blue, k = 2 vermillion (colour-blind safe)


def load(base: Path) -> dict:
    runs = {}
    for d in sorted(base.glob("single_n1600*_ep7_seed0_*")):
        j = json.loads((d / "run.json").read_text())
        h = np.load(d / "hijack.npz")
        k = j["args"]["k"] or 1
        pts, ws, rec = h["points"].astype(float), h["spikes"], h["recruit"]
        young = np.full(len(pts), np.nan)
        for t in range(len(pts)):
            tot = ws[t].sum()
            if tot > 0:
                age = pts[t] - np.where(rec <= pts[t], rec, np.nan)
                young[t] = 100.0 * ws[t][(~np.isnan(age)) & (age < YOUNG)].sum() / tot
        res = h["reservoir"]
        zero = np.flatnonzero(res == 0)
        runs[k] = dict(name=d.name, pts=pts, reservoir=res, index=h["index"], young=young, recruit=rec,
                       acc_p=np.array(j["history"]["points"], float), acc=np.array(j["history"]["accuracy"], float),
                       final=j["final_test"]["accuracy"], exhausted=float(pts[zero[0]]) if len(zero) else None)
    return runs


def per_epoch(runs: dict) -> list:
    rows = []
    for k, r in sorted(runs.items()):
        for e in range(1, 8):
            lo, hi = (e - 1) * IMAGES_PER_EPOCH, e * IMAGES_PER_EPOCH
            mw = (r["pts"] > lo) & (r["pts"] <= hi)
            ma = (r["acc_p"] > lo) & (r["acc_p"] <= hi)
            recd = r["recruit"]
            rows.append({"k": k, "epoch": e,
                         "held_out_accuracy_pct": round(float(r["acc"][ma].mean()), 1),
                         "untrained_at_epoch_end": int(r["reservoir"][mw][-1]),
                         "recruited_in_epoch": int(((recd > lo) & (recd <= hi)).sum()),
                         "young_share_pct": round(float(np.nanmean(r["young"][mw])), 1),
                         "hijacker_index": round(float(np.nanmean(r["index"][mw])), 3)})
    return rows


def figure(runs: dict):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.6), sharex=True)
    a, b, c = axes
    for k, r in sorted(runs.items()):
        col, lab = COLORS[k], f"k = {k}"
        a.plot(r["acc_p"] / 1000, r["acc"], color=col, linewidth=1.4, label=f"{lab}: snapshots (1,000 test images)")
        a.plot([420], [r["final"]], marker="o", markersize=6, color=col, linestyle="none", clip_on=False)
        a.annotate(f"{r['final']:.1f}", (420, r["final"]), xytext=(6, 0), textcoords="offset points", va="center",
                   color=col, fontsize=8, annotation_clip=False)
        b.plot(r["pts"] / 1000, r["reservoir"], color=col, linewidth=1.6, label=lab)
        c.plot(r["pts"] / 1000, r["young"], color=col, linewidth=1.2, label=lab)
    ex = runs.get(2, {}).get("exhausted")
    for ax in axes:
        for e in range(1, 7):
            ax.axvline(e * IMAGES_PER_EPOCH / 1000, color="0.88", linewidth=0.6, zorder=0)
        if ex is not None:
            ax.axvline(ex / 1000, color=COLORS[2], linestyle=":", linewidth=1.0)
    a.axhline(91.9, color="0.4", linestyle="--", linewidth=0.8)
    a.text(5, 91.9, "Diehl & Cook, 1,600 neurons: 91.9", fontsize=8, color="0.3", va="bottom")
    a.set_ylim(0, 100); a.set_ylabel("Held-out accuracy (%)")
    a.plot([], [], marker="o", color="0.3", linestyle="none", label="final test (10,000 test images)")
    a.legend(loc="lower right", fontsize=8, frameon=False)
    b.set_ylim(0, 1650); b.set_ylabel("Untrained neurons\n(of 1,600)")
    if ex is not None:
        b.text(ex / 1000 + 6, 60, f"k = 2: none left\nat {ex / 1000:.0f}k images", fontsize=8, color=COLORS[2], va="bottom")
    b.legend(loc="upper right", fontsize=8, frameon=False)
    c.set_ylim(0, 100); c.set_ylabel("% of window spikes from\nneurons recruited < 10k ago")
    c.set_xlabel("Training images (thousands; grey lines: epochs)")
    c.set_xlim(0, 420)
    for ax, letter in zip(axes, "abc"):
        ax.text(-0.11, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    runs = load(base)
    rows = per_epoch(runs)
    with open("batch1_per_epoch.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fig = figure(runs)
    fig.savefig("batch1_hijacking_vs_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
