# 02 — batch 2: three mechanisms for parts, and k winners followed up (2026-11-28)

Submitted from two scripts that write into this folder: `unity/submit_multi_layer.sh` (two-layer jobs, `c2_*`) and
`unity/submit_three_layer.sh` (three-layer jobs, `t2_*`, run folders starting `3L_`).
Both scripts now hold a later batch; this batch's versions: `git show 72e6026:unity/submit_multi_layer.sh` and
`git show 72e6026:unity/submit_three_layer.sh`.

## Purpose
Batch 1 (`../01_batch1_several_winners_6ep_20261127/`) found two things:
- **k = 2–3 winners per image in layer 2 is the best two-layer network so far:** 89.2 / 88.7 % on seed 0, against 85.3 % for one
  winner. One seed.
- **But no parts:** every layer-2 neuron still learned a whole digit (class purity 0.87–1.00). The k winners are the k
  best-matching prototypes, usually of the same digit, and each learns from the whole image: they compete for the image, not
  for its parts.

This batch does two things at once.

**A. Follow the k-winner lead** (accuracy):
1. Replicate k = 2 and 3 on MNIST, seeds 1 and 2, plus a third seed of the one-winner baseline.
2. Try k = 2 and 3 on Fashion-MNIST with input normalisation (one winner: 72.9 / 73.3 %, batch 8).
3. Try k = 2 and 3 in the **three-layer network's layer 3** (new `--l3-k`), on its best configuration (batch 3's
   `tl3_a2r4_b3s1`: 86.0 %, one seed), and run that configuration's second seed.

**B. Three mechanisms that make neurons compete for the image's inputs** (parts):
1. **Explaining away** (new `--l2-explain`, with k winners, two-layer layer 2). When a neuron wins an image it "claims" the
   input lines its template covers (its weights scaled so the strongest is 1). Every other neuron then receives only the
   unclaimed part of the input, so the next winner is the neuron that best matches *the rest of the image*. Each winner learns
   from what the *other* winners leave. If one prototype explains the whole digit, the image gets one winner; if a template
   covers only part of it, another neuron is drawn to the remainder — the route by which parts can form.
2. **Learned lateral inhibition** (new `--l2-lat-lr`, two-layer layer 2). After every batch, the inhibition between two
   neurons grows in proportion to how often they fired on the same image, and shrinks slowly toward zero otherwise
   (anti-Hebbian, after Földiák 1990; target: ~5 of 400 neurons per image). It starts from soft inhibition (20 or 8 mV), where
   several neurons share each image. Neurons that keep firing together come to inhibit each other, which pushes them toward
   different images or different parts.
3. **Local receptive fields at the top** (three-layer network, large layer-2 blocks). Layer 2 blocks of 5×5, 7×7 or 9×9
   layer-1 windows (15–23 px) with 25–96 features each: every neuron sees one region of the image, so it can only learn a
   part, and the neurons of a block compete only with each other. **"Layer 2 alone"** — layer 2 scored as the output layer at
   the end of stage A2, every block's winner voting — is this local top layer's accuracy, with no whole-image layer at all.
   Layer 3 is then trained on top as usual, to see whether larger parts make a better input for it.

## References (mean of the snapshots of epochs 4–6, held-out / shifted ±2 px)
| network | seed | accuracy |
|---|---|---|
| two layers, one winner (MNIST) | 0 / 1 | 85.3 / 56.5 · 87.3 / 57.4 |
| two layers, k = 2 / k = 3 (batch 1) | 0 | 89.2 / 60.8 · 88.7 / 59.0 |
| two layers, one winner, Fashion-MNIST + input normalisation | 0 / 1 | 72.9 / 53.3 · 73.3 / 53.6 |
| three layers, best (`tl3_a2r4_b3s1`) | 0 | 86.0 / 56.6 |
| three layers, layer 2 alone with 5×5 blocks × 16 (batch 1) | 0 | 67.4 (end of stage A2) |
| single layer | 0 | 85.6 / 60.6 |

## Configuration
Two-layer jobs: MNIST (unless noted), 6 epochs, θ decay τ 30k, snapshots every 200 batches, and the best two-layer network
(`--stride 2 --l1-readout-inhibition 8 --l1-wta --l2-wta --l2-drive 0.36 --l2-lr-mult 10`). Three-layer jobs: `three_layer.py`
defaults plus the flags below. 6-h limit (two-layer), 10 h (explaining away, three-layer).

| job | change | seed |
|---|---|---|
| **A1** `c2_bs2` | one winner (baseline) | 2 |
| `c2_k2s1` / `c2_k2s2` | k = 2 | 1 / 2 |
| `c2_k3s1` / `c2_k3s2` | k = 3 | 1 / 2 |
| **A2** `c2_fk2` / `c2_fk2s1` | Fashion-MNIST + `--input-norm`, k = 2 | 0 / 1 |
| `c2_fk3` / `c2_fk3s1` | Fashion-MNIST + `--input-norm`, k = 3 | 0 / 1 |
| **A3** `t2_best_s1` | three layers, `--l1-a2-inhibition 200 --l2-readout-inhibition 4 --l2-stride 1` (best) | 1 |
| `t2_k2` / `t2_k2s1` | the same + `--l3-k 2` | 0 / 1 |
| `t2_k3` / `t2_k3s1` | the same + `--l3-k 3` | 0 / 1 |
| **B1** `c2_ea2` / `c2_ea3` / `c2_ea5` / `c2_ea10` | `--l2-explain` with k = 2 / 3 / 5 / 10 | 0 |
| `c2_ea5s1` | k = 5 + explaining away | 1 |
| **B2** `c2_lat5` / `c2_lat20` | `--inhibition 20 --l2-lat-lr 5` / `20` | 0 |
| `c2_l20i8` | `--inhibition 8 --l2-lat-lr 20` (start softer: more co-firing to learn from) | 0 |
| `c2_l20p5` | `--inhibition 20 --l2-lat-lr 20 --l2-lat-target 0.005` (sparser target: ~2 neurons per image) | 0 |
| **B3** `t2_lrf5` | layer-2 blocks 5×5 windows (15 px), stride 2 → 16 blocks × 25 features | 0 |
| `t2_lrf7` | 7×7 windows (19 px), stride 2 → 9 blocks × 48 | 0 |
| `t2_lrf7f96` | 7×7, 9 blocks × 96 | 0 |
| `t2_lrf9` | 9×9 windows (23 px), stride 1 → 9 blocks × 48 | 0 |
| `t2_lrf7k2` | 7×7 × 48, plus k = 2 in layer 3 | 0 |

All B3 jobs also use `--l1-a2-inhibition 200 --l2-readout-inhibition 4 --l2-examples 60000`.

New in the code: `--l2-explain`, `--l2-lat-lr` / `--l2-lat-target` / `--l2-lat-max` (`multi_layer_unshared.py`); `--l3-k`, and class
purity for layers 2 and 3 (`l2_class_purity_median`, `l3_class_purity_median` in run.json; `class_counts2/3` in run.npz) in
`three_layer.py`. The learned inhibition matrix is saved as `inh2` in run.npz.

## What to watch
- **Parts:** two-layer runs: F16 and `class_purity_median` (one winner: 1.00; parts: well below 1, F16 shows partial
  digits). Three-layer runs: F6 (what each layer-2 neuron fires for, per block) and `l2_class_purity_median`; F7 and
  `l3_class_purity_median` for layer 3.
- **Explaining away:** how many winners an image actually gets (`test_distinct_per_image`): if one prototype explains
  everything, the residual may be too weak for a second neuron to reach threshold, and the run behaves like one winner.
- **Learned inhibition:** whether it settles into a few neurons per image that cover different parts, or simply learns the
  baseline's "one winner per image" back (`distinct_snap` over training; the matrix `inh2`).
- **Local receptive fields:** "layer 2 alone" (the local top layer's accuracy) against batch 1's 67.4 % with 5×5 blocks × 16
  and against the two-layer 85–89 %; then layer 3's accuracy on top.
- **k follow-ups:** do 89.2 / 88.7 % hold on seeds 1–2; does k help on Fashion-MNIST and in layer 3?

## Run and summarise
The new mechanisms have not run under torch yet, so run both smoke sets first:
```bash
bash unity/submit_multi_layer.sh smoke     # on your own computer: the 18 two-layer configurations, tiny settings
bash unity/submit_three_layer.sh smoke     # the 10 three-layer configurations
bash unity/submit_multi_layer.sh           # on Unity: 18 jobs
bash unity/submit_three_layer.sh           # on Unity: 10 jobs
python new_architecture_testing/snn_multi_layered_unshared/summarize_multi_layer.py \
    --results new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication       # two-layer runs
python three_layer_architecture/summarize_three_layer.py --prefix three_layer_ \
    --results new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication       # three-layer runs
```

## Results (Unity, 2026-11-28)

Mean of the snapshots of epochs 4–6, held-out / shifted ±2 px. "Neurons per digit" = distinct top-layer neurons that fire per
test digit; "purity" = median share of a neuron's test spikes that come from its top digit (~1 = one-digit prototype). All 28
jobs finished (1.9–3.7 h). `C2_sta_comparison.png` in this folder shows what layer-2 neurons fire for in seven of the two-layer
runs.

### A. The k-winner lead

| network | one winner | k = 2 | k = 3 |
|---|---|---|---|
| two layers, MNIST, seeds 0 / 1 / 2 | 85.3 · 87.3 · 85.2 (mean **85.9** / 56.6) | 89.2 · 89.1 · 88.6 (mean **89.0** / 60.1) | 88.7 · 88.0 · 88.2 (mean **88.3** / 58.7) |
| two layers, Fashion-MNIST + input norm., seeds 0 / 1 | 72.9 · 73.3 (mean **73.1** / 53.5) | 74.2 · 74.9 (mean **74.6** / 56.4) | 76.0 · 76.2 (mean **76.1** / 57.7) |
| three layers (best config.), layer-3 k, seeds 0 / 1 | 86.0 · 85.2 (mean **85.6** / 56.9) | 87.2 · 87.0 (mean **87.1** / 56.8) | 85.7 · 85.2 (mean **85.5** / 54.1) |

(Seed-0 MNIST values for one winner / k = 2 / k = 3 are from batch 1, seed 1 one winner from batch 6, Fashion-MNIST one winner
from batch 8, three-layer seed 0 one winner from three-layer batch 3.)

- **k = 2 replicates: 89.0 % over three seeds** (spread 0.6), +3.1 over one winner's 85.9 — the best two-layer network so far,
  ahead of the single layer (85.6) on every seed. Shifted: 60.1 vs 56.6, level with the single layer (60.6); the gap is
  unchanged (~29), so the shift gain follows the centred gain. k = 3 replicates too (88.3), a little below k = 2.
- **On Fashion-MNIST, k = 3 is the better choice:** 76.1 % (+3.0 over one winner), shifted 57.7 (+4.2), and 4.7 points above the
  single layer (71.1 / 71.6). k = 2 gives 74.6.
- **In the three-layer network, k = 2 in layer 3 helps** (87.1 %, +1.5, two seeds) — the best three-layer result without a skip
  connection — and it puts layer 3's silent neurons to work (26–32 of 400 never fire on the test digits, against 85–93). k = 3
  does not help (85.5) and costs 3 points on shifted digits. Even so, three layers (87.1) stay below two layers with the same
  rule (89.0).

### B. Parts

| job | mechanism | epochs 4–6 | neurons per digit | spikes per digit | purity |
|---|---|---|---|---|---|
| *reference* `c2_bs2` / `c2_k2s1` | one winner / k = 2 | 85.2 · 89.1 | 1.0 · 2.0 | 9.2 · 13.4 | 1.00 · 1.00 |
| `c2_ea2` / `c2_ea3` | explaining away, k = 2 / 3 | 86.6 · 88.2 | 1.8 · 2.2 | 6.9 · 6.4 | 1.00 · 0.96 |
| `c2_ea5` / `c2_ea5s1` | explaining away, k = 5 | 87.8 · 87.1 | 2.3 · 2.3 | 6.3 · 6.4 | 0.95 · 0.97 |
| `c2_ea10` | explaining away, k = 10 | 87.9 (k = 10 alone: 71.9) | 2.3 | 6.5 | 0.97 |
| `c2_lat5` | learned inhibition, rate 5 | 86.7 | 4.5 | 10.3 | **0.74** |
| `c2_lat20` | learned inhibition, rate 20 | 82.2 (86.0 in epoch 3) | 4.5 | 9.4 | **0.54** |
| `c2_l20i8` | rate 20, starting at 8 mV | 81.5 | 4.4 | 9.4 | **0.59** |
| `c2_l20p5` | rate 20, target ~2 neurons per digit | 88.5 | 1.8 | 9.0 | 0.91 |

| three-layer job | layer-2 blocks | layer 2 alone (local top layer) | layer-2 purity | layer 3 on top |
|---|---|---|---|---|
| *reference* `t2_best_s1` | 3×3 windows (11 px) × 16, stride 1 | 64.4 | 0.28 | 85.2 |
| `t2_lrf5` | 5×5 (15 px) × 25, stride 2 | **69.3** / 48.7 | 0.33 | 82.4 |
| `t2_lrf7` / `t2_lrf7f96` / `t2_lrf9` / `t2_lrf7k2` | 7×7 or 9×9 (19–23 px) | *not trained (see below)* | – | 74.3–78.6 |

- **None of the three mechanisms produced parts in a whole-image layer.**
  - **Explaining away limits itself.** Whatever k allows, digits get only ~2 winners: once one or two prototypes have
    claimed their lines, too little input is left for a third neuron to reach threshold. The winners are still whole digits
    (purity 0.95–1.00). Its one benefit: it makes a large k safe — k = 10 gives 87.9 % with explaining away against 71.9 %
    without, because later winners only get the leftover input and so cannot pull other digits' prototypes together.
  - **Learned inhibition lowers purity, but not through parts.** Purity falls to 0.54–0.74, the first runs where it moves
    much — but the least pure neurons (last two rows of `C2_sta_comparison.png`) are blurred whole digits that blend two similar
    classes (5/3, 4/9, 3/8, 7/9), not strokes or loops. Accuracy falls with them (82.2 / 81.5 % at rate 20, still dropping in
    the last epochs). The learned inhibition stayed weak (mean 17 mV, no pair near the 200 mV ceiling). With a sparse target
    (~2 neurons per digit) it behaves like k = 2: 88.5 %, purity 0.91.
  - **Local receptive fields give parts by construction — but they do not classify well alone.** The layer-2 neurons of the
    three-layer network are parts (purity 0.28–0.33: each fires for several digits; F6 shows strokes and loops). Read out on
    their own, every block's winner voting, 15-px blocks reach 69.3 % — above layer 1 alone (67.2) and the batch-1 5×5 × 16
    run (67.4), far below any whole-image layer (85–89 %). A label vote over parts is the weak link: a part does not belong to
    one digit.
- **The 19–23 px blocks never trained.** Layer 2's early stop fired after 5,760 images with all 432 / 864 templates still at
    their initial weights: with 784 inputs per neuron, a template takes longer than five snapshots to move far enough from its
    random start to count as "moved", and the stop rule read the unchanged count as convergence. Their numbers (layer 2 alone
    58–63 %, layer 3 74–79 %) are for random layer-2 templates. Rerunning them needs `--l2-no-early-stop`.

**What this says about the aim.** The network already has the CNN's division of labour: parts in the local layers (layer 2's
blocks in the three-layer network), whole-class units at the top. What it lacks is a way to *classify from parts*. A label vote
over part-neurons gives ~69 %; a whole-image STDP layer on top turns them back into prototypes (and adds nothing over two
layers). The step that remains is the one a CNN takes: a readout that combines parts with learned weights — the trained linear
readout (supervised) on layer 2's spike counts, or an unsupervised layer whose neurons each pool many part-neurons without
becoming a single template.

## Linear probe — a supervised measurement, out of curiosity (2026-11-28)

**Not part of the network**, which stays unsupervised: `three_layer_architecture/linear_probe.py` rebuilds a finished,
frozen three-layer run, replays it on 10,000 training images, the 1,000 test digits and their shifted copies, and fits a
logistic regression *with the labels* (10 × N weights, L2 penalty picked on 2,000 of the training images) on each layer's
spike counts. It measures how much digit information each layer carries when combined with learned weights, as a CNN's
final layer would. Results are in each run folder's `linear_probe.json`. The network's own label vote, re-scored from the
replay, came out within 0–1.4 points of run.json, so the rebuild is right.

| run (seed) | pixels | layer 1 (1,936) | layer 2 | layer 3 (400) | the network's own label vote |
|---|---|---|---|---|---|
| best config., one winner (s0 / s1) | 89.1 / 57.1 | 96.6 / 77.8 · 96.3 / 78.9 | 95.9 / 79.1 · 95.9 / 79.6 | 89.5 / 59.2 · 89.0 / 61.3 | 85.7 / 56.2 · 84.7 / 58.6 |
| best config., layer-3 k = 2 (s0 / s1) | 89.1 / 57.1 | same layer 1 as above | same layer 2 as above | 89.8 / 59.7 · 89.0 / 60.1 | 88.6 / 57.0 · 87.0 / 55.9 |
| 15-px layer-2 blocks (s0) | 89.1 / 57.1 | 96.6 / 77.8 | 94.8 / 74.1 | 86.0 / 55.9 | 82.3 / 52.8 |
| 19-px blocks, untrained layer 2 (s0) | 89.1 / 57.1 | 96.6 / 77.8 | 92.9 / 68.5 | 84.6 / 55.4 | 78.5 / 48.9 |

(held-out / shifted ±2 px, %; runs with the same seed share layers 1 and 2, so their numbers repeat.)

- **The unsupervised features are good: layer 1 read linearly gives 96.6 %**, against 89.1 % for the same readout on raw
  pixels (same 8,000 labelled images), and **78–79 % on shifted digits** — 20 points more than the network's own 56–59 %.
- **Layer 2 adds nothing for a linear readout** (95.9 %, about layer 1's level), though it keeps slightly more on shifted
  digits (79.1–79.6 vs 77.8–78.9).
- **The prototype layer is where the information is lost:** layer 3 read linearly gives 89–90 %, 6–7 points below the layer
  it reads, and its shift tolerance falls back to the pixel level (59–61 %). The label vote loses another 1–4 points on top.
- So the network's limit is not its features but its last step: 400 whole-digit prototypes. Two unsupervised ways to keep
  more of it follow from this: a much larger top layer (Diehl & Cook's network goes from ~87 % with 400 neurons to ~95 % with
  6,400 on pixels; prototypes on these better features may scale further), and k winners there, which already narrowed the
  gap here (layer-3 probe vs vote: 89.8 vs 88.6 with k = 2).
