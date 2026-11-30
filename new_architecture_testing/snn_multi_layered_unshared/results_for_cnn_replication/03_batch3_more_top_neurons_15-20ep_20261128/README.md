# 03 — batch 3: a larger top layer, trained longer (2026-11-28)

Submitted from two scripts that write into this folder: `unity/submit_multi_layer.sh` (two-layer jobs, `c3_*`) and
`unity/submit_three_layer.sh` (three-layer jobs, `t3_*`, run folders starting `3L_`). The two-layer script now holds a later batch; this batch's
version: `git show 1a291b6:unity/submit_multi_layer.sh`. Job emails are off
(`#SBATCH --mail-type=NONE` in `unity/run.sbatch`).

## Purpose
The linear probe in batch 2 (`../02_batch2_parts_and_k_6ep_20261128/README.md`, a supervised measurement only) showed where
the network loses information: layer 1's spike counts, read with learned weights, give 96.6 % (78–79 % on shifted digits),
but the 400-neuron top layer keeps only 89–90 % of it, and the network's own label vote 85–89 %. The top layer's few hundred
whole-digit prototypes are the bottleneck, not the features.

The unsupervised fix this batch tests: **more top-layer neurons**, so the prototypes can cover more of the ways each digit is
written. In Diehl & Cook's original network on pixels, accuracy rises from ~87 % with 400 neurons to ~92 % with 1,600 and
~95 % with 6,400. Here the prototypes are built on layer 1's much better features, with k winners per image.

## Longer training
A large layer needs more passes: each of its neurons wins only a small share of the images. Diehl & Cook trained their
400-, 1,600- and 6,400-neuron networks for 3, 7 and 15 passes over the training set. This batch trains **15 epochs** with
400 and 1,600 neurons and **20 epochs** with 6,400 (our earlier runs: 6). The 400-neuron controls also get 15 epochs, so all
sizes are compared at equal training, and the comparison metric is the mean of the snapshots of the **last 3 epochs**
(13–15 or 18–20) instead of epochs 4–6. The per-epoch curve (F1, `epoch` line in each run's README) shows whether even this
is still too short.

## Two changes to the evaluation, needed for large layers
- **20,000 labelling images** (new `--assign-images`; until now 2,000). Each output neuron is labelled with the digit it fires
  for most on these images. With 6,400 neurons and 2 winners per image, 2,000 images give at most 4,000 winner slots, so most
  neurons would never be labelled.
- **Snapshots every 900 batches** (28,800 images; until now 200). Labelling on 20,000 images at every snapshot is expensive;
  this still gives ~6 snapshots in the last 3 epochs.

Because these change the measurement itself, every family has a **400-neuron control** with the same labelling and snapshots,
so the size effect is measured against it, not against the earlier batches.

## Configuration
Two-layer: the best network (`--stride 2 --l1-readout-inhibition 8 --l1-wta --l2-wta --l2-drive 0.36 --l2-lr-mult 10`), θ decay
τ 30k. Three-layer: the best network with k = 2 in layer 3 (`--l1-a2-inhibition 200 --l2-readout-inhibition 4
--l2-stride 1 --l3-k 2`). All: `--assign-images 20000 --snapshot-interval 900`; 15 epochs (400, 1,600) or 20 (6,400).

| job | network | top-layer neurons | k | seed | reference (400 neurons, 2,000 labelling images) |
|---|---|---|---|---|---|
| `c3_n400` | two layers, MNIST | 400 (control) | 2 | 0 | 89.2 (seed 0); 89.0 over 3 seeds (6 epochs) |
| `c3_n1600` / `c3_n16s1` | two layers, MNIST | 1,600 | 2 | 0 / 1 | |
| `c3_n6400` / `c3_n64s1` | two layers, MNIST | 6,400 | 2 | 0 / 1 | |
| `c3_n16k3` | two layers, MNIST | 1,600 | 3 | 0 | 88.3 over 3 seeds (k = 3, 400) |
| `c3_n16w1` | two layers, MNIST | 1,600 | one winner | 0 | 85.9 over 3 seeds (one winner, 400) |
| `c3_f400` | two layers, Fashion-MNIST + input norm. | 400 (control) | 3 | 0 | 76.0 (seed 0); 76.1 over 2 seeds |
| `c3_f1600` / `c3_f6400` | two layers, Fashion-MNIST + input norm. | 1,600 / 6,400 | 3 | 0 | |
| `t3_n400` | three layers | 400 (control) | 2 (layer 3) | 0 | 87.2 (seed 0); 87.1 over 2 seeds |
| `t3_n1600` / `t3_n16s1` | three layers | 1,600 | 2 | 0 / 1 | |
| `t3_n6400` | three layers | 6,400 | 2 | 0 | |

Time limits (two-layer / three-layer): 30 h / 2 days (400), 3 / 4 days (1,600), 5 / 5 days (6,400; the long QoS's maximum).
Jobs over 2 days are submitted with Unity's long QoS (`--qos=long`, added automatically by the submit scripts for times written with days). The top
layer's learning and inhibition grow with its size, so the 6,400-neuron runs are the long ones; how long they take is part of
what this batch finds out.

## What to watch
- Accuracy against the 400-neuron controls (held-out and shifted), and against layer 1's 96.6 % probe ceiling.
- **Undertraining:** is the per-epoch accuracy still rising at the end (15 or 20 epochs)?
- Unlabelled neurons and neurons that never fire on the test digits (`test_neurons_fired`): is 20,000 enough labelling?
- F16 (at most the 40 most active neurons per digit are drawn for layers above 400): finer prototypes — more writing styles
  per digit — rather than parts.
- One winner vs k = 2 vs k = 3 at 1,600.

## Run and summarise
`--assign-images` is new, so run the smoke tests first (the 6,400-neuron configurations are slow even on tiny settings):
```bash
bash unity/submit_multi_layer.sh smoke     # 10 two-layer configurations
bash unity/submit_three_layer.sh smoke     # 4 three-layer configurations
bash unity/submit_multi_layer.sh           # on Unity: 10 jobs
bash unity/submit_three_layer.sh           # on Unity: 4 jobs
python new_architecture_testing/snn_multi_layered_unshared/summarize_multi_layer.py \
    --results new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication
python three_layer_architecture/summarize_three_layer.py --prefix three_layer_ \
    --results new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication
```

## Results (Unity, 2026-11-28/30)

Mean of the snapshots of the last 3 epochs (13–15, or 18–20 for 6,400 neurons), held-out / shifted ±2 px. "Used" = top-layer
neurons that fired on the 1,000 test digits; "unmoved" = neurons whose weights never left their random start. All 14 jobs
finished: 6.4–8.9 h with 400 or 1,600 top neurons, 27–29 h with 6,400.

| network | top neurons | k | seed | last 3 epochs | best | used | unmoved |
|---|---|---|---|---|---|---|---|
| two layers, MNIST | 400 (control) | 2 | 0 | 91.0 / 62.1 | 91.5 | 365 / 400 | 0 |
| | 1,600 | 2 | 0 / 1 | 91.5 / 61.2 · 91.7 / 63.3 | 92.4 · 92.6 | 724 · 715 | 595 · 613 |
| | 1,600 | 3 | 0 | **92.0 / 62.9** | 92.7 | 1,045 | 201 |
| | 1,600 | one winner | 0 | 90.4 / 62.0 | 91.8 | 381 | 1,059 |
| | 6,400 | 2 | 0 / 1 | **91.8 / 63.5 · 92.0 / 62.4** | 92.7 · 92.6 | 758 · 761 | 5,275 · 5,298 |
| two layers, Fashion-MNIST + input norm. | 400 (control) | 3 | 0 | 77.4 / 60.6 | 78.6 | 399 / 400 | 0 |
| | 1,600 | 3 | 0 | **80.2 / 60.0** | 81.4 | 1,228 | 0 |
| | 6,400 | 3 | 0 | 79.3 / 58.7 | 80.8 | 1,654 | 3,169 |
| three layers (layer-3 k = 2) | 400 (control) | 2 | 0 | 87.4 / 56.9 | 88.5 | 371 / 400 | 0 |
| | 1,600 | 2 | 0 / 1 | 90.8 / 59.7 · 90.2 / 60.4 | 91.9 · 91.4 | 870 · 898 | 148 · 123 |
| | 6,400 | 2 | 0 | 91.0 / 60.9 | 92.5 | 942 | 4,749 |

- **Longer training and more labelling images help on their own:** the 400-neuron two-layer control reaches **91.0 %** (k = 2,
  seed 0) against 89.2 % at 6 epochs with 2,000 labelling images; Fashion-MNIST 77.4 vs 76.0. Accuracy is flat from about
  epoch 8 on in every run (per-epoch lines in each run's README), so 15–20 epochs are enough; more would not help.
- **A larger top layer helps, but much less than its size suggests.** Two layers, MNIST: 91.6 % (1,600, k = 2, two seeds),
  **92.0 %** (1,600, k = 3), 91.9 % (6,400, k = 2, two seeds), against the control's 91.0. Fashion-MNIST: 80.2 % with 1,600
  (+2.8), 79.3 with 6,400. Three layers gain more (87.4 → 90.5 with 1,600, 91.0 with 6,400) but stay just below two layers.
  Shifted accuracy reaches 62–63 % (single layer 60.6).
- **Why so little: most of the extra neurons are never recruited.** Of 6,400 two-layer neurons only ~760 ever fire on the
  test digits and 5,275–5,298 never move from their random weights; with 1,600 neurons, ~720 are used. The number of neurons
  a layer actually uses follows **k**, not the layer's size: ~380 with one winner, ~720 with k = 2, ~1,050 with k = 3 at
  1,600 (and ~760 with k = 2 at 6,400). Early in training ~3,400 of the 6,400 neurons fire at least once, but by mid-training
  only ~1,100 do: the neurons that won early become sharp prototypes, and a neuron with random weights — spread over all
  1,936 lines — can never reach threshold before them. The adaptive threshold does not make room: the used neurons' θ sits
  ~20 mV above baseline, the idle ones' at baseline, and that 20 mV is still not enough for a random template to catch up.
  Fashion-MNIST, whose images vary more, recruits more (1,228 of 1,600; 1,654 of 6,400).
- **Purity stays 1.00:** the extra neurons that are used are finer whole-digit prototypes (more writing styles per digit),
  not parts.
- The gap to the linear-probe ceiling (layer 1 read with learned weights: 96.6 %, a supervised measurement) narrows from
  ~6 points to ~4.5.

**Next:** make a large layer recruit its idle neurons without imprinting. The adaptive threshold is the lever for this. (An
earlier version of this note said Diehl & Cook's θ never decays; that was wrong. Their θ decays exponentially; the Brian 2
re-implementation of their network uses τ_θ = 10^7 ms, about 20,000 images at 350 + 150 ms each — the same order as our
30,000 images. Our base file's "1e7 timesteps", by contrast, means ~900,000 images, because each timestep there advances a
batch of 32 images at once.) So the decay itself is not the difference. Options to test: a slower decay (busy neurons' θ can
climb further), a larger θ rise per spike in large layers, or a threshold that falls below baseline for neurons that have not
fired for a long time.
