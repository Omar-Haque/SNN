# 04 — batch 4: the adaptive threshold's decay in a large top layer (submitted from `unity/submit_multi_layer.sh`, 2026-11-30)

## Purpose
Batch 3 (`../03_batch3_more_top_neurons_15-20ep_20261128/`) found that a larger top layer uses only a fraction of its
neurons: ~720 of 1,600 with k = 2, ~1,050 with k = 3, ~760 of 6,400. The rest never fire and never move from their random
weights. The early winners become sharp prototypes, and a random template can never reach threshold before them. The adaptive
threshold θ is what should make room: every spike raises a neuron's θ, which then decays back toward baseline with time
constant τ (`--theta-tau`, in training images). The used neurons' θ sat ~20 mV above baseline at the end of batch 3 —
not enough to let a random template win.

- **Slower decay (larger τ):** a busy neuron's θ keeps climbing, so it gets harder to fire and images pass to other neurons —
  more recruitment, but images may go to worse-matching neurons (in batch 1, a doubled θ rise cost 4 points with 400
  neurons, where none were idle).
- **Faster decay (smaller τ):** θ stays near baseline — less recruitment, but each image goes to its best match.

Batch 3 used τ = 30,000 images, the same order as Diehl & Cook's (~20,000 images: 10^7 ms at 350 + 150 ms per image). This
batch sweeps τ over 3,000 – 1,500,000 images to find the value that recruits the most useful neurons.

## Configuration
Every job: the best two-layer network (`--stride 2 --l1-readout-inhibition 8 --l1-wta --l2-wta --l2-drive 0.36 --l2-lr-mult 10`),
MNIST, `--assign-images 20000 --snapshot-interval 900` (as batch 3). Comparison metric: mean of the snapshots of the last 3
epochs.

| jobs | top layer | k | epochs | τ (training images) |
|---|---|---|---|---|
| `c4a3k` … `c4a1500k` | 1,600 | 2 | 15 | 3k, 10k, 60k, 100k, 200k, 500k, 1.5M |
| `c4b3k` … `c4b1500k` | 1,600 | 3 | 15 | the same |
| `c4c200k`, `c4c1500k` | 6,400 | 2 | 20 | 200k, 1.5M |
| *references (batch 3)* | 1,600 / 6,400 | 2 · 3 / 2 | 15 / 20 | 30k: 91.5 · 91.7 (k = 2, seeds 0 / 1), 92.0 (k = 3); 6,400: 91.8 · 92.0 |

All seed 0. 1.5M images is longer than a 15-epoch run (900k images), so it amounts to almost no decay. The two 6,400-neuron
runs take ~28 h each, so they start now at slow decays rather than waiting for the sweep; if the best τ turns out to be fast,
they are the ones to repeat. Time limits 30 h (1,600) and 47 h (6,400), so no long QoS is needed.

## What to watch
- **Recruitment:** neurons used on the test digits (`test_neurons_fired`) and neurons that never left their random weights
  (unmoved rows, F2) against τ.
- **Accuracy** against τ: does recruiting more neurons help, or do images go to worse-matching neurons once θ climbs high?
- **θ** at the end (F6): how far above baseline the busy neurons sit.
- Whether the best τ is the same for k = 2 and k = 3.

## Run and summarise
No new code, so the smoke tests are optional (`bash unity/submit_multi_layer.sh smoke c4a3k c4c1500k` checks the two ends).
```bash
bash unity/submit_multi_layer.sh           # the 16 jobs on Unity
python new_architecture_testing/snn_multi_layered_unshared/summarize_multi_layer.py \
    --results new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication
```

## Results (Unity, 2026-11-30 – 12-01)

All 16 jobs finished (6.4–8.4 h for 1,600 neurons, 30–34 h for 6,400). `c4b100k` was restarted by Slurm twice: its two
earlier folders (`…k3…tau100k…20261130-171409` and `…-190132`) hold no results and can be deleted; the third
(`…-20261201-122500`) is the run. `tau_sweep.csv` and `tau_sweep.png` in this folder hold every number below (made by
`plot_tau_sweep.py`, which reads the run folders); τ = 30k is batch 3's run with the same settings. One seed per point.

| τ (images) | 1,600 neurons, k = 2: accuracy / shifted | used | unmoved | 1,600 neurons, k = 3: accuracy / shifted | used | unmoved |
|---|---|---|---|---|---|---|
| 3k | 87.3 / 58.8 | 222 | 1,375 | 87.0 / 58.6 | 326 | 1,267 |
| 10k | 89.7 / 61.4 | 449 | 1,098 | 89.5 / 61.6 | 638 | 871 |
| 30k (batch 3) | 91.5 / 61.2 | 724 | 595 | 92.0 / 62.9 | 1,045 | 201 |
| 60k | 92.5 / 62.2 | 906 | 116 | **92.8 / 63.4** | 1,139 | 0 |
| 100k | **93.0 / 64.0** | 953 | 0 | 92.5 / 62.9 | 1,138 | 0 |
| 200k | 91.7 / 63.2 | 954 | 0 | 90.6 / 61.5 | 1,138 | 0 |
| 500k | 85.6 / 57.8 | 930 | 0 | 82.4 / 52.8 | 1,094 | 0 |
| 1.5M | 79.4 / 50.4 | 907 | 0 | 70.2 / 40.7 | 1,010 | 0 |

6,400 neurons, k = 2, 20 epochs: τ = 30k (batch 3) 91.8 % (758 used, 5,275 unmoved); 200k 92.1 % (1,404 used, 2,121
unmoved); 1.5M 91.1 % (1,525 used, 0 unmoved).

- **There is a clear optimum: τ = 100k for k = 2 (93.0 %, shifted 64.0), 60k for k = 3 (92.8 %).** Both are the best
  two-layer results so far, ~1 point above τ = 30k, and the shifted accuracy is 3 points above the single layer's 60.6.
- **Faster decay recruits too few neurons; slower decay sends images to the wrong ones.** Below the optimum, neurons used and
  accuracy rise together (222 → 953 used with k = 2). From the optimum on, every neuron has moved and the number used stops
  rising (~950 with k = 2, ~1,140 with k = 3), but the busy neurons' thresholds keep climbing (median θ of the used neurons
  above baseline: 33 mV at 100k, 66 at 500k, 85 at 1.5M with k = 2), so more and more images go to neurons that match them
  worse, and accuracy falls fast (79.4 / 70.2 % at 1.5M). Purity stays at 1.00: every neuron is still a whole-digit prototype.
- **The optimum scales with how often a neuron wins.** In a layer of N neurons with k winners per image, a neuron wins about
  k/N of the images, so τ × k/N is the number of its own wins that its threshold "remembers": ~125 at the k = 2 optimum
  (100k × 2/1,600) and ~110 at the k = 3 one (60k × 3/1,600). By that rule a 6,400-neuron layer with k = 2 wants τ ≈ 400k.
  The two 6,400-neuron runs fit it: at 200k, 2,121 neurons were still unmoved (decay too fast for that size), and at 1.5M
  accuracy fell (too slow). **A 6,400-neuron run at τ ≈ 400k has not been tested yet.**
- Even at the optimum, ~650 (k = 2) or ~460 (k = 3) of the 1,600 neurons move but never fire on the test digits: they serve
  rare training images or lose every race at test time.
