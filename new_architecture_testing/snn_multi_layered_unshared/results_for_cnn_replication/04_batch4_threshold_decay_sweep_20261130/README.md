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

## Results
(to be filled in when the runs finish)
