# 05 — batch 5: the best single-layer and two-layer networks, scored the same way (2027-01-02, Unity)

## Purpose
Back from `single_layer_improvements/` (which reached 95.32 % with one layer: 6,400 neurons, k = 2, θ⁺ 0.5) to the two-layer
network. The two could not be compared fairly: the single-layer runs end with a final test on all 10,000 test images (labels
from all 60,000 training images), while the two-layer runs report only snapshots (labels from 20,000 training images, 1,000 test
images, ±1 point), and only the two-layer script measured shifted digits. On the snapshot measure the two tie at 1,600 output
neurons (two-layer 93.0 % mean of the last 3 epochs, best 93.6; single layer 93.0, best 93.8).

Both scripts now have the same two tests:
- **Final test** (`--final-test`): learning off, every output neuron labelled from all 60,000 training images, then all 10,000
  test images scored, and the same 10,000 images shifted by up to ±2 px (zero fill), with the same labels.
- **Shifted snapshots**: every snapshot also scores the snapshot test images shifted by up to ±2 px.

The shifted images are identical in both scripts (the same function and seed 1234; checked: the same 10,000 images, the first
1,000 of which are the snapshot set).

## Configuration
3 jobs (`bash unity/submit_comparison.sh`, from the repo root), each an exact re-run of the best run so far, plus the new tests:

| job | network | output neurons | settings | epochs | before (its own measure) |
|---|---|---|---|---|---|
| `c5_two` | two-layer (`multi_layer_unshared.py`) | 1,600 | layer 1: 7×7 windows at stride 2 × 16 features, 8 mV readout; layer 2: k = 2, θ⁺ 0.5, τ 100k images, drive 0.36 mV/ms, STDP ×10 | 15 | 93.0 % (snapshots) |
| `c5_s16` | single layer (`snn_normalized_replicate_results.py`) | 1,600 | k = 2, θ⁺ 0.5, the script's decay (~914k images) | 7 | 94.40 % (final test) |
| `c5_s64` | single layer | 6,400 | the same | 15 | 95.32 % (final test) |

`c5_two` keeps its snapshots every 900 batches, the single-layer runs every 300 (snapshots are scored with learning off and do
not change training). Re-runs on another GPU draw different random numbers from the same seed, so expect each number to move by a
few tenths of a point from the earlier run.

## What to watch
- **Final test, two-layer against single layer at the same size** (`c5_two` against `c5_s16`): does layer 1 add anything on
  centred digits once both are scored on all 10,000 images?
- **Shifted final test**: the two-layer network's one measured advantage was on shifted digits (64.0 % against ~60.6 % for an old
  400-neuron single layer). Does it hold against the new single layers?
- Per-digit accuracy, unassigned neurons at the end, and run time, for each.

## Results
(to be filled in when the runs finish)
