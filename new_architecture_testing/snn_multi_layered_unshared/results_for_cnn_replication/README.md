# results_for_cnn_replication — can STDP layers learn parts, as a CNN's upper layers do?

## The aim
In every network so far, the top layer learns **whole-digit templates**: the two-layer network's layer 2 (F13) and the
three-layer network's layer 3 (F4, F7) each look like a prototypical digit. The layers below them (layer 1's strokes,
layer 2's stroke combinations in the three-layer network) are local features, like the early layers of a CNN — but a CNN's
upper layers keep learning *parts* (loops, junctions, corners) that are shared across classes, and only its final linear
readout is class-specific.

Why our top layer learns prototypes:
1. **It sees the whole image.** Each top-layer neuron is connected to everything below, so nothing limits it to a part.
2. **One neuron wins each image.** All top-layer neurons inhibit each other at 200 mV, so usually only one fires per image,
   and STDP pulls the winner's weights toward the whole of that image. A neuron becomes the average of the images it won —
   a cluster centre, i.e. a prototype. That is how the Diehl & Cook network classifies, and the label readout depends on it.

The second point is the one we can change without supervision. **The question for this folder: if several top-layer
neurons share each image, do they learn parts instead of prototypes — and can the network still classify?**

## Why the two-layer network first
- Its layer 2 has the same problem (a whole-image layer with one winner per image).
- It has a replicated baseline: stride 2, layer 1 read at 8 mV, drive 0.36, lr ×10 gives 85.3 / 87.3 % (seeds 0 / 1,
  `../results_2/07_batch6_stride2_readout8_6ep_20261122/`). The three-layer network is not tuned yet, so changes there would
  be tangled up with other settings.
- It is cheaper (~2.4 h per run instead of ~3).
- Whatever works carries straight over to the three-layer network's layer 3.

## How we judge a run
- **Parts or prototypes?** F16 (new): the average test image each layer-2 neuron fired for. Prototypes look like digits;
  parts show a stroke, loop or corner. Backed by two numbers in run.json: `class_purity_median` (share of a neuron's spikes
  that come from its top digit: ~1 for a one-digit prototype, lower for a part several digits share) and
  `test_distinct_per_image` (how many different layer-2 neurons fire per test digit; ~1 in the baseline).
- **Can it still classify?** The readout is unchanged: each neuron is labelled with the digit it fires for most (training
  images 0–1,999), and a test digit gets the label whose neurons fire most, all firing neurons voting. Compared with
  85.3 / 87.3 % (and 56.5 / 57.4 % on digits shifted by ±2 px).

If parts form but accuracy falls, that may be the readout rather than the features: a part-neuron labelled with one digit
throws away what it says about the others. The next step would then be a **trained linear readout** — a 10 × 400 weight
table fitted with the labels on the frozen network's spike counts (supervised, unlike STDP and the label vote) — to measure
how much digit information the parts carry.

## Batches
| folder | question | result |
|---|---|---|
| `01_batch1_several_winners_6ep_20261127/` | Several layer-2 winners per image — softer lateral inhibition (50 / 20 / 8 mV) or exactly k winners (k = 2, 3, 5, 10; new `--l2-k`): do the neurons learn parts, and what happens to accuracy? 11 jobs | **No parts**: every neuron still learns a whole digit (purity 0.87–1.00); sharing an image doesn't split it, and many winners (k = 10, 8 mV) merge 4s and 9s (72–77 %). **But k = 2 / 3 gives 89.2 / 88.7 %** (baseline 85.3, same seed; shifted 60.8 / 59.0): more neurons get trained and each digit is decided by its 2–3 closest prototypes. One seed. |
| `02_batch2_parts_and_k_6ep_20261128/` | Three mechanisms that make neurons compete for the image's inputs — explaining away, learned lateral inhibition, local receptive fields at the top (large three-layer blocks) — and the k-winner lead followed up: seeds 1–2 on MNIST, Fashion-MNIST with input normalisation, k in the three-layer network's layer 3. 28 jobs (18 two-layer, 10 three-layer) | **k = 2 replicates: 89.0 % over three seeds** (one winner 85.9); Fashion-MNIST best with k = 3 (76.1 vs 73.1); three layers with k = 2 in layer 3: 87.1 (vs 85.6). **No parts in a whole-image layer**: explaining away limits itself to ~2 winners (but makes k = 10 safe: 87.9 vs 71.9); learned inhibition lowers purity by blending similar digits, not by parts; local layer-2 blocks are parts but classify at only 69 % by label vote. The 19–23 px blocks never trained (early stop) — rerun needed. |
| `03_batch3_more_top_neurons_15-20ep_20261128/` | The linear probe put the bottleneck at the 400-neuron top layer: does a larger top layer (1,600 / 6,400 neurons, k winners, 15–20 epochs, 20,000 labelling images) keep more of layer 1's information — two layers on MNIST and Fashion-MNIST, three layers? 14 jobs | Longer training + 20k labelling alone: 91.0 % (400, k = 2). Larger layers: two layers **92.0 %** (1,600, k = 3), 91.9 (6,400, k = 2, two seeds); Fashion-MNIST 80.2 (1,600); three layers 90.5 (1,600) / 91.0 (6,400). Most extra neurons are never recruited (~760 of 6,400 used): the number used follows k, not size. |
| `04_batch4_threshold_decay_sweep_20261130/` | Large layers leave most neurons unused: which threshold decay τ (3k – 1.5M images) recruits the most useful neurons? 1,600 neurons with k = 2 and 3, two 6,400-neuron runs. 16 jobs | Clear optimum: **τ = 100k, k = 2: 93.0 %** (shifted 64.0); τ = 60k, k = 3: 92.8 %. Faster decay recruits too few neurons, slower sends images to worse-matching ones (79 / 70 % at 1.5M). The optimum scales as τ ≈ 110–125 × N/k: ~400k for 6,400 neurons, k = 2 (untested). |
| `05_single_vs_two_layer_full_test_20270102/` | The best single-layer network (from `single_layer_improvements/`: 1,600 and 6,400 neurons, k = 2, θ⁺ 0.5) against the best two-layer network (batch 4: 1,600 output neurons, k = 2, τ 100k), all scored the same way: final test on all 10,000 test images and on the same images shifted by up to ±2 px. 3 jobs | pending |

Each batch folder's README.md has the configuration, the questions and the results, and every run folder has its own
README.md with all its settings. `summary.csv` here covers every two-layer run in this folder, `three_layer_summary.csv` every three-layer run (from batch 2 on):
```bash
python new_architecture_testing/snn_multi_layered_unshared/summarize_multi_layer.py \
    --results new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication
python three_layer_architecture/summarize_three_layer.py --prefix three_layer_ \
    --results new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication
```
