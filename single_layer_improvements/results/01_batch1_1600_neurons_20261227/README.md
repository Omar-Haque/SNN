# 01 — batch 1: the single layer at 1,600 neurons, with and without k = 2, 7 epochs (2026-12-27, Unity)

## Purpose
The first step towards 95 % with one layer: the script as it stands, scaled from 400 to 1,600 neurons and trained for as long as
Diehl & Cook trained theirs (7 passes over the training set; they reached 91.9 %). It gives the starting point for this line of
work, scored the way they score it (all 10,000 test images), and the run time that later 6,400-neuron runs will need.
The second job adds the k-winner rule (`--k 2`): the first 2 neurons to reach threshold share each image, with no inhibition
until there are 2 and none between them; every other neuron is then silenced. It gave the two-layer network its biggest
gain (89.0 % over three seeds against 85.9 % with one winner, 400 top neurons).

Both runs also record the hijacking diagnostics, to see what limits accuracy: which neurons fire in each window of 3,200
training images, when each neuron is recruited (its weights become digit-like), and how the most active neurons' weights
change through a few hijacker windows.

## Configuration
Two jobs (`bash unity/submit_single_layer.sh`, from the repo root):
```
s1_n1600: python snn_normalized_replicate_results.py --neurons 1600 --epochs 7 --seed 0 --assign-images 20000 \
              --snapshot-interval 300 --final-test --templates --results-dir results/01_batch1_1600_neurons_20261227
s1_k2:    the same with --k 2
```
Everything else is the script's own settings, unchanged from the 400-neuron version: θ+ 0.05 (θ rises 0.003 mV per spike),
θ decay τ = 1e7 steps, 200 mV lateral inhibition with no tie-break, STDP lr+ 0.01 / lr− 0.0001, row sum 78.4, batches of 32.
Snapshots label from 20,000 training images instead of the default 2,000 (2,000 leave many of 1,600 neurons without a label) and
are taken every 300 batches (~6 per epoch) to keep their cost at ~15 % of the run.

## What to watch
- **k = 2 against k = 1** on the final test, and in `neuron_counts.png`: does sharing each image between two winners recruit
  more of the 1,600 neurons and leave fewer unassigned?
- **Unassigned at the end** (README: "Unassigned at the end"; `neuron_counts.png`, red star): neurons that never fire on the
  60,000 labelling images cast no votes, so they are capacity lost.
- **Hijacking** (`activity_by_recruitment.png`, `hijack_window_*.png`, `hijacker_index.png`, `winner_age.png`): does each new
  recruit take over a window's spikes, as in the 400-neuron hypothesis runs, and does recruitment keep going through the
  7 epochs or stop early, leaving neurons untrained?
- **The final test against Diehl & Cook's 91.9 %.** The snapshots (20,000 labelling / 1,000 test images) should land within about a
  point of it; the final test is the number to quote.
- **How many neurons get a label** (`labelled_neurons`): the 1,600-neuron top layers of the two-layer study used only ~950.
- **The threshold.** With batches of 32, τ = 1e7 steps is about 914,000 training images, against Diehl & Cook's ~20,000 (1e7 ms
  at 500 ms per image), so θ barely decays during these 420,000 images. The two-layer study found the decay time to matter a lot
  in large layers (best ~60,000–100,000 images at 1,600 neurons), so it is the first candidate for the next batch.
- **Run time per epoch** (in the run's README), to size 6,400-neuron jobs.

Other known differences from Diehl & Cook, for later batches: current-based instead of conductance-based synapses; inhibition as
a fixed 200 mV subtraction instead of an inhibitory population; no 150 ms rest between images (state is reset instead); inputs up
to 100 Hz instead of 63.75 Hz, and no extra presentation at +32 Hz for images that draw fewer than 5 spikes; 32 images trained in
parallel with averaged updates instead of one at a time.

## Results
(to be filled in when the run finishes)
