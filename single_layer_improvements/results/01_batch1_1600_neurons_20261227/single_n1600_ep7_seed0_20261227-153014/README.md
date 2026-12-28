<!-- written by snn_normalized_replicate_results.py at the end of the run -->
# single_n1600_ep7_seed0_20261227-153014

single-layer Diehl & Cook network · MNIST · 1,600 neurons · 7 epochs × 60,000 images · seed 0 · Unity job `s1_n1600` on gypsum-gpu104 (NVIDIA GeForce GTX 1080 Ti), 72 min

**Started with** (every setting not on this line is the default):
```
python snn_normalized_replicate_results.py --assign-images 20000 --snapshot-interval 300 --final-test --templates --results-dir results/01_batch1_1600_neurons_20261227 --neurons 1600 --epochs 7 --seed 0
```

## Settings

| | |
|---|---|
| neurons | 1,600 excitatory neurons, each connected to all 784 pixels |
| competition | lateral inhibition: each spike subtracts 200 mV from every other neuron on the next ms; no tie-break (neurons that cross threshold in the same ms all fire) |
| adaptive threshold | threshold = -52 mV + θ; θ rises θ+/16 = 0.003125 mV per spike (θ+ = 0.05) and decays back with τ = 1e+07 steps ≈ 914,286 training images (one step = 1 ms of a whole batch of 32; Diehl & Cook: τ = 1e7 ms ≈ 20,000 images) |
| weights | initial uniform 0.01–0.3; every neuron's weights rescaled to sum 78.4 (mean 0.100) at the start and after every STDP update; w_max 1 |
| STDP | on a neuron's spike: + lr+ × input trace × (w_max − w); on an input spike: − lr− × neuron trace × w; lr+ 0.01, lr− 0.0001; traces τ 20 ms |
| training | 7 epochs, batches of 32 images run in parallel (one set of weights; updates averaged over the batch) |
| scoring during training | every 300 batches (9,600 images): learning off, neurons labelled from training images 0–19,999, accuracy on test images 0–999 |
| final test | learning off: neurons labelled from training images 0–59,999, accuracy on test images 0–9,999 |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset -65 mV, τ_m 100 ms, no refractory period); pixels → Poisson spikes with probability 0.1 × intensity per ms (at most 100 Hz), 350 ms per image, no rest between images, no input normalisation. A neuron's label is the digit it fires most for on average; a test image is classified as the label whose neurons fire the most spikes in total.

## Results

- **Final test: 83.15 % on 10,000 test images** (± 0.37 standard error); labels from 60,000 training images, on which 1,600 of 1,600 neurons fired
- Per digit (%): 0: 95.9 · 1: 96.7 · 2: 84.3 · 3: 80.4 · 4: 66.5 · 5: 78.7 · 6: 84.0 · 7: 76.8 · 8: 76.5 · 9: 89.4
- Neurons per label: 0: 309 · 1: 85 · 2: 197 · 3: 156 · 4: 92 · 5: 126 · 6: 173 · 7: 96 · 8: 240 · 9: 126
- Snapshots during training (20,000 labelling / 1,000 test images): mean of the last 3 epochs 77.1 %, best 84.3 %, last 83.1 %
- Per epoch (mean of its snapshots): 52.2 · 62.7 · 65.5 · 75.2 · 73.7 · 78.1 · 79.5
- BindsNET-style estimate on the training stream (windows of 224 images), mean of the last 3 epochs: "all" 77.2 %, "proportion" 77.5 %
- **Unassigned at the end: 0 of 1,600 neurons** (never fired on the 60,000 labelling images of the final test, so they cast no votes)
- Hijacking diagnostics (131 windows of 3,200 images): 1,482 neurons recruited (top-100 weight share ≥ 0.35), 118 still untrained at the end; hijacker index (share of a window's weight change carried by its 20 biggest movers) median 0.31, last 0.25
- Hijacker window 1 (`hijack_window_1.png`): training images 19,200–22,400; neuron 519 was recruited in it and fired 7.3 % of its spikes (117× a fair share)
- Hijacker window 2 (`hijack_window_2.png`): training images 124,800–128,000; neuron 488 was recruited in it and fired 4.9 % of its spikes (79× a fair share)
- Hijacker window 3 (`hijack_window_3.png`): training images 249,600–252,800; neuron 1417 was recruited in it and fired 2.9 % of its spikes (46× a fair share)
- θ at the end: median 24.25 mV, 90th percentile 34.06 mV, max 49.94 mV
- Run time: 72 min (training 71 min; per epoch 10 · 10 · 10 · 10 · 10 · 10 · 10 min)

Files: `run.json` (every setting and number above), `model.npz` (weights, thresholds, final labels), `accuracy-time_*.png` / `.npz` (snapshot and BindsNET-style curves), `confusion_matrix_*.png` (final test), `theta_templates.png` (every neuron's weights and θ), `activity_by_recruitment.png`, `hijack_window_*.png`, `neuron_counts.png`, `hijacker_index.png`, `winner_age.png` and `hijack.npz` (hijacking diagnostics, windows of 3,200 training images).

The batch's README (one folder up) has the questions behind this run.
