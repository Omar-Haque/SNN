<!-- written by snn_normalized_replicate_results.py at the end of the run -->
# single_n1600_k2_ep7_seed0_20261227-153009

single-layer Diehl & Cook network · MNIST · 1,600 neurons · 7 epochs × 60,000 images · seed 0 · Unity job `s1_k2` on gypsum-gpu146 (NVIDIA GeForce GTX 1080 Ti), 119 min

**Started with** (every setting not on this line is the default):
```
python snn_normalized_replicate_results.py --assign-images 20000 --snapshot-interval 300 --final-test --templates --results-dir results/01_batch1_1600_neurons_20261227 --neurons 1600 --epochs 7 --k 2 --seed 0
```

## Settings

| | |
|---|---|
| neurons | 1,600 excitatory neurons, each connected to all 784 pixels |
| competition | k = 2: the first 2 neurons to reach threshold share each image (no inhibition among them, none at all until there are 2; same-ms ties go to the higher potential); every other neuron is then silenced (200 mV per winner spike, and its crossings are dropped) |
| adaptive threshold | threshold = -52 mV + θ; θ rises θ+/16 = 0.003125 mV per spike (θ+ = 0.05) and decays back with τ = 1e+07 steps ≈ 914,286 training images (one step = 1 ms of a whole batch of 32; Diehl & Cook: τ = 1e7 ms ≈ 20,000 images) |
| weights | initial uniform 0.01–0.3; every neuron's weights rescaled to sum 78.4 (mean 0.100) at the start and after every STDP update; w_max 1 |
| STDP | on a neuron's spike: + lr+ × input trace × (w_max − w); on an input spike: − lr− × neuron trace × w; lr+ 0.01, lr− 0.0001; traces τ 20 ms |
| training | 7 epochs, batches of 32 images run in parallel (one set of weights; updates averaged over the batch) |
| scoring during training | every 300 batches (9,600 images): learning off, neurons labelled from training images 0–19,999, accuracy on test images 0–999 |
| final test | learning off: neurons labelled from training images 0–59,999, accuracy on test images 0–9,999 |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset -65 mV, τ_m 100 ms, no refractory period); pixels → Poisson spikes with probability 0.1 × intensity per ms (at most 100 Hz), 350 ms per image, no rest between images, no input normalisation. A neuron's label is the digit it fires most for on average; a test image is classified as the label whose neurons fire the most spikes in total.

## Results

- **Final test: 92.14 % on 10,000 test images** (± 0.27 standard error); labels from 60,000 training images, on which 1,600 of 1,600 neurons fired
- Per digit (%): 0: 99.1 · 1: 98.3 · 2: 92.9 · 3: 92.5 · 4: 86.4 · 5: 88.8 · 6: 97.5 · 7: 90.7 · 8: 88.3 · 9: 86.0
- Neurons per label: 0: 231 · 1: 87 · 2: 169 · 3: 180 · 4: 127 · 5: 140 · 6: 173 · 7: 149 · 8: 189 · 9: 155
- Snapshots during training (20,000 labelling / 1,000 test images): mean of the last 3 epochs 83.6 %, best 91.1 %, last 90.4 %
- Per epoch (mean of its snapshots): 48.9 · 56.9 · 56.1 · 57.9 · 71.0 · 89.6 · 90.4
- BindsNET-style estimate on the training stream (windows of 224 images), mean of the last 3 epochs: "all" 84.1 %, "proportion" 86.4 %
- **Unassigned at the end: 0 of 1,600 neurons** (never fired on the 60,000 labelling images of the final test, so they cast no votes)
- Hijacking diagnostics (131 windows of 3,200 images): 1,600 neurons recruited (top-100 weight share ≥ 0.35), 0 still untrained at the end; hijacker index (share of a window's weight change carried by its 20 biggest movers) median 0.31, last 0.03
- Hijacker window 1 (`hijack_window_1.png`): training images 19,200–22,400; neuron 421 was recruited in it and fired 3.6 % of its spikes (58× a fair share)
- Hijacker window 2 (`hijack_window_2.png`): training images 124,800–128,000; neuron 363 was recruited in it and fired 3.4 % of its spikes (54× a fair share)
- Hijacker window 3 (`hijack_window_3.png`): training images 249,600–252,800; neuron 483 was recruited in it and fired 3.2 % of its spikes (52× a fair share)
- θ at the end: median 37.90 mV, 90th percentile 48.27 mV, max 68.91 mV
- Run time: 119 min (training 118 min; per epoch 17 · 17 · 17 · 17 · 16 · 17 · 17 min)

Files: `run.json` (every setting and number above), `model.npz` (weights, thresholds, final labels), `accuracy-time_*.png` / `.npz` (snapshot and BindsNET-style curves), `confusion_matrix_*.png` (final test), `theta_templates.png` (every neuron's weights and θ), `activity_by_recruitment.png`, `hijack_window_*.png`, `neuron_counts.png`, `hijacker_index.png`, `winner_age.png` and `hijack.npz` (hijacking diagnostics, windows of 3,200 training images).

The batch's README (one folder up) has the questions behind this run.
