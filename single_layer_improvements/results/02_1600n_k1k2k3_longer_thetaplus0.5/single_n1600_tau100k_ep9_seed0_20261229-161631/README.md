<!-- written by snn_normalized_replicate_results.py at the end of the run -->
# single_n1600_tau100k_ep9_seed0_20261229-161631

single-layer Diehl & Cook network · MNIST · 1,600 neurons · 9 epochs × 60,000 images · seed 0 · Unity job `s2_k1_t` on gypsum-gpu144 (NVIDIA GeForce GTX 1080 Ti), 85 min

**Started with** (every setting not on this line is the default):
```
python snn_normalized_replicate_results.py --assign-images 20000 --snapshot-interval 300 --final-test --templates --results-dir results/02_1600n_k1k2k3_longer_thetaplus0.5 --neurons 1600 --epochs 9 --seed 0 --theta-tau 100000
```

## Settings

| | |
|---|---|
| neurons | 1,600 excitatory neurons, each connected to all 784 pixels |
| competition | lateral inhibition: each spike subtracts 200 mV from every other neuron on the next ms; no tie-break (neurons that cross threshold in the same ms all fire) |
| adaptive threshold | threshold = -52 mV + θ; θ rises θ+/16 = 0.003125 mV per spike (θ+ = 0.05) and decays back with τ = 1.09e+06 steps ≈ 100,000 training images (one step = 1 ms of a whole batch of 32; Diehl & Cook: τ = 1e7 ms ≈ 20,000 images) |
| weights | initial uniform 0.01–0.3; every neuron's weights rescaled to sum 78.4 (mean 0.100) at the start and after every STDP update; w_max 1 |
| STDP | on a neuron's spike: + lr+ × input trace × (w_max − w); on an input spike: − lr− × neuron trace × w; lr+ 0.01, lr− 0.0001; traces τ 20 ms |
| training | 9 epochs, batches of 32 images run in parallel (one set of weights; updates averaged over the batch) |
| scoring during training | every 300 batches (9,600 images): learning off, neurons labelled from training images 0–19,999, accuracy on test images 0–999 |
| final test | learning off: neurons labelled from training images 0–59,999, accuracy on test images 0–9,999 |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset -65 mV, τ_m 100 ms, no refractory period); pixels → Poisson spikes with probability 0.1 × intensity per ms (at most 100 Hz), 350 ms per image, no rest between images, no input normalisation. A neuron's label is the digit it fires most for on average; a test image is classified as the label whose neurons fire the most spikes in total.

## Results

- **Final test: 85.67 % on 10,000 test images** (± 0.35 standard error); labels from 60,000 training images, on which 1,572 of 1,600 neurons fired
- Per digit (%): 0: 96.4 · 1: 98.0 · 2: 83.8 · 3: 76.4 · 4: 76.5 · 5: 71.1 · 6: 91.2 · 7: 84.4 · 8: 89.8 · 9: 86.3
- Neurons per label: 0: 342 · 1: 26 · 2: 344 · 3: 77 · 4: 86 · 5: 56 · 6: 74 · 7: 40 · 8: 459 · 9: 68
- Snapshots during training (20,000 labelling / 1,000 test images): mean of the last 3 epochs 84.8 %, best 86.3 %, last 85.9 %
- Per epoch (mean of its snapshots): 59.7 · 76.4 · 79.9 · 84.0 · 84.2 · 84.9 · 84.6 · 84.9 · 85.0
- BindsNET-style estimate on the training stream (windows of 224 images), mean of the last 3 epochs: "all" 87.0 %, "proportion" 87.7 %
- **Unassigned at the end: 28 of 1,600 neurons** (never fired on the 60,000 labelling images of the final test, so they cast no votes)
- Hijacking diagnostics (168 windows of 3,200 images): 661 neurons recruited (top-100 weight share ≥ 0.35), 939 still untrained at the end; hijacker index (share of a window's weight change carried by its 20 biggest movers) median 0.10, last 0.07
- Hijacker window 1 (`hijack_window_1.png`): training images 25,600–28,800; neuron 864 was recruited in it and fired 5.3 % of its spikes (85× a fair share)
- Hijacker window 2 (`hijack_window_2.png`): training images 163,200–166,400; neuron 134 was recruited in it and fired 2.6 % of its spikes (42× a fair share)
- Hijacker window 3 (`hijack_window_3.png`): training images 326,400–329,600; neuron 382 was recruited in it and fired 1.2 % of its spikes (19× a fair share)
- θ at the end: median 1.75 mV, 90th percentile 20.93 mV, max 38.86 mV
- Run time: 85 min (training 84 min; per epoch 9 · 9 · 9 · 9 · 9 · 9 · 9 · 9 · 9 min)

Files: `run.json` (every setting and number above), `model.npz` (weights, thresholds, final labels), `accuracy-time_*.png` / `.npz` (snapshot and BindsNET-style curves), `confusion_matrix_*.png` (final test), `theta_templates.png` (every neuron's weights and θ), `activity_by_recruitment.png`, `hijack_window_*.png`, `neuron_counts.png`, `hijacker_index.png`, `winner_age.png` and `hijack.npz` (hijacking diagnostics, windows of 3,200 training images).

The batch's README (one folder up) has the questions behind this run.
