<!-- written by snn_normalized_replicate_results.py at the end of the run -->
# single_n6400_k2_tp0.5_ep15_seed0_20270101-233103

single-layer Diehl & Cook network · MNIST · 6,400 neurons · 15 epochs × 60,000 images · seed 0 · Unity job `s3_64a` on gypsum-gpu118 (NVIDIA GeForce GTX 1080 Ti), 641 min

**Started with** (every setting not on this line is the default):
```
python snn_normalized_replicate_results.py --assign-images 20000 --snapshot-interval 300 --final-test --templates --results-dir results/03_6400n_k2_thetaplus0.5_decay --neurons 6400 --epochs 15 --k 2 --theta-plus 0.5 --seed 0
```

## Settings

| | |
|---|---|
| neurons | 6,400 excitatory neurons, each connected to all 784 pixels |
| competition | k = 2: the first 2 neurons to reach threshold share each image (no inhibition among them, none at all until there are 2; same-ms ties go to the higher potential); every other neuron is then silenced (200 mV per winner spike, and its crossings are dropped) |
| adaptive threshold | threshold = -52 mV + θ; θ rises θ+/16 = 0.03125 mV per spike (θ+ = 0.5) and decays back with τ = 1e+07 steps ≈ 914,286 training images (one step = 1 ms of a whole batch of 32; Diehl & Cook: τ = 1e7 ms ≈ 20,000 images) |
| weights | initial uniform 0.01–0.3; every neuron's weights rescaled to sum 78.4 (mean 0.100) at the start and after every STDP update; w_max 1 |
| STDP | on a neuron's spike: + lr+ × input trace × (w_max − w); on an input spike: − lr− × neuron trace × w; lr+ 0.01, lr− 0.0001; traces τ 20 ms |
| training | 15 epochs, batches of 32 images run in parallel (one set of weights; updates averaged over the batch) |
| scoring during training | every 300 batches (9,600 images): learning off, neurons labelled from training images 0–19,999, accuracy on test images 0–999 |
| final test | learning off: neurons labelled from training images 0–59,999, accuracy on test images 0–9,999 |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset -65 mV, τ_m 100 ms, no refractory period); pixels → Poisson spikes with probability 0.1 × intensity per ms (at most 100 Hz), 350 ms per image, no rest between images, no input normalisation. A neuron's label is the digit it fires most for on average; a test image is classified as the label whose neurons fire the most spikes in total.

## Results

- **Final test: 95.32 % on 10,000 test images** (± 0.21 standard error); labels from 60,000 training images, on which 6,396 of 6,400 neurons fired
- Per digit (%): 0: 98.1 · 1: 99.1 · 2: 97.4 · 3: 94.6 · 4: 94.9 · 5: 94.6 · 6: 97.2 · 7: 93.5 · 8: 92.5 · 9: 90.9
- Neurons per label: 0: 830 · 1: 337 · 2: 752 · 3: 713 · 4: 587 · 5: 601 · 6: 653 · 7: 562 · 8: 741 · 9: 620
- Snapshots during training (20,000 labelling / 1,000 test images): mean of the last 3 epochs 94.2 %, best 95.2 %, last 94.3 %
- Per epoch (mean of its snapshots): 69.4 · 86.5 · 90.1 · 91.0 · 91.9 · 92.3 · 92.8 · 92.9 · 93.3 · 93.5 · 93.7 · 94.4 · 94.2 · 94.1 · 94.2
- BindsNET-style estimate on the training stream (windows of 224 images), mean of the last 3 epochs: "all" 94.8 %, "proportion" 95.9 %
- **Unassigned at the end: 4 of 6,400 neurons** (never fired on the 60,000 labelling images of the final test, so they cast no votes)
- Hijacking diagnostics (281 windows of 3,200 images): 6,400 neurons recruited (top-100 weight share ≥ 0.35), 0 still untrained at the end; hijacker index (share of a window's weight change carried by its 20 biggest movers) median 0.01, last 0.01
- Hijacker window 1 (`hijack_window_1.png`): training images 73,600–76,800; neuron 5725 was recruited in it and fired 0.2 % of its spikes (10× a fair share)
- θ at the end: median 84.81 mV, 90th percentile 97.49 mV, max 121.23 mV
- Run time: 641 min (training 635 min; per epoch 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 min)

Files: `run.json` (every setting and number above), `model.npz` (weights, thresholds, final labels), `accuracy-time_*.png` / `.npz` (snapshot and BindsNET-style curves), `confusion_matrix_*.png` (final test), `theta_templates.png` (every neuron's weights and θ), `activity_by_recruitment.png`, `hijack_window_*.png`, `neuron_counts.png`, `hijacker_index.png`, `winner_age.png` and `hijack.npz` (hijacking diagnostics, windows of 3,200 training images).

The batch's README (one folder up) has the questions behind this run.
