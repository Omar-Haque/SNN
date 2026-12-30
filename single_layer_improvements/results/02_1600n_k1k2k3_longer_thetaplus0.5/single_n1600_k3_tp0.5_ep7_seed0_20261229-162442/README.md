<!-- written by snn_normalized_replicate_results.py at the end of the run -->
# single_n1600_k3_tp0.5_ep7_seed0_20261229-162442

single-layer Diehl & Cook network · MNIST · 1,600 neurons · 7 epochs × 60,000 images · seed 0 · Unity job `s2_k3p` on gypsum-gpu150 (NVIDIA GeForce GTX 1080 Ti), 128 min

**Started with** (every setting not on this line is the default):
```
python snn_normalized_replicate_results.py --assign-images 20000 --snapshot-interval 300 --final-test --templates --results-dir results/02_1600n_k1k2k3_longer_thetaplus0.5 --neurons 1600 --epochs 7 --k 3 --theta-plus 0.5 --seed 0
```

## Settings

| | |
|---|---|
| neurons | 1,600 excitatory neurons, each connected to all 784 pixels |
| competition | k = 3: the first 3 neurons to reach threshold share each image (no inhibition among them, none at all until there are 3; same-ms ties go to the higher potential); every other neuron is then silenced (200 mV per winner spike, and its crossings are dropped) |
| adaptive threshold | threshold = -52 mV + θ; θ rises θ+/16 = 0.03125 mV per spike (θ+ = 0.5) and decays back with τ = 1e+07 steps ≈ 914,286 training images (one step = 1 ms of a whole batch of 32; Diehl & Cook: τ = 1e7 ms ≈ 20,000 images) |
| weights | initial uniform 0.01–0.3; every neuron's weights rescaled to sum 78.4 (mean 0.100) at the start and after every STDP update; w_max 1 |
| STDP | on a neuron's spike: + lr+ × input trace × (w_max − w); on an input spike: − lr− × neuron trace × w; lr+ 0.01, lr− 0.0001; traces τ 20 ms |
| training | 7 epochs, batches of 32 images run in parallel (one set of weights; updates averaged over the batch) |
| scoring during training | every 300 batches (9,600 images): learning off, neurons labelled from training images 0–19,999, accuracy on test images 0–999 |
| final test | learning off: neurons labelled from training images 0–59,999, accuracy on test images 0–9,999 |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset -65 mV, τ_m 100 ms, no refractory period); pixels → Poisson spikes with probability 0.1 × intensity per ms (at most 100 Hz), 350 ms per image, no rest between images, no input normalisation. A neuron's label is the digit it fires most for on average; a test image is classified as the label whose neurons fire the most spikes in total.

## Results

- **Final test: 93.89 % on 10,000 test images** (± 0.24 standard error); labels from 60,000 training images, on which 1,600 of 1,600 neurons fired
- Per digit (%): 0: 98.9 · 1: 97.2 · 2: 96.1 · 3: 90.4 · 4: 88.8 · 5: 92.0 · 6: 97.7 · 7: 90.6 · 8: 93.4 · 9: 93.4
- Neurons per label: 0: 219 · 1: 84 · 2: 188 · 3: 169 · 4: 138 · 5: 139 · 6: 166 · 7: 138 · 8: 197 · 9: 162
- Snapshots during training (20,000 labelling / 1,000 test images): mean of the last 3 epochs 93.7 %, best 94.5 %, last 93.1 %
- Per epoch (mean of its snapshots): 82.4 · 92.3 · 93.4 · 93.9 · 93.9 · 93.6 · 93.6
- BindsNET-style estimate on the training stream (windows of 224 images), mean of the last 3 epochs: "all" 94.0 %, "proportion" 94.2 %
- **Unassigned at the end: 0 of 1,600 neurons** (never fired on the 60,000 labelling images of the final test, so they cast no votes)
- Hijacking diagnostics (131 windows of 3,200 images): 1,600 neurons recruited (top-100 weight share ≥ 0.35), 0 still untrained at the end; hijacker index (share of a window's weight change carried by its 20 biggest movers) median 0.03, last 0.03
- No hijacker window was found (no window whose most active neuron was recruited in it)
- θ at the end: median 169.49 mV, 90th percentile 195.39 mV, max 237.80 mV
- Run time: 128 min (training 127 min; per epoch 17 · 18 · 18 · 18 · 18 · 18 · 18 min)

Files: `run.json` (every setting and number above), `model.npz` (weights, thresholds, final labels), `accuracy-time_*.png` / `.npz` (snapshot and BindsNET-style curves), `confusion_matrix_*.png` (final test), `theta_templates.png` (every neuron's weights and θ), `activity_by_recruitment.png`, `hijack_window_*.png`, `neuron_counts.png`, `hijacker_index.png`, `winner_age.png` and `hijack.npz` (hijacking diagnostics, windows of 3,200 training images).

The batch's README (one folder up) has the questions behind this run.
