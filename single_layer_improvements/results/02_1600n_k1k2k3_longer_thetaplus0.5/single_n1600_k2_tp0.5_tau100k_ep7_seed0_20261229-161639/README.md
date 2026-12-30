<!-- written by snn_normalized_replicate_results.py at the end of the run -->
# single_n1600_k2_tp0.5_tau100k_ep7_seed0_20261229-161639

single-layer Diehl & Cook network · MNIST · 1,600 neurons · 7 epochs × 60,000 images · seed 0 · Unity job `s2_k2p_t` on gypsum-gpu110 (NVIDIA GeForce GTX 1080 Ti), 116 min

**Started with** (every setting not on this line is the default):
```
python snn_normalized_replicate_results.py --assign-images 20000 --snapshot-interval 300 --final-test --templates --results-dir results/02_1600n_k1k2k3_longer_thetaplus0.5 --neurons 1600 --epochs 7 --k 2 --theta-plus 0.5 --seed 0 --theta-tau 100000
```

## Settings

| | |
|---|---|
| neurons | 1,600 excitatory neurons, each connected to all 784 pixels |
| competition | k = 2: the first 2 neurons to reach threshold share each image (no inhibition among them, none at all until there are 2; same-ms ties go to the higher potential); every other neuron is then silenced (200 mV per winner spike, and its crossings are dropped) |
| adaptive threshold | threshold = -52 mV + θ; θ rises θ+/16 = 0.03125 mV per spike (θ+ = 0.5) and decays back with τ = 1.09e+06 steps ≈ 100,000 training images (one step = 1 ms of a whole batch of 32; Diehl & Cook: τ = 1e7 ms ≈ 20,000 images) |
| weights | initial uniform 0.01–0.3; every neuron's weights rescaled to sum 78.4 (mean 0.100) at the start and after every STDP update; w_max 1 |
| STDP | on a neuron's spike: + lr+ × input trace × (w_max − w); on an input spike: − lr− × neuron trace × w; lr+ 0.01, lr− 0.0001; traces τ 20 ms |
| training | 7 epochs, batches of 32 images run in parallel (one set of weights; updates averaged over the batch) |
| scoring during training | every 300 batches (9,600 images): learning off, neurons labelled from training images 0–19,999, accuracy on test images 0–999 |
| final test | learning off: neurons labelled from training images 0–59,999, accuracy on test images 0–9,999 |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset -65 mV, τ_m 100 ms, no refractory period); pixels → Poisson spikes with probability 0.1 × intensity per ms (at most 100 Hz), 350 ms per image, no rest between images, no input normalisation. A neuron's label is the digit it fires most for on average; a test image is classified as the label whose neurons fire the most spikes in total.

## Results

- **Final test: 94.21 % on 10,000 test images** (± 0.23 standard error); labels from 60,000 training images, on which 1,600 of 1,600 neurons fired
- Per digit (%): 0: 97.9 · 1: 98.4 · 2: 96.4 · 3: 93.9 · 4: 94.2 · 5: 90.5 · 6: 96.8 · 7: 93.2 · 8: 91.8 · 9: 88.3
- Neurons per label: 0: 212 · 1: 83 · 2: 193 · 3: 177 · 4: 143 · 5: 143 · 6: 166 · 7: 137 · 8: 189 · 9: 157
- Snapshots during training (20,000 labelling / 1,000 test images): mean of the last 3 epochs 93.0 %, best 94.2 %, last 92.9 %
- Per epoch (mean of its snapshots): 78.3 · 90.4 · 91.6 · 92.6 · 92.9 · 93.2 · 92.9
- BindsNET-style estimate on the training stream (windows of 224 images), mean of the last 3 epochs: "all" 93.0 %, "proportion" 93.9 %
- **Unassigned at the end: 0 of 1,600 neurons** (never fired on the 60,000 labelling images of the final test, so they cast no votes)
- Hijacking diagnostics (131 windows of 3,200 images): 1,600 neurons recruited (top-100 weight share ≥ 0.35), 0 still untrained at the end; hijacker index (share of a window's weight change carried by its 20 biggest movers) median 0.03, last 0.03
- No hijacker window was found (no window whose most active neuron was recruited in it)
- θ at the end: median 63.25 mV, 90th percentile 77.90 mV, max 108.62 mV
- Run time: 116 min (training 115 min; per epoch 16 · 16 · 16 · 17 · 16 · 17 · 17 min)

Files: `run.json` (every setting and number above), `model.npz` (weights, thresholds, final labels), `accuracy-time_*.png` / `.npz` (snapshot and BindsNET-style curves), `confusion_matrix_*.png` (final test), `theta_templates.png` (every neuron's weights and θ), `activity_by_recruitment.png`, `hijack_window_*.png`, `neuron_counts.png`, `hijacker_index.png`, `winner_age.png` and `hijack.npz` (hijacking diagnostics, windows of 3,200 training images).

The batch's README (one folder up) has the questions behind this run.
