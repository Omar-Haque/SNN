<!-- written by snn_normalized_replicate_results.py at the end of the run -->
# single_n6400_k2_tp0.5_tau400k_ep15_seed0_20270101-233110

single-layer Diehl & Cook network · MNIST · 6,400 neurons · 15 epochs × 60,000 images · seed 0 · Unity job `s3_64b` on gypsum-gpu143 (NVIDIA GeForce GTX 1080 Ti), 639 min

**Started with** (every setting not on this line is the default):
```
python snn_normalized_replicate_results.py --assign-images 20000 --snapshot-interval 300 --final-test --templates --results-dir results/03_6400n_k2_thetaplus0.5_decay --neurons 6400 --epochs 15 --k 2 --theta-plus 0.5 --seed 0 --theta-tau 400000
```

## Settings

| | |
|---|---|
| neurons | 6,400 excitatory neurons, each connected to all 784 pixels |
| competition | k = 2: the first 2 neurons to reach threshold share each image (no inhibition among them, none at all until there are 2; same-ms ties go to the higher potential); every other neuron is then silenced (200 mV per winner spike, and its crossings are dropped) |
| adaptive threshold | threshold = -52 mV + θ; θ rises θ+/16 = 0.03125 mV per spike (θ+ = 0.5) and decays back with τ = 4.37e+06 steps ≈ 400,000 training images (one step = 1 ms of a whole batch of 32; Diehl & Cook: τ = 1e7 ms ≈ 20,000 images) |
| weights | initial uniform 0.01–0.3; every neuron's weights rescaled to sum 78.4 (mean 0.100) at the start and after every STDP update; w_max 1 |
| STDP | on a neuron's spike: + lr+ × input trace × (w_max − w); on an input spike: − lr− × neuron trace × w; lr+ 0.01, lr− 0.0001; traces τ 20 ms |
| training | 15 epochs, batches of 32 images run in parallel (one set of weights; updates averaged over the batch) |
| scoring during training | every 300 batches (9,600 images): learning off, neurons labelled from training images 0–19,999, accuracy on test images 0–999 |
| final test | learning off: neurons labelled from training images 0–59,999, accuracy on test images 0–9,999 |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset -65 mV, τ_m 100 ms, no refractory period); pixels → Poisson spikes with probability 0.1 × intensity per ms (at most 100 Hz), 350 ms per image, no rest between images, no input normalisation. A neuron's label is the digit it fires most for on average; a test image is classified as the label whose neurons fire the most spikes in total.

## Results

- **Final test: 95.27 % on 10,000 test images** (± 0.21 standard error); labels from 60,000 training images, on which 6,396 of 6,400 neurons fired
- Per digit (%): 0: 98.1 · 1: 98.8 · 2: 96.8 · 3: 94.1 · 4: 94.6 · 5: 94.2 · 6: 98.0 · 7: 93.2 · 8: 92.0 · 9: 92.6
- Neurons per label: 0: 833 · 1: 333 · 2: 762 · 3: 718 · 4: 572 · 5: 601 · 6: 649 · 7: 553 · 8: 757 · 9: 618
- Snapshots during training (20,000 labelling / 1,000 test images): mean of the last 3 epochs 93.9 %, best 94.8 %, last 94.1 %
- Per epoch (mean of its snapshots): 69.9 · 86.4 · 88.7 · 90.7 · 90.9 · 91.9 · 91.8 · 92.3 · 93.1 · 93.0 · 93.5 · 94.1 · 93.8 · 93.9 · 93.9
- BindsNET-style estimate on the training stream (windows of 224 images), mean of the last 3 epochs: "all" 94.9 %, "proportion" 95.8 %
- **Unassigned at the end: 4 of 6,400 neurons** (never fired on the 60,000 labelling images of the final test, so they cast no votes)
- Hijacking diagnostics (281 windows of 3,200 images): 6,400 neurons recruited (top-100 weight share ≥ 0.35), 0 still untrained at the end; hijacker index (share of a window's weight change carried by its 20 biggest movers) median 0.01, last 0.01
- Hijacker window 1 (`hijack_window_1.png`): training images 70,400–73,600; neuron 4070 was recruited in it and fired 0.2 % of its spikes (10× a fair share)
- θ at the end: median 61.54 mV, 90th percentile 75.58 mV, max 96.78 mV
- Run time: 639 min (training 633 min; per epoch 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 · 42 min)

Files: `run.json` (every setting and number above), `model.npz` (weights, thresholds, final labels), `accuracy-time_*.png` / `.npz` (snapshot and BindsNET-style curves), `confusion_matrix_*.png` (final test), `theta_templates.png` (every neuron's weights and θ), `activity_by_recruitment.png`, `hijack_window_*.png`, `neuron_counts.png`, `hijacker_index.png`, `winner_age.png` and `hijack.npz` (hijacking diagnostics, windows of 3,200 training images).

The batch's README (one folder up) has the questions behind this run.
