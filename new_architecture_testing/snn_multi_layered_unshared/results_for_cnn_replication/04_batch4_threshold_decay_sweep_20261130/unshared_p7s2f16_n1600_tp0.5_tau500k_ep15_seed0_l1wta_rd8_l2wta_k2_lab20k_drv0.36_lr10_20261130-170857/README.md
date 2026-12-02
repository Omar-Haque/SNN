<!-- written by new_architecture_testing/snn_multi_layered_unshared/describe_runs.py; rerun it to refresh -->
# unshared_p7s2f16_n1600_tp0.5_tau500k_ep15_seed0_l1wta_rd8_l2wta_k2_lab20k_drv0.36_lr10_20261130-170857

two-layer network · MNIST · seed 0 · 15 epochs × 60,000 images · Unity job `c4a500k` on gypsum-gpu078 (NVIDIA GeForce GTX TITAN X), 391 min

**In short:** layer 1 = unshared 7×7 windows at stride 2 px (11×11 windows × 16 features = 1,936 neurons), learned at 200 mV and read at 8 mV; tie-break on. Layer 2 = 1600 neurons over all of layer 1, calibrated for 0.36 mV/ms, STDP × 10, lateral inhibition 200 mV, **2 winners per image**.

**Started with** (every setting not on this line is the default):
```
python multi_layer_unshared.py --snapshot-interval 900 --assign-images 20000 --results-dir results_for_cnn_replication/04_batch4_threshold_decay_sweep_20261130 --epochs 15 --stride 2 --l1-readout-inhibition 8 --l1-wta --l2-wta --l2-drive 0.36 --l2-lr-mult 10 --neurons 1600 --l2-k 2 --theta-tau 500000 --seed 0
```

## Settings

| | layer 1 | layer 2 (output) |
|---|---|---|
| reads | 7×7-pixel windows of the image | every layer-1 neuron (1,936 lines) |
| layout | 11×11 windows, stride 2 px, × 16 features = 1,936 neurons | 1600 neurons |
| inputs per neuron | 49 pixels | 1,936 |
| weights | unshared: each window has its own templates | fully connected |
| competition (lateral inhibition) | among the 16 features of a window | among all 1600 |
| inhibition while it learns | 200 mV (stage A) | 200 mV (stage B) |
| inhibition afterwards | 8 mV in stage B and scoring (`--l1-readout-inhibition`) | – |
| tie-break (`wta`: same-step winners → only the strongest fires) | on | on (replaced by the k-winner rule) |
| winners per image | – (competition is within each window, above) | k = 2: the first 2 neurons to reach threshold share each image (no inhibition among them, none at all until there are 2); every other neuron is silenced |
| adaptive threshold: θ+ (θ rises θ+/16 mV per spike), decay | 0.1, τ 2,000 images, one θ per neuron | 0.5, τ 500,000 images |
| weight scale | row sum 12 (mean 0.245), w_max 1.5 | calibrated for 0.36 mV/ms from layer 1's measured rate: mean 0.1079, row sum 208.8, w_max 1.079 |
| STDP rates lr+ / lr− | 1e-2 / 1e-4 | × 10 = 0.1 / 0.001 |
| training | stage A: up to 30,000 images, stops early once the templates stop changing; froze at 30,016 | stage B: 15 epochs × 60,000 images |
| pooling | none | – |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset −65 mV, τ_m 100 ms, threshold −52 mV + θ); pixels → Poisson spikes at 0.1 × intensity per ms, 350 ms per image, no input normalisation; STDP traces τ 20 ms, weights renormalised to the row sum and clipped to w_max after each update; batches of 32; layer 1 frozen after stage A. Scoring: neurons labelled from training images 0–19,999; accuracy on test images 0–999 and on the same images shifted by up to ±2 px, every 900 batches (28,800 images). Other keys in run.json (arm, sweep, init, theta_init, anneal_at, top_k, ...) are fixed placeholders for the shared plotting code.

## Results

- **Held-out / shifted ±2 px, mean of the snapshots of the last 3 epochs: 85.6 / 57.8 %** (best snapshot 89.6 %; last 3 snapshots 85.3 / 57.5 %)
- Per epoch: 70.4 · 86.8 · 87.8 · 88.8 · 88.6 · 87.9 · 86.7 · 87.0 · 86.5 · 85.5 · 86.1 · 85.5 · 85.7 · 86.0 · 84.9
- Layer 1 alone (end of stage A, as the output layer): 68.4 / 49.0 %
- Layer 1's output into layer 2: 3.34 spikes per ms per image
- On the 1,000 test digits: 1.8 distinct layer-2 neurons and 6.9 layer-2 spikes per image; 930 of 1600 neurons fired; median class purity 1.00 (share of a neuron's spikes from its top digit: ~1 = one-digit prototype) — F16 shows what each neuron fired for
- Run time: 391 min

The batch's README (one folder up) has the questions behind this run and the comparison with the other runs.
