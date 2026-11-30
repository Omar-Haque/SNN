<!-- written by new_architecture_testing/snn_multi_layered_unshared/describe_runs.py; rerun it to refresh -->
# unshared_p7s2f16_n6400_tp0.5_tau30k_ep20_seed0_l1wta_rd8_l2wta_k3_lab20k_drv0.36_lr10_fmnist_inorm_20261129-005406

two-layer network · Fashion-MNIST with per-image input normalisation · seed 0 · 20 epochs × 60,000 images · Unity job `c3_f6400` on gypsum-gpu089 (NVIDIA GeForce GTX TITAN X), 1765 min

**In short:** layer 1 = unshared 7×7 windows at stride 2 px (11×11 windows × 16 features = 1,936 neurons), learned at 200 mV and read at 8 mV; tie-break on. Layer 2 = 6400 neurons over all of layer 1, calibrated for 0.36 mV/ms, STDP × 10, lateral inhibition 200 mV, **3 winners per image**.

**Started with** (every setting not on this line is the default):
```
python multi_layer_unshared.py --theta-tau 30000 --snapshot-interval 900 --assign-images 20000 --results-dir results_for_cnn_replication/03_batch3_more_top_neurons_15-20ep_20261128 --epochs 20 --stride 2 --l1-readout-inhibition 8 --l1-wta --l2-wta --l2-drive 0.36 --l2-lr-mult 10 --dataset fmnist --input-norm --l2-k 3 --neurons 6400 --seed 0
```

## Settings

| | layer 1 | layer 2 (output) |
|---|---|---|
| reads | 7×7-pixel windows of the image | every layer-1 neuron (1,936 lines) |
| layout | 11×11 windows, stride 2 px, × 16 features = 1,936 neurons | 6400 neurons |
| inputs per neuron | 49 pixels | 1,936 |
| weights | unshared: each window has its own templates | fully connected |
| competition (lateral inhibition) | among the 16 features of a window | among all 6400 |
| inhibition while it learns | 200 mV (stage A) | 200 mV (stage B) |
| inhibition afterwards | 8 mV in stage B and scoring (`--l1-readout-inhibition`) | – |
| tie-break (`wta`: same-step winners → only the strongest fires) | on | on (replaced by the k-winner rule) |
| winners per image | – (competition is within each window, above) | k = 3: the first 3 neurons to reach threshold share each image (no inhibition among them, none at all until there are 3); every other neuron is silenced |
| adaptive threshold: θ+ (θ rises θ+/16 mV per spike), decay | 0.1, τ 2,000 images, one θ per neuron | 0.5, τ 30,000 images |
| weight scale | row sum 12 (mean 0.245), w_max 1.5 | calibrated for 0.36 mV/ms from layer 1's measured rate: mean 0.0731, row sum 141.6, w_max 0.731 |
| STDP rates lr+ / lr− | 1e-2 / 1e-4 | × 10 = 0.1 / 0.001 |
| training | stage A: up to 30,000 images, stops early once the templates stop changing; froze at 14,720 | stage B: 20 epochs × 60,000 images |
| pooling | none | – |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset −65 mV, τ_m 100 ms, threshold −52 mV + θ); pixels → Poisson spikes at 0.1 × intensity per ms, 350 ms per image; each image first scaled to the training set's mean intensity (`--input-norm`, pixels capped at 10); STDP traces τ 20 ms, weights renormalised to the row sum and clipped to w_max after each update; batches of 32; layer 1 frozen after stage A. Scoring: neurons labelled from training images 0–19,999; accuracy on test images 0–999 and on the same images shifted by up to ±2 px, every 900 batches (28,800 images). Other keys in run.json (arm, sweep, init, theta_init, anneal_at, top_k, ...) are fixed placeholders for the shared plotting code.

## Results

- **Held-out / shifted ±2 px, mean of the snapshots of the last 3 epochs: 79.3 / 58.7 %** (best snapshot 80.8 %; last 3 snapshots 78.6 / 59.0 %)
- Per epoch: 66.0 · 77.5 · 78.9 · 78.9 · 78.6 · 78.7 · 78.6 · 79.9 · 78.6 · 79.8 · 79.8 · 79.8 · 79.8 · 79.1 · 79.0 · 80.1 · 80.7 · 79.7 · 79.9 · 78.4
- Layer 1 alone (end of stage A, as the output layer): 62.3 / 46.2 %
- Layer 1's output into layer 2: 4.92 spikes per ms per image
- On the 1,000 test digits: 3.0 distinct layer-2 neurons and 31.3 layer-2 spikes per image; 1654 of 6400 neurons fired; median class purity 1.00 (share of a neuron's spikes from its top digit: ~1 = one-digit prototype) — F16 shows what each neuron fired for
- Run time: 1765 min

The batch's README (one folder up) has the questions behind this run and the comparison with the other runs.
