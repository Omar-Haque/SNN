<!-- written by three_layer_architecture/describe_runs.py; rerun it to refresh -->
# 3L_l1p7s2f16rd8a2inh200_l2b3s1f16_l2rd4_l3n400_l3k2_lab20k_ep15_seed0_20261129-014229

three-layer network · MNIST · seed 0 · 15 epochs × 60,000 images in stage B · Unity job `t3_n400` on gypsum-gpu021 (Tesla M40 24GB), 518 min

**In short:** layer 1 learned with 200 mV within-window inhibition; it then ran at 200 mV while layer 2 learned and at 8 mV in stage B and for scoring. Layer 2 = 3×3-window blocks (11×11 px) at a stride of 1 window, 16 features per block (1,296 neurons); it learned at 200 mV and was read at 4 mV. Layer 3 = 400 neurons reading layer 2 only, **2 winners per image**.

**Started with** (every setting not on this line is the default):
```
python three_layer.py --results-dir ../new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication/03_batch3_more_top_neurons_15-20ep_20261128 --snapshot-interval 900 --assign-images 20000 --epochs 15 --l1-a2-inhibition 200 --l2-readout-inhibition 4 --l2-stride 1 --l3-k 2 --l3-neurons 400 --seed 0
```
Note in the submit script: *control: same labelling as the large layers*

## Settings

| | layer 1 | layer 2 | layer 3 |
|---|---|---|---|
| reads | 7×7-pixel windows of the image | 3×3 neighbouring layer-1 windows (11×11 px), all 16 features of each | every layer-2 neuron |
| layout | 11×11 windows, stride 2 px, × 16 features = 1,936 neurons | 9×9 blocks, stride 1 window, × 16 features = 1,296 neurons | 400 neurons |
| inputs per neuron | 49 pixels | 144 | 1,296 |
| weights | unshared: each window has its own 16 templates | unshared: each block has its own | fully connected |
| competition (lateral inhibition) | among the 16 features of a window | among the 16 features of a block | among all 400 |
| inhibition while it learns | 200 mV (stage A) | 200 mV (stage A2) | 200 mV (stage B) |
| inhibition afterwards | 200 mV while layer 2 learns (stage A2); 8 mV in stage B and scoring | 4 mV in stage B and scoring | – |
| tie-break (`wta`: same-step winners → only the strongest fires) | on | on | on (replaced by the k-winner rule) |
| winners per image | one per window at 200 mV, runner-ups too at lower inhibition | one per block at 200 mV, runner-ups too at lower inhibition | k = 2: the first 2 neurons to reach threshold share the image (no inhibition among them, none until there are 2); the rest are silenced |
| adaptive threshold: θ+ (θ rises θ+/16 mV per spike), decay | 0.1, τ 2,000 images | 0.1, τ 2,000 images | 0.5, τ 30,000 images |
| weight scale | row sum 12 (mean 0.245), w_max 1.5 | calibrated (drive × 1): mean 1.627, row sum 234.3, w_max 9.97 | calibrated for 0.36 mV/ms: mean 0.0469, row sum 60.8, w_max 0.469 |
| STDP rates lr+ / lr− | 1e-2 / 1e-4 | × 1 = 0.01 / 0.0001 | × 10 = 0.1 / 0.001 |
| training | stage A: up to 30,000 images, stops early once the templates stop changing; froze at 30,016 | stage A2: up to 30,000 images, same early stop; froze at 30,016 | stage B: 15 epochs × 60,000 images |
| pooling | none | none | – |

Fixed in the code for every run: leaky integrate-and-fire neurons (rest and reset −65 mV, τ_m 100 ms, threshold −52 mV + θ); pixels → Poisson spikes at 0.1 × intensity per ms, 350 ms per image, no input normalisation; STDP traces τ 20 ms, weights renormalised to the row sum and clipped to w_max after each update; batches of 32; layers frozen once their stage ends. Calibration: layer 2's and layer 3's weight scales are set from the measured input rate (mean weight = drive ÷ rate, w_max = 10 × mean for layer 3). Scoring: neurons labelled from training images 0–19,999; accuracy on test images 0–999 and on the same images shifted by up to ±2 px, every 900 batches (28,800 images).

## Results

- **Held-out / shifted ±2 px, mean of the snapshots of the last 3 epochs: 87.4 / 56.9 %** (best snapshot 88.5 %; last 3 snapshots 87.3 / 57.1 %)
- Per epoch: 75.9 · 86.7 · 88.3 · 87.6 · 87.9 · 88.1 · 88.4 · 87.7 · 87.8 · 87.8 · 87.2 · 87.6 · 87.2 · 87.7 · 87.2
- Layer 1 alone (end of stage A, as the output layer): 68.4 / 49.0 %
- Layer 2 alone (end of stage A2, at its learning inhibition): 65.8 / 48.4 %
- Input into layer 3: 7.68 spikes per ms per image
- Never fired on the 1,000 test digits: 2 of 1,296 layer-2 neurons, 29 of 400 layer-3 neurons
- Median class purity on the test digits (share of a neuron's spikes from its top digit: ~1 = one-digit prototype): layer 2 0.28, layer 3 1.00
- Run time: 518 min

The batch's README (one folder up) has the questions behind this run and the comparison with the other runs.
