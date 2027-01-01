# 02 — batch 2: finishing recruitment sooner: k = 1 for longer, k = 3, θ⁺ 0.5, two threshold decays (2026-12-29, Unity)

## Purpose
Batch 1 showed what holds the 1,600-neuron single layer back. While untrained neurons remain, each new recruit takes over a
large share of a window's spikes and held-out accuracy stays low; when the last neuron is recruited, accuracy jumps. k = 2 ran
out of untrained neurons at 294,400 images and reached 92.14 % (Diehl & Cook: 91.9 %); k = 1 was still recruiting after 7
epochs (118 neurons left) and reached 83.15 %. This batch asks what makes recruitment finish sooner, and whether accuracy then
jumps sooner:
- **k = 1 for 9 epochs**: at its epoch-7 rate batch 1's k = 1 run would have run out at ~453,000 images (epoch 7.6). Does it,
  and does accuracy jump there as it did for k = 2?
- **θ⁺ 0.5** (θ rises 0.031 mV per spike instead of 0.003): a hijack lasts until the recruit's threshold has caught up with
  the trained neurons', so a larger θ⁺ should shorten each hijack. In the 400-neuron sweep
  (`new_architecture_testing/initial_testing`, k = 1, 1 epoch) θ⁺ 0.5 reached 75 % after 13–16k images against ~130k at 0.05,
  with the same ~85 % level. The trained neurons' thresholds also end higher (~66 mV above base against ~35 mV at 400 neurons).
- **k = 3**: does a third winner per image recruit faster still, and does it cost accuracy? (Two-layer study, 1,600 top
  neurons: k = 3 92.8 % at τ 60k, k = 2 93.0 % at τ 100k.)
- **τ = 100,000 images** against the script's decay (τ = 1e7 steps ≈ 914,000 images, so θ barely decays): 100k was the
  optimum of the two-layer τ sweep, and slow decay there let thresholds run away (79 % at τ = 1.5M). With θ⁺ 0.5 that matters
  more. Which way it moves recruitment speed is open: a faster decay keeps the trained neurons' thresholds lower (a smaller gap
  for a recruit to close) but also lowers each recruit's own.

## Configuration
8 jobs (`bash unity/submit_single_layer.sh`, from the repo root). Common to every job: `--neurons 1600 --seed 0
--assign-images 20000 --snapshot-interval 300 --final-test --templates`, hijacking diagnostics on (windows of 3,200 images).

| job | k | θ⁺ | θ decay | epochs |
|---|---|---|---|---|
| `s2_k1` | 1 | 0.05 | script's (≈ 914k images) | 9 |
| `s2_k1_t` | 1 | 0.05 | τ = 100k images | 9 |
| `s2_k2p` | 2 | 0.5 | script's | 7 |
| `s2_k2p_t` | 2 | 0.5 | τ = 100k images | 7 |
| `s2_k3` | 3 | 0.05 | script's | 7 |
| `s2_k3_t` | 3 | 0.05 | τ = 100k images | 7 |
| `s2_k3p` | 3 | 0.5 | script's | 7 |
| `s2_k3p_t` | 3 | 0.5 | τ = 100k images | 7 |

`--theta-tau` is in training images; the script converts it to steps (θ decays once per step, and one step advances a
batch of 32 images by 1 ms, so τ = 100k images = 1.09 million steps). References from batch 1 (θ⁺ 0.05, script's decay,
7 epochs): k = 1 83.15 %, k = 2 92.14 %. Not in this batch: k = 2 with θ⁺ 0.05 at τ = 100k, so at k = 2 the effect of τ is
measured only at θ⁺ 0.5.

## What to watch
- **When recruitment ends** in each run (untrained neurons reach 0; the diagonal in `activity_by_recruitment.png` stops), and
  whether held-out accuracy jumps there.
- **θ⁺ 0.5 against 0.05**: how much sooner recruitment ends; the final θ median (does it run away with the script's decay?);
  the final test.
- **τ = 100k against the script's decay**, at each k and θ⁺.
- **k = 3 against k = 2**: recruitment speed, final test, and time per epoch.
- The final test (all 10,000 test images) is the number to compare; batch 1's k = 2 is the bar: 92.14 %.

## Results (Unity, 2026-12-29)

Final test = labels from all 60,000 training images, accuracy on all 10,000 test images (± 0.23–0.35 standard error).
"Recruitment ended" = the first 3,200-image window with no untrained neuron left. `batch2_runs.csv` has every number;
`batch2_recruitment_accuracy.png` (made by `plot_batch2.py`, which reads this batch's and batch 1's run folders) shows
untrained neurons and held-out accuracy over training for each k.

| run | k | θ⁺ | decay | epochs | **final test** | recruitment ended | untrained · unassigned at the end | θ median at the end |
|---|---|---|---|---|---|---|---|---|
| batch 1 | 1 | 0.05 | script's | 7 | 83.15 | not finished | 118 · 0 | 24.3 mV |
| `s2_k1` | 1 | 0.05 | script's | 9 | 90.13 | 521,600 (epoch 8.7) | 0 · 0 | 27.9 mV |
| `s2_k1_t` | 1 | 0.05 | 100k | 9 | 85.67 | not finished | 939 · 28 | 1.8 mV |
| batch 1 | 2 | 0.05 | script's | 7 | 92.14 | 294,400 | 0 · 0 | 37.9 mV |
| `s2_k2p` | 2 | 0.5 | script's | 7 | **94.40** | 76,800 | 0 · 0 | 135.3 mV |
| `s2_k2p_t` | 2 | 0.5 | 100k | 7 | 94.21 | 83,200 | 0 · 0 | 63.2 mV |
| `s2_k3` | 3 | 0.05 | script's | 7 | 93.33 | 185,600 | 0 · 0 | 49.2 mV |
| `s2_k3_t` | 3 | 0.05 | 100k | 7 | 90.53 | not finished | 289 · 238 | 22.5 mV |
| `s2_k3p` | 3 | 0.5 | script's | 7 | 93.89 | 83,200 | 0 · 0 | 169.5 mV |
| `s2_k3p_t` | 3 | 0.5 | 100k | 7 | 94.20 | 67,200 | 0 · 0 | 77.5 mV |

Held-out snapshots per epoch (20,000 labelling / 1,000 test images), θ⁺ 0.5 runs: k = 2 78.5 · 90.5 · 92.3 · 92.5 · 92.9 ·
92.9 · 93.3 (script's decay), 78.3 · 90.4 · 91.6 · 92.6 · 92.9 · 93.2 · 92.9 (100k); k = 3 82.4 · 92.3 · 93.4 · 93.9 · 93.9 ·
93.6 · 93.6, 81.8 · 91.9 · 92.6 · 92.9 · 92.7 · 93.0 · 93.1. Batch 1's k = 2 for comparison: 48.9 · 56.9 · 56.1 · 57.9 · 71.0 ·
89.6 · 90.4.

- **θ⁺ 0.5 is the largest gain so far.** Recruitment ends at 67,000–83,000 images instead of 186,000–294,000 (θ⁺ 0.05, k = 2
  and 3), the snapshots pass 90 % in epoch 2 instead of epoch 6, and all four θ⁺ 0.5 runs land at 93.9–94.4 %. The best,
  **k = 2 with the script's decay, reaches 94.40 %**: 2.5 points above Diehl & Cook's 1,600-neuron result, 0.6 short of 95 %.
  No window of a θ⁺ 0.5 run qualifies as a hijacker window (a just-recruited neuron firing ≥ 10× a fair share of the window's
  spikes): the hijacks are now too short to dominate 3,200 images.
- **Why there is no hijacking at θ⁺ 0.5** (measured from `hijack.npz`, windows while untrained neurons remain): with θ⁺ 0.05
  neurons are recruited a few at a time (median 3–28 per window) and the window's most active neuron fires 30–75× a fair
  share of its spikes; with θ⁺ 0.5 they are recruited in cohorts (up to 180–290 in one window) and no neuron fires more than
  2–3× a fair share. A recruit faces a similar threshold gap in millivolts (32–40 mV against 20–28), but each spike closes
  ten times more of it, so it catches up after ~50–80 won images instead of ~180–270, and it shares the window with hundreds
  of other recruits. Hijacking is a regime of the threshold competition, not a separate mechanism: it appears when a fresh
  neuron needs many spikes to catch up and neurons join one at a time.
- **Once recruitment is fast, k and the decay matter little.** The four θ⁺ 0.5 runs are within 0.5 points of each other, about
  the size of the noise of a single run. τ = 100k keeps the thresholds lower (median 63–78 mV against 135–170 mV) without
  costing accuracy.
- **τ = 100k with θ⁺ 0.05 stalls recruitment.** k = 1 ends with 939 neurons never trained (85.67 %), k = 3 with 289 untrained
  and 238 unassigned (90.53 %); their median thresholds are 1.8 and 22.5 mV. At 0.003 mV per spike the decay removes the
  threshold rise about as fast as it builds up, so the busy neurons never become hard enough to beat for an untrained one.
  θ⁺ and τ act together: how high thresholds can climb depends on both.
- **k = 1 does finish, late.** Recruitment ended at 521,600 images (epoch 8.7; batch 1's rate predicted ~453,000, but it slowed
  near the end), and accuracy rose with it: 79.5 % in epoch 7, 84.6 in epoch 8, 88.4 in epoch 9, final test 90.13 %. The same
  mechanism as k = 2, just slower.
- **At θ⁺ 0.05, k = 3 beats k = 2** (93.33 against 92.14 %) because it finishes recruiting sooner (185,600 against 294,400 images).
- **After recruitment, accuracy levels off.** The θ⁺ 0.5 runs' snapshots gain under 1 point between epoch 3 and epoch 7, so more
  epochs at 1,600 neurons are unlikely to reach 95 %. Diehl & Cook's 95.0 % took 6,400 neurons.
- Time per epoch: 9 min for k = 1, 16–18 min for k = 2 and 3 (23 min for k = 3 with θ⁺ 0.05).

One seed per run; differences under ~0.7 points between two runs are within the noise of the final test.
