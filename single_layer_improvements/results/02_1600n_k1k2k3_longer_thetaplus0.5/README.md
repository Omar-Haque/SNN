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

## Results
(to be filled in when the runs finish)
