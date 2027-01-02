# 03 — batch 3: 6,400 neurons, k = 2, θ⁺ 0.5, three threshold decays, 15 epochs (2027-01-01, Unity)

## Purpose
Batch 2 found the setting that works at 1,600 neurons: θ⁺ 0.5 ends recruitment by ~80,000 images, and every θ⁺ 0.5 run reached
93.9–94.4 % on the 10,000 test images (best: k = 2, the script's decay, 94.40 %). After recruitment, accuracy levels off (under
1 point gained between epochs 3 and 7), so 95 % most likely needs more neurons: Diehl & Cook reached 95.0 % with 6,400 after 15
passes over the training set. This batch scales batch 2's best setting to 6,400 neurons and varies only the threshold decay,
which is the open question at this size: each neuron now wins four times fewer images, so its threshold builds up four times
more slowly, and a decay that is too fast erases it before it can push the busy neurons aside (what stalled recruitment at
θ⁺ 0.05 with τ = 100k in batch 2).

- **The script's decay** (τ = 1e7 steps, ~914,000 images): what batch 2's best run used.
- **τ = 400,000 images**: the two-layer study's rule of thumb, best τ ≈ 110–125 × N/k images (~100k at 1,600 neurons, ~400k at
  6,400 with k = 2). In that study's 6,400-neuron runs, τ = 200k still left 2,121 neurons untrained.
- **τ = 100,000 images**: what worked at 1,600 neurons; the rule predicts it is too fast here.

## Configuration
3 jobs (`bash unity/submit_single_layer.sh`, from the repo root). Common to every job: `--neurons 6400 --epochs 15 --k 2
--theta-plus 0.5 --seed 0 --assign-images 20000 --snapshot-interval 300 --final-test --templates`, hijacking diagnostics on
(windows of 3,200 images).

| job | θ decay |
|---|---|
| `s3_64a` | the script's (~914k images) |
| `s3_64b` | τ = 400k images (`--theta-tau 400000`) |
| `s3_64c` | τ = 100k images (`--theta-tau 100000`) |

Above 1,600 neurons `theta_templates.png` is one tiled image of all 6,400 templates plus a map of θ in the same layout (one
subplot per neuron would take matplotlib very long). Expected run time: ~40–50 min per epoch (k = 2 took ~17 min per epoch at
1,600 neurons; the two-layer runs got ~3× slower per epoch from 1,600 to 6,400 top neurons), ~10–13 h per run; limit 40 h.

## What to watch
- **The final test against 95.0 %** (Diehl & Cook, 6,400 neurons). At that level a 10,000-image score is good to ±0.2 points.
- **When recruitment ends** (untrained neurons reach 0), against ~80,000 images at 1,600 neurons, and whether accuracy jumps there.
- **Untrained and unassigned neurons at the end**, above all with τ = 100k: does it stall as the rule predicts?
- **θ at the end** and the snapshot curve: does accuracy level off, and after how many epochs?
- **Time per epoch**, for sizing later 6,400-neuron batches.

## Results (Unity, 2027-01-01–02, GTX 1080 Ti: 42 min per epoch, ~10.7 h per run)

| job | θ decay | **final test** | recruitment ended | untrained · unassigned at the end | θ median at the end | snapshots ≥ 90 % · ≥ 93 % from |
|---|---|---|---|---|---|---|
| `s3_64a` | script's (~914k images) | **95.32 %** (± 0.21) | 332,800 images (epoch 5.5) | 0 · 4 | 84.8 mV | 130k · 358k images |
| `s3_64b` | τ = 400k images | 95.27 % (± 0.21) | 473,600 (epoch 7.9; ≤ 64 left from 234k) | 0 · 4 | 61.5 mV | 178k · 439k |
| `s3_64c` | τ = 100k images | 94.09 % (± 0.24) | never (68 left) | 68 · 110 | 29.7 mV | 218k · 358k |

Snapshots per epoch (20,000 labelling / 1,000 test images), `s3_64a`: 69.4 · 86.5 · 90.1 · 91.0 · 91.9 · 92.3 · 92.8 · 92.9 · 93.3 ·
93.5 · 93.7 · 94.4 · 94.2 · 94.1 · 94.2.

- **95 % reached with one layer: 95.32 %** on the 10,000 test images (`s3_64a`: 6,400 neurons, k = 2, θ⁺ 0.5, the script's decay,
  15 epochs), against Diehl & Cook's 95.0 % at the same size. τ = 400k gives the same (95.27 %; the two differ by less than the
  noise of either).
- **τ = 100k is too fast at 6,400 neurons, as the two-layer rule predicted** (best τ ≈ 110–125 × N/k images, ~400k here):
  68 neurons never trained and 110 never fire on the labelling images, and the final test is 1.2 points lower.
- **Recruitment takes about four times as long as at 1,600 neurons**: it ends at 333,000 images with the script's decay, against
  77,000 at 1,600 (batch 2, same setting). With τ = 400k the last ~64 neurons trickle in until 474,000.
- **Accuracy levels off after ~12 epochs**: the snapshots reach 94.4 % in epoch 12 and stay at 94.1–94.2 % after it.
- Every neuron of the two good runs is used: 4 of 6,400 unassigned at the end.

One seed per run.
