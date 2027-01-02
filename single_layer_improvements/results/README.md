# single_layer_improvements / results

**Aim:** get the single-layer Diehl & Cook network (`../snn_normalized_replicate_results.py`) to **95 % on MNIST**, then go back
to the multi-layer networks (`new_architecture_testing/`, `three_layer_architecture/`) with what it teaches.

**Reference points**
- Diehl & Cook (2015), scored on all 10,000 test images: 100 / 400 / 1,600 / 6,400 neurons → 82.9 / 87.0 / 91.9 / 95.0 %,
  trained on 40,000 examples / 3 / 7 / 15 passes over the training set. 95 % took 6,400 neurons.
- Ours so far (scored on 1,000 test images, ±0.8 points): best two-layer network 93.0 %
  (`new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication/04_batch4_threshold_decay_sweep_20261130/`).

**How runs are scored** (every run folder's README.md lists its own settings and numbers)
- Snapshots during training, learning off: neurons labelled from the first `--assign-images` training images, accuracy on
  the first `--eval-images` test images (defaults 2,000 / 1,000).
- Final test (`--final-test`), learning off: labels from all 60,000 training images, accuracy on all 10,000 test images,
  as Diehl & Cook report it. At 95 % a 10,000-image score is good to about ±0.2 points; this is the number to compare.

| batch | question | jobs | result |
|---|---|---|---|
| [01](01_batch1_1600_neurons_20261227/) | Where does our single layer stand at 1,600 neurons, trained like Diehl & Cook's (7 passes)? Does k = 2 help it as it helped the two-layer network? What limits it (hijacking diagnostics, unassigned neurons)? | 2 | **k = 2: 92.14 %** on the 10,000 test images (Diehl & Cook at 1,600 neurons: 91.9 %); k = 1: 83.15 %. Accuracy jumps when the last untrained neuron is recruited (k = 2 at 294k images: ~66 → ~90 %); k = 1 was still recruiting at the end. No neuron unassigned in either. |
| [02](02_1600n_k1k2k3_longer_thetaplus0.5/) | Can recruitment finish sooner, and accuracy jump sooner? k = 1 for 9 epochs, k = 3, θ⁺ 0.5, each with the script's threshold decay and with τ = 100k images | 8 | **k = 2, θ⁺ 0.5: 94.40 %** (best so far); every θ⁺ 0.5 run 93.9–94.4 %, recruitment over by 67–83k images. τ = 100k stalls recruitment at θ⁺ 0.05 (85.7 / 90.5 %), harmless at 0.5. k = 1 finishes recruiting at epoch 8.7 → 90.1 %. Accuracy plateaus after recruitment: 95 % likely needs more neurons. |
| [03](03_6400n_k2_thetaplus0.5_decay/) | Does batch 2's best setting (k = 2, θ⁺ 0.5) reach 95 % at 6,400 neurons, and which threshold decay does that size need (the script's, 400k or 100k images)? | 3 | **95.32 %** (script's decay; τ 400k: 95.27 %) — 95 % reached with one layer (Diehl & Cook: 95.0 %). τ 100k too fast at this size: 94.09 %, 110 neurons unassigned. Recruitment ends at 333k images (4× the 1,600-neuron time); accuracy levels off after ~12 epochs. |
| [04 → two-layer study, batch 05](../../new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication/05_single_vs_two_layer_full_test_20270102/) | The best single layers (1,600 and 6,400 neurons) against the best two-layer network, all with the same final test, unshifted and shifted ±2 px | 3 | pending |
