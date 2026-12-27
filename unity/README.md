# Running this project on Unity (unityhpc.org)

Nothing in the code is Mac-specific: every script picks `mps → cuda → cpu`, so on a Unity GPU node it prints
"Using CUDA." and runs as-is. Results land in the same `results/` folders as on the Mac (batch 4 onward:
`snn_multi_layered_unshared/results_2/<batch folder>/`, set by `--results-dir`). (CUDA and MPS draw different
random numbers from the same seed, so a Unity run is a new seed in effect, not a bit-for-bit repeat of a Mac run.)

## One-time setup
1. SSH key: account portal → SSH Keys → Generate Key; move the downloaded private key to `~/.ssh/`, `chmod 600` it,
   and add to `~/.ssh/config`:
   ```
   Host unity
       HostName login.unityhpc.org
       User <username>_<organization>_edu
       IdentityFile ~/.ssh/unity-privkey.key
   ```
   Then `ssh unity`. (Open OnDemand at https://ood.unity.rc.umass.edu gives a browser shell and file browser instead.)
2. Pick a place: `/work/pi_<your PI's username>/` is the intended location for job files (1 TB per group);
   `ls /work` / `id` show your groups. If you are not in a PI group yet, `~` (100 GB) works for this project — the
   whole repo with results is well under 1 GB.
3. Get the code and build the environment (login node, has internet):
   ```
   cd /work/pi_<pi>/        # or cd ~
   git clone https://github.com/Omar-Haque/SNN.git cooper     # or rsync the folder from the Mac, see below
   cd cooper
   bash unity/setup_env.sh  # conda env "snn" (torch, torchvision, snntorch, numpy, matplotlib) + MNIST into data/
   ```
   `data/` and `temp/` are git-ignored, so MNIST must be downloaded on Unity; the setup script does it.

## Running
Interactive check (30 min on a GPU node, shows the queue is fine and the code sees CUDA):
```
salloc -p gpu-preempt -t 00:30:00 --gpus=1 --mem=8G -c 4
module load conda/latest && conda activate snn
cd new_architecture_testing/snn_multi_layered_unshared && python multi_layer_unshared.py --smoke
exit
```
Batch jobs, submitted from the repo root (`unity/run.sbatch` wraps any script; logs in `unity/logs/`):
```
sbatch unity/run.sbatch new_architecture_testing/snn_multi_layered_unshared/multi_layer_unshared.py --l1-wta --l2-wta --seed 0
sbatch -p gpu-preempt -t 01:00:00 -J stdp unity/run.sbatch new_architecture_testing/STDP_testing/stdp_demo.py
bash unity/submit_multi_layer.sh          # the current batch (the script's header names it and its results_2/ folder)
bash unity/submit_multi_layer.sh smoke    # one short check job on tiny settings (results/smoke_tests/)
bash unity/submit_multi_layer.sh ml7_rd4 ml7_pool2_rd8   # resubmit only the jobs named (e.g. ones that failed)
bash unity/submit_three_layer.sh           # three_layer_architecture/: the current three-layer batch (same smoke / by-name options)
bash unity/submit_single_layer.sh          # single_layer_improvements/: the current single-layer batch (same smoke / by-name options)
squeue --me                               # state; PD = waiting, R = running
tail -f unity/logs/<name>-<jobid>.out     # the console output you normally watch
scancel <jobid>
```
GPU generations: the setup script installs the CUDA 12.6 PyTorch build on purpose — the default build has no kernels for
the older cards (GTX TITAN X, 1080 Ti, V100) that make up much of `gpu-preempt`, and fails with "no kernel image is
available for execution on the device". If you ever see that again: `pip install torch torchvision --index-url
https://download.pytorch.org/whl/cu126` inside the `snn` env, or restrict jobs to newer cards with
`--constraint=sm_75|sm_80|sm_86|sm_89|sm_90` (longer queue).

Bad nodes: a job that dies at its very first CUDA call (e.g. `CUDA error: an illegal memory access was encountered` in
`spikegen.rate`) while the same configuration runs elsewhere is a node problem, not the code. The log's `node` line
names the node (`node gypsum-gpuXXX | gpu: ...`); add it to the `--exclude=` line in `run.sbatch` and resubmit the failed
jobs by name. `gypsum-gpu083` is excluded since 2026-11-22 (all five batch-6 jobs sent there failed this way). `gypsum-gpu018` is excluded since 2026-11-26: two jobs there ran 2.3–3× slower than the
same-sized jobs elsewhere, and one hit its time limit.
A job that crashes leaves at most an empty run folder, which git does not see — so a failed job shows up as
"nothing to commit"; check `sacct --starttime today -o JobName,State,NodeList,Elapsed` or the logs.

Partitions: `gpu-preempt` for anything under 2 h (shortest wait; a preempted job is killed, and these scripts do not
checkpoint, so resubmit), `gpu` for longer runs (up to 48 h). Replotting/summaries are light enough for the login node.

## Getting results back
From the Mac (or push from Unity and pull):
```
rsync -rtlp unity:/work/pi_<pi>/cooper/new_architecture_testing/snn_multi_layered_unshared/results/ \
      ~/Desktop/Main/Labs/SNN/cooper/new_architecture_testing/snn_multi_layered_unshared/results/
```
(batch 4 onward: the same with `results_2/` in both paths)
To send the Mac copy up instead of cloning: `rsync -rtlp --exclude temp --exclude data --exclude __pycache__ ~/Desktop/Main/Labs/SNN/cooper unity:/work/pi_<pi>/`
