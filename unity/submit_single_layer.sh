#!/usr/bin/env bash
# single_layer_improvements, batch 3 (2027-01-01): the single-layer Diehl & Cook network
# (single_layer_improvements/snn_normalized_replicate_results.py) at 6,400 neurons. Batch 2 (1,600 neurons): theta_plus 0.5
# ends recruitment by ~80k images and every such run reaches 93.9-94.4 % (best: k = 2, theta_plus 0.5, the script's decay,
# 94.40 %); after recruitment accuracy levels off, so 95 % needs more neurons (Diehl & Cook: 95.0 % with 6,400 after 15
# passes). This batch scales the best setting to 6,400 neurons for 15 epochs and varies only the threshold decay: the
# script's (~914k images), 400k images (the two-layer rule of thumb, tau ~ 110-125 x N/k images) and 100k (what worked at
# 1,600, predicted too fast here). 3 runs. Runs go to single_layer_improvements/results/03_6400n_k2_thetaplus0.5_decay/
# (its README.md lists the questions).
#
#   bash unity/submit_single_layer.sh smoke             # ON YOUR OWN COMPUTER, no queue: each job's exact configuration on
#                                                       # tiny settings, one after another -> pass / fail per job
#   bash unity/submit_single_layer.sh                   # the jobs on Unity
#   bash unity/submit_single_layer.sh s3_64b            # only the jobs named (e.g. to resubmit a failed one)
#
# MNIST must be in <repo>/data/MNIST/raw (unity/setup_env.sh puts it there). Unity compute nodes may have no internet, so this
# script downloads it first, here on the login node (with the snn environment active), if it is missing.
# Local smoke runs use the python on your PATH (activate the project's environment first) or PYTHON=/path/to/python.
set -euo pipefail
cd "$(dirname "$0")/.."                         # repo root
S=single_layer_improvements/snn_normalized_replicate_results.py
SDIR=$(dirname "$S")
OUT=results/03_6400n_k2_thetaplus0.5_decay

PY=${PYTHON:-python}
command -v "$PY" >/dev/null 2>&1 || PY=python3
if [[ "$PY" == */* ]]; then PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"; fi      # absolute: local runs cd into the script's folder
MODE=unity
if [ "${1:-}" = "smoke" ]; then
    MODE=local; shift
    if ! "$PY" -c "import torch, torchvision, snntorch" >/dev/null 2>&1; then
        echo "torch / torchvision / snntorch cannot be imported with '$PY'. Activate the project's environment, or run"
        echo "  PYTHON=/path/to/python bash unity/submit_single_layer.sh smoke"
        exit 1
    fi
    LOGS=$SDIR/results/smoke_tests/logs; mkdir -p "$LOGS"
    echo "local smoke runs with $("$PY" -c 'import sys, torch; print(sys.executable, "| torch", torch.__version__)')"
fi
# MNIST present? (both modes: locally it avoids a download inside the first smoke run; on Unity, compute nodes may be offline)
if [ ! -f data/MNIST/raw/t10k-labels-idx1-ubyte ]; then
    echo "downloading MNIST to data/MNIST ..."
    if ! "$PY" -c "from torchvision import datasets; [datasets.MNIST('data', train=t, download=True) for t in (True, False)]"; then
        echo "could not download MNIST with '$PY'. On Unity: module load conda/latest && conda activate snn, then rerun."
        exit 1
    fi
fi

# Every job: labels from 20,000 training images and accuracy on 1,000 test images every 300 batches (9,600 images, ~6 per
# epoch; 2,000 labelling images leave many of 1,600 neurons without a label), then the final test (labels from all 60,000
# training images, accuracy on all 10,000 test images, as Diehl & Cook score it), the template image, and the hijacking
# diagnostics (on by default: windows of 100 batches = 3,200 images, their figures and hijack.npz).
COMMON="--assign-images 20000 --snapshot-interval 300 --final-test --templates --results-dir $OUT"
WANT=" $* "; DONE=" "; PASSED=" "; FAILED=" "
job() {   # job NAME TIME ARGS...: run / submit unless job names were given on the command line and NAME is not one of them
    local name=$1 t=$2; shift 2
    if [ -n "${WANT// /}" ] && [[ "$WANT" != *" $name "* ]]; then return; fi
    DONE="$DONE$name "
    if [ "$MODE" = unity ]; then
        local qos=""; [[ "$t" == *-* ]] && qos="--qos=long"   # a time with days (D-HH:MM:SS) needs Unity's long QoS (> 2 days, at most 5 days)
        sbatch -t "$t" $qos -J "$name" unity/run.sbatch $S "$@"
        return
    fi
    local log="$LOGS/$name.log" t0=$SECONDS
    printf "smoke %-16s ... " "$name"
    # the job's own flags, then --smoke (1 epoch of 3 batches, tiny snapshots and final test, into results/smoke_tests)
    if (cd "$SDIR" && "$PY" -u "$(basename "$S")" "$@" --smoke) > "$log" 2>&1 && grep -q "run finished" "$log"; then
        echo "ok ($((SECONDS - t0)) s)"; PASSED="$PASSED$name "
    else
        echo "FAILED after $((SECONDS - t0)) s -- last lines of $log:"; tail -n 15 "$log" | sed 's/^/    /'; FAILED="$FAILED$name "
    fi
}
# time limit: at 1,600 neurons k = 2 took ~17 min per epoch; going from 1,600 to 6,400 top neurons made the two-layer runs ~3x
# slower per epoch, so ~40-50 min per epoch, ~10-13 h for 15 epochs. Nodes differ by up to ~3x: 40 h keeps a margin and stays
# within 2 days (the ordinary gpu partition, no long QoS). Job names stay <= 8 characters (squeue cuts them).
T64=40:00:00
# k = 2, theta_plus 0.5 (batch 2's best at 1,600 neurons: 94.40 %), 6,400 neurons, 15 epochs (Diehl & Cook's 6,400-neuron training)
BEST64="--neurons 6400 --epochs 15 --k 2 --theta-plus 0.5 --seed 0"
job s3_64a    $T64 $COMMON $BEST64                          # the script's decay (1e7 steps, ~914,000 images)
job s3_64b    $T64 $COMMON $BEST64 --theta-tau 400000       # tau = 400k images: the two-layer rule for 6,400 neurons, k = 2
job s3_64c    $T64 $COMMON $BEST64 --theta-tau 100000       # tau = 100k images: what worked at 1,600 neurons
for n in $*; do [[ "$DONE" == *" $n "* ]] || echo "no job named $n in this batch"; done
if [ "$MODE" = local ]; then
    echo; echo "passed:${PASSED% }"; echo "failed:${FAILED% }"
    echo "logs and run folders: $SDIR/results/smoke_tests/"
    [ -z "${FAILED// /}" ] && [ -n "${PASSED// /}" ]
    exit
fi
squeue --me
