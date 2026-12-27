#!/usr/bin/env bash
# single_layer_improvements, batch 1 (2026-12-27): the single-layer Diehl & Cook network
# (single_layer_improvements/snn_normalized_replicate_results.py) at 1,600 neurons, as it stands and with 2 winners per image (--k 2). The aim of this line of work: 95 % on MNIST
# with one layer, then back to the multi-layer networks. Diehl & Cook reached 91.9 % with 1,600 neurons after 7 passes over the
# training set, and 95.0 % only with 6,400 after 15. k = 2 (the first 2 neurons to reach threshold share each image; no
# inhibition until there are 2) gave the two-layer network its biggest gain. Both runs record the hijacking diagnostics
# (windows of 3,200 images). Runs go to
# single_layer_improvements/results/01_batch1_1600_neurons_20261227/ (its README.md lists the questions).
#
#   bash unity/submit_single_layer.sh smoke             # ON YOUR OWN COMPUTER, no queue: each job's exact configuration on
#                                                       # tiny settings, one after another -> pass / fail per job
#   bash unity/submit_single_layer.sh                   # the jobs on Unity
#   bash unity/submit_single_layer.sh s1_n1600          # only the jobs named (e.g. to resubmit a failed one)
#
# MNIST must be in <repo>/data/MNIST/raw (unity/setup_env.sh puts it there). Unity compute nodes may have no internet, so this
# script downloads it first, here on the login node (with the snn environment active), if it is missing.
# Local smoke runs use the python on your PATH (activate the project's environment first) or PYTHON=/path/to/python.
set -euo pipefail
cd "$(dirname "$0")/.."                         # repo root
S=single_layer_improvements/snn_normalized_replicate_results.py
SDIR=$(dirname "$S")
OUT=results/01_batch1_1600_neurons_20261227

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
# time limit: the 1,600-neuron two-layer runs took ~32 min per epoch; this layer is cheaper, but nodes differ by up to ~3x.
# Within 2 days: the ordinary gpu partition, no long QoS (shorter queue). Job names stay <= 8 characters (squeue cuts them).
T16=16:00:00
# Diehl & Cook's 1,600-neuron network: 7 passes over the training set, 91.9 % on the 10,000 test images
job s1_n1600  $T16 $COMMON --neurons 1600 --epochs 7 --seed 0
# the same with 2 winners per image (two-layer study: 89.0 % over three seeds with k = 2 vs 85.9 % with one winner)
job s1_k2     $T16 $COMMON --neurons 1600 --epochs 7 --k 2 --seed 0
for n in $*; do [[ "$DONE" == *" $n "* ]] || echo "no job named $n in this batch"; done
if [ "$MODE" = local ]; then
    echo; echo "passed:${PASSED% }"; echo "failed:${FAILED% }"
    echo "logs and run folders: $SDIR/results/smoke_tests/"
    [ -z "${FAILED// /}" ] && [ -n "${PASSED// /}" ]
    exit
fi
squeue --me
