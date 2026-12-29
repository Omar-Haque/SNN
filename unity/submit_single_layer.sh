#!/usr/bin/env bash
# single_layer_improvements, batch 2 (2026-12-29): the single-layer Diehl & Cook network
# (single_layer_improvements/snn_normalized_replicate_results.py) at 1,600 neurons. Batch 1: accuracy stays low while untrained
# neurons are still being recruited (each new recruit hijacks its window) and jumps when the last one is in: k = 2 ran out at
# 294k images and reached 92.14 % (Diehl & Cook: 91.9 %); k = 1 was still recruiting after 7 epochs (83.15 %). This batch
# tries to finish recruitment sooner: k = 1 for longer (9 epochs), k = 3, and theta_plus 0.5 (the 400-neuron sweep of
# new_architecture_testing/initial_testing reached 75 % ~10x sooner at 0.5 than at 0.05), each with the script's threshold
# decay (tau = 1e7 steps, ~914,000 images) and with tau = 100,000 images (the two-layer optimum). 8 runs. Runs go to
# single_layer_improvements/results/02_1600n_k1k2k3_longer_thetaplus0.5/ (its README.md lists the questions).
#
#   bash unity/submit_single_layer.sh smoke             # ON YOUR OWN COMPUTER, no queue: each job's exact configuration on
#                                                       # tiny settings, one after another -> pass / fail per job
#   bash unity/submit_single_layer.sh                   # the jobs on Unity
#   bash unity/submit_single_layer.sh s2_k1 s2_k3p_t    # only the jobs named (e.g. to resubmit failed ones)
#
# MNIST must be in <repo>/data/MNIST/raw (unity/setup_env.sh puts it there). Unity compute nodes may have no internet, so this
# script downloads it first, here on the login node (with the snn environment active), if it is missing.
# Local smoke runs use the python on your PATH (activate the project's environment first) or PYTHON=/path/to/python.
set -euo pipefail
cd "$(dirname "$0")/.."                         # repo root
S=single_layer_improvements/snn_normalized_replicate_results.py
SDIR=$(dirname "$S")
OUT=results/02_1600n_k1k2k3_longer_thetaplus0.5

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
# Job names stay <= 8 characters (squeue cuts them): k = winners per image, p = theta_plus 0.5, _t = tau 100,000 images.
# Batch 1 references (tau 1e7 steps, theta_plus 0.05, 7 epochs): k = 1 83.15 %, k = 2 92.14 %.
TAU="--theta-tau 100000"
# (1) k = 1, theta_plus 0.05, for longer: batch 1 ran out of time with 118 neurons untrained (predicted end of recruitment ~epoch 7.6)
job s2_k1     $T16 $COMMON --neurons 1600 --epochs 9 --seed 0
job s2_k1_t   $T16 $COMMON --neurons 1600 --epochs 9 --seed 0 $TAU
# (2) k = 2, theta_plus 0.5
job s2_k2p    $T16 $COMMON --neurons 1600 --epochs 7 --k 2 --theta-plus 0.5 --seed 0
job s2_k2p_t  $T16 $COMMON --neurons 1600 --epochs 7 --k 2 --theta-plus 0.5 --seed 0 $TAU
# (3) k = 3, theta_plus 0.05
job s2_k3     $T16 $COMMON --neurons 1600 --epochs 7 --k 3 --seed 0
job s2_k3_t   $T16 $COMMON --neurons 1600 --epochs 7 --k 3 --seed 0 $TAU
# (4) k = 3, theta_plus 0.5
job s2_k3p    $T16 $COMMON --neurons 1600 --epochs 7 --k 3 --theta-plus 0.5 --seed 0
job s2_k3p_t  $T16 $COMMON --neurons 1600 --epochs 7 --k 3 --theta-plus 0.5 --seed 0 $TAU
for n in $*; do [[ "$DONE" == *" $n "* ]] || echo "no job named $n in this batch"; done
if [ "$MODE" = local ]; then
    echo; echo "passed:${PASSED% }"; echo "failed:${FAILED% }"
    echo "logs and run folders: $SDIR/results/smoke_tests/"
    [ -z "${FAILED// /}" ] && [ -n "${PASSED// /}" ]
    exit
fi
squeue --me
