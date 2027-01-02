#!/usr/bin/env bash
# results_for_cnn_replication, batch 5 (2027-01-02): the best single-layer and the best two-layer networks, scored the same way.
# Both scripts now end with the same final test (labels from all 60,000 training images, accuracy on all 10,000 test images and
# on the same images shifted by up to +-2 px with the same fixed shifts) and record shifted accuracy at every snapshot. The
# earlier two-layer numbers were snapshots only (1,000 test images), so this batch re-runs, unchanged otherwise:
#   c5_two  the best two-layer network (results_for_cnn_replication batch 4: 1,600 output neurons, k = 2, tau 100k; 93.0 % on
#           snapshots)
#   c5_s16  the best single layer at the same size (single_layer_improvements batch 2: 1,600 neurons, k = 2, theta_plus 0.5;
#           94.40 % final test)
#   c5_s64  the best single layer overall (single_layer_improvements batch 3: 6,400 neurons, k = 2, theta_plus 0.5; 95.32 %)
# All three runs go to new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication/
# 05_single_vs_two_layer_full_test_20270102/ (its README.md lists the questions).
#
#   bash unity/submit_comparison.sh smoke              # ON YOUR OWN COMPUTER, no queue: each job's exact configuration on tiny
#                                                      # settings, one after another -> pass / fail per job
#   bash unity/submit_comparison.sh                    # the jobs on Unity
#   bash unity/submit_comparison.sh c5_two             # only the jobs named (e.g. to resubmit a failed one)
#
# MNIST must be in <repo>/data/MNIST/raw (unity/setup_env.sh puts it there); if it is missing this script downloads it here
# first (Unity compute nodes may have no internet). Local smoke runs use the python on your PATH or PYTHON=/path/to/python.
set -euo pipefail
cd "$(dirname "$0")/.."                         # repo root
TWO=new_architecture_testing/snn_multi_layered_unshared/multi_layer_unshared.py
ONE=single_layer_improvements/snn_normalized_replicate_results.py
OUT_TWO=results_for_cnn_replication/05_single_vs_two_layer_full_test_20270102                                     # relative to TWO's folder
OUT_ONE=../new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication/05_single_vs_two_layer_full_test_20270102   # relative to ONE's folder

PY=${PYTHON:-python}
command -v "$PY" >/dev/null 2>&1 || PY=python3
if [[ "$PY" == */* ]]; then PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"; fi      # absolute: local runs cd into the script's folder
MODE=unity
if [ "${1:-}" = "smoke" ]; then
    MODE=local; shift
    if ! "$PY" -c "import torch, torchvision, snntorch" >/dev/null 2>&1; then
        echo "torch / torchvision / snntorch cannot be imported with '$PY'. Activate the project's environment, or run"
        echo "  PYTHON=/path/to/python bash unity/submit_comparison.sh smoke"
        exit 1
    fi
    echo "local smoke runs with $("$PY" -c 'import sys, torch; print(sys.executable, "| torch", torch.__version__)')"
fi
if [ ! -f data/MNIST/raw/t10k-labels-idx1-ubyte ]; then
    echo "downloading MNIST to data/MNIST ..."
    if ! "$PY" -c "from torchvision import datasets; [datasets.MNIST('data', train=t, download=True) for t in (True, False)]"; then
        echo "could not download MNIST with '$PY'. On Unity: module load conda/latest && conda activate snn, then rerun."
        exit 1
    fi
fi

WANT=" $* "; DONE=" "; PASSED=" "; FAILED=" "
job() {   # job NAME TIME SCRIPT ARGS...: run / submit unless job names were given on the command line and NAME is not one of them
    local name=$1 t=$2 s=$3; shift 3
    if [ -n "${WANT// /}" ] && [[ "$WANT" != *" $name "* ]]; then return; fi
    DONE="$DONE$name "
    if [ "$MODE" = unity ]; then
        local qos=""; [[ "$t" == *-* ]] && qos="--qos=long"   # a time with days (D-HH:MM:SS) needs Unity's long QoS (> 2 days, at most 5 days)
        sbatch -t "$t" $qos -J "$name" unity/run.sbatch "$s" "$@"
        return
    fi
    local sdir; sdir=$(dirname "$s"); mkdir -p "$sdir/results/smoke_tests/logs"
    local log="$sdir/results/smoke_tests/logs/$name.log" t0=$SECONDS
    printf "smoke %-10s ... " "$name"
    # the job's own flags, then --smoke and the smoke results folder (later flags win)
    if (cd "$sdir" && "$PY" -u "$(basename "$s")" "$@" --smoke --results-dir results/smoke_tests) > "$log" 2>&1 && grep -q "run finished" "$log"; then
        echo "ok ($((SECONDS - t0)) s)"; PASSED="$PASSED$name "
    else
        echo "FAILED after $((SECONDS - t0)) s -- last lines of $log:"; tail -n 15 "$log" | sed 's/^/    /'; FAILED="$FAILED$name "
    fi
}
# Time limits, within 2 days (the ordinary gpu partition): the original runs took 7.9 h (c5_two), 2 h (c5_s16) and 10.7 h
# (c5_s64); the final test adds ~10-30 min; nodes differ by up to ~3x. Job names stay <= 8 characters (squeue cuts them).
# c5_two: exactly batch 4's best run (unshared_p7s2f16_n1600_tp0.5_tau100k_..._k2_...), plus the final test
job c5_two  30:00:00 $TWO --snapshot-interval 900 --assign-images 20000 --epochs 15 --stride 2 --l1-readout-inhibition 8 --l1-wta --l2-wta \
                          --l2-drive 0.36 --l2-lr-mult 10 --neurons 1600 --l2-k 2 --theta-tau 100000 --seed 0 --final-test --results-dir $OUT_TWO
# c5_s16 / c5_s64: exactly single_layer_improvements batch 2's s2_k2p and batch 3's s3_64a (the final test was already in them)
job c5_s16  16:00:00 $ONE --neurons 1600 --epochs 7 --k 2 --theta-plus 0.5 --seed 0 --assign-images 20000 --snapshot-interval 300 \
                          --final-test --templates --results-dir $OUT_ONE
job c5_s64  40:00:00 $ONE --neurons 6400 --epochs 15 --k 2 --theta-plus 0.5 --seed 0 --assign-images 20000 --snapshot-interval 300 \
                          --final-test --templates --results-dir $OUT_ONE
for n in $*; do [[ "$DONE" == *" $n "* ]] || echo "no job named $n in this batch"; done
if [ "$MODE" = local ]; then
    echo; echo "passed:${PASSED% }"; echo "failed:${FAILED% }"
    [ -z "${FAILED// /}" ] && [ -n "${PASSED// /}" ]
    exit
fi
squeue --me
