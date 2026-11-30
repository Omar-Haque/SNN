#!/usr/bin/env bash
# results_for_cnn_replication, batch 4 (2026-11-30): the adaptive threshold's decay time constant (--theta-tau) in a large top
# layer. Batch 3: a 1,600- or 6,400-neuron layer uses only ~700-1,050 of its neurons (the number used follows k, not size); the
# rest never move from their random weights. The threshold is what should make room for them: with a slower decay a busy
# neuron's threshold climbs further, with a faster one it stays low. Batch 3 used tau = 30,000 images (Diehl & Cook: ~20,000).
# This batch sweeps tau from 3,000 to 1,500,000 images on the best large layers (1,600 neurons, k = 2 and k = 3), plus two
# 6,400-neuron runs at slow decays. Runs go to
# new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication/04_batch4_threshold_decay_sweep_20261130/
# (its README.md lists the questions). Batch 3's version of this script: git show 1a291b6:unity/submit_multi_layer.sh
#
#   bash unity/submit_multi_layer.sh smoke              # ON YOUR OWN COMPUTER, no queue: each job's exact configuration on
#                                                       # tiny settings, one after another -> pass / fail per job
#   bash unity/submit_multi_layer.sh smoke c4a100k      # ... only the jobs named
#   bash unity/submit_multi_layer.sh                    # the 16 jobs on Unity
#   bash unity/submit_multi_layer.sh c4a3k c4b3k        # only the jobs named (e.g. to resubmit failed ones)
#
# Fashion-MNIST is downloaded to <repo>/data/FashionMNIST on first use. Unity compute nodes may have no internet, so in Unity
# mode this script downloads it first, here on the login node (with the snn environment active), before submitting.
# Local smoke runs use the python on your PATH (activate the project's environment first) or PYTHON=/path/to/python.
set -euo pipefail
cd "$(dirname "$0")/.."                         # repo root
S=new_architecture_testing/snn_multi_layered_unshared/multi_layer_unshared.py
SDIR=$(dirname "$S")
OUT=results_for_cnn_replication/04_batch4_threshold_decay_sweep_20261130

PY=${PYTHON:-python}
command -v "$PY" >/dev/null 2>&1 || PY=python3
if [[ "$PY" == */* ]]; then PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"; fi      # absolute: local runs cd into the script's folder
MODE=unity
if [ "${1:-}" = "smoke" ]; then
    MODE=local; shift
    if ! "$PY" -c "import torch, torchvision, snntorch" >/dev/null 2>&1; then
        echo "torch / torchvision / snntorch cannot be imported with '$PY'. Activate the project's environment, or run"
        echo "  PYTHON=/path/to/python bash unity/submit_multi_layer.sh smoke"
        exit 1
    fi
    LOGS=$SDIR/results/smoke_tests/logs; mkdir -p "$LOGS"
    echo "local smoke runs with $("$PY" -c 'import sys, torch; print(sys.executable, "| torch", torch.__version__)')"
fi
# Fashion-MNIST present? (both modes: locally it avoids a download inside the first smoke run; on Unity, compute nodes may be offline)
if [ ! -f data/FashionMNIST/raw/t10k-labels-idx1-ubyte ]; then
    echo "downloading Fashion-MNIST to data/FashionMNIST ..."
    if ! "$PY" -c "from torchvision import datasets; [datasets.FashionMNIST('data', train=t, download=True) for t in (True, False)]"; then
        echo "could not download Fashion-MNIST with '$PY'. On Unity: module load conda/latest && conda activate snn, then rerun."
        exit 1
    fi
fi

COMMON="--snapshot-interval 900 --assign-images 20000 --results-dir $OUT"   # as batch 3; --theta-tau is set per job
# epochs: 15 for 400 and 1,600 neurons, 20 for 6,400 (Diehl & Cook: 3 / 7 / 15 passes for 400 / 1,600 / 6,400; each neuron of a
# large layer wins few images per epoch). The controls get the same 15 epochs, so every size is compared at equal training.
E15="--epochs 15"; E20="--epochs 20"
SINGLE="--no-l1 --l2-wta"                                                       # batch 2's single-layer reference
BEST="--stride 2 --l1-readout-inhibition 8 --l1-wta --l2-wta --l2-drive 0.36 --l2-lr-mult 10"   # batch 6's best two-layer network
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
    # the job's own flags, then --smoke and the smoke results folder (later flags win, so --results-dir is overridden)
    if (cd "$SDIR" && "$PY" -u "$(basename "$S")" "$@" --smoke --results-dir results/smoke_tests) > "$log" 2>&1 && grep -q "run finished" "$log"; then
        echo "ok ($((SECONDS - t0)) s)"; PASSED="$PASSED$name "
    else
        echo "FAILED after $((SECONDS - t0)) s -- last lines of $log:"; tail -n 15 "$log" | sed 's/^/    /'; FAILED="$FAILED$name "
    fi
}
# time limits: batch 3 took ~7-8 h for 1,600 neurons x 15 epochs and ~28-29 h for 6,400 x 20
T16=30:00:00; T64=47:00:00                  # within 2 days: the ordinary gpu partition, no long QoS (shorter queue)
# references (batch 3, tau = 30,000): 1,600 neurons k = 2: 91.5 / 91.7 % (seeds 0 / 1), ~720 neurons used; k = 3: 92.0 %, ~1,050 used
# (a) 1,600 neurons, k = 2, 15 epochs: tau in images, from fast to slow decay
job c4a3k     $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 2 --theta-tau 3000 --seed 0
job c4a10k    $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 2 --theta-tau 10000 --seed 0
job c4a60k    $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 2 --theta-tau 60000 --seed 0
job c4a100k   $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 2 --theta-tau 100000 --seed 0
job c4a200k   $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 2 --theta-tau 200000 --seed 0
job c4a500k   $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 2 --theta-tau 500000 --seed 0
job c4a1500k  $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 2 --theta-tau 1500000 --seed 0
# (b) 1,600 neurons, k = 3, the same taus
job c4b3k     $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 3 --theta-tau 3000 --seed 0
job c4b10k    $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 3 --theta-tau 10000 --seed 0
job c4b60k    $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 3 --theta-tau 60000 --seed 0
job c4b100k   $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 3 --theta-tau 100000 --seed 0
job c4b200k   $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 3 --theta-tau 200000 --seed 0
job c4b500k   $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 3 --theta-tau 500000 --seed 0
job c4b1500k  $T16 $COMMON $E15 $BEST --neurons 1600 --l2-k 3 --theta-tau 1500000 --seed 0
# (c) 6,400 neurons, k = 2, 20 epochs, two slow decays (they take ~28 h, so they start now rather than after the sweep)
job c4c200k   $T64 $COMMON $E20 $BEST --neurons 6400 --l2-k 2 --theta-tau 200000 --seed 0
job c4c1500k  $T64 $COMMON $E20 $BEST --neurons 6400 --l2-k 2 --theta-tau 1500000 --seed 0
for n in $*; do [[ "$DONE" == *" $n "* ]] || echo "no job named $n in this batch"; done
if [ "$MODE" = local ]; then
    echo; echo "passed:${PASSED% }"; echo "failed:${FAILED% }"
    echo "logs and run folders: $SDIR/results/smoke_tests/"
    [ -z "${FAILED// /}" ] && [ -n "${PASSED// /}" ]
    exit
fi
squeue --me
# afterwards, on the login node (from the repo root):
#   conda activate snn && python new_architecture_testing/snn_multi_layered_unshared/summarize_multi_layer.py \
#       --results new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication
