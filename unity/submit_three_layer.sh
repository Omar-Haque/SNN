#!/usr/bin/env bash
# results_for_cnn_replication, batch 3 (2026-11-28), three-layer part (two-layer part: unity/submit_multi_layer.sh; both write
# to new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication/03_batch3_more_top_neurons_15-20ep_20261128/, whose
# README.md lists the questions). Layer 3 with 1,600 and 6,400 neurons on the best three-layer network (batch 3's tl3_a2r4_b3s1
# with k = 2 in layer 3: 87.1 % over two seeds), 20,000 labelling images, snapshots every 900 batches, and a 400-neuron control
# with the same labelling. Batch 2's version of this script: git show 72e6026:unity/submit_three_layer.sh
#
#   bash unity/submit_three_layer.sh smoke              # ON YOUR OWN COMPUTER, no queue: each job's exact configuration on
#                                                       # tiny settings, one after another -> pass / fail per job
#   bash unity/submit_three_layer.sh smoke t3_n1600     # ... only the jobs named
#   bash unity/submit_three_layer.sh smoke-unity        # the default configuration's smoke run as one short Unity job
#   bash unity/submit_three_layer.sh                    # the 4 jobs on Unity
#   bash unity/submit_three_layer.sh t3_n6400           # only the jobs named (e.g. to resubmit failed ones)
#
# Local smoke runs use the python on your PATH (activate the project's environment first) or PYTHON=/path/to/python;
# SMOKE_DEVICE=cpu forces the CPU (default: MPS on a Mac, else CUDA, else CPU). Each writes a log and a run folder (figures
# included) to three_layer_architecture/results/smoke_tests/.
set -euo pipefail
cd "$(dirname "$0")/.."                         # repo root
S=three_layer_architecture/three_layer.py
OUT=../new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication/03_batch3_more_top_neurons_15-20ep_20261128   # relative to three_layer_architecture/

MODE=unity
if [ "${1:-}" = "smoke-unity" ]; then
    sbatch -p gpu-preempt -t 00:30:00 -J tl_smoke unity/run.sbatch $S --smoke --results-dir results/smoke_tests
    squeue --me
    exit 0
fi
if [ "${1:-}" = "smoke" ]; then
    MODE=local; shift
    PY=${PYTHON:-python}
    command -v "$PY" >/dev/null 2>&1 || PY=python3
    if [[ "$PY" == */* ]]; then PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"; fi    # absolute: the runs cd into the script's folder
    if ! "$PY" -c "import torch, torchvision, snntorch" >/dev/null 2>&1; then
        echo "torch / torchvision / snntorch cannot be imported with '$PY'. Activate the project's environment, or run"
        echo "  PYTHON=/path/to/python bash unity/submit_three_layer.sh smoke"
        exit 1
    fi
    LOGS=three_layer_architecture/results/smoke_tests/logs; mkdir -p "$LOGS"
    echo "local smoke runs with $("$PY" -c 'import sys, torch; print(sys.executable, "| torch", torch.__version__)')"
fi

COMMON="--results-dir $OUT --snapshot-interval 900 --assign-images 20000"
E15="--epochs 15"; E20="--epochs 20"   # 15 epochs for 400 / 1,600 layer-3 neurons, 20 for 6,400 (see submit_multi_layer.sh)                     # everything else is three_layer.py's defaults (see its README)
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
    printf "smoke %-20s ... " "$name"
    # the job's own flags, then --smoke and the smoke results folder (later flags win, so --results-dir is overridden)
    if (cd three_layer_architecture && "$PY" -u three_layer.py "$@" --smoke --results-dir results/smoke_tests ${SMOKE_DEVICE:+--device "$SMOKE_DEVICE"}) \
            > "$log" 2>&1 && grep -q "run finished" "$log"; then
        echo "ok ($((SECONDS - t0)) s)"; PASSED="$PASSED$name "
    else
        echo "FAILED after $((SECONDS - t0)) s -- last lines of $log:"; tail -n 15 "$log" | sed 's/^/    /'; FAILED="$FAILED$name "
    fi
}
T4=2-00:00:00; T16=4-00:00:00; T64=5-00:00:00    # batch 2: ~3.5 h for 6 epochs with 400 layer-3 neurons; times with days use the long QoS
B3K2="--l1-a2-inhibition 200 --l2-readout-inhibition 4 --l2-stride 1 --l3-k 2"   # the best three-layer network, k = 2 in layer 3
job t3_n400     $T4  $COMMON $E15 $B3K2 --l3-neurons 400 --seed 0     # control: same labelling as the large layers
job t3_n1600    $T16 $COMMON $E15 $B3K2 --l3-neurons 1600 --seed 0
job t3_n16s1    $T16 $COMMON $E15 $B3K2 --l3-neurons 1600 --seed 1
job t3_n6400    $T64 $COMMON $E20 $B3K2 --l3-neurons 6400 --seed 0
for n in $*; do [[ "$DONE" == *" $n "* ]] || echo "no job named $n in this batch"; done
if [ "$MODE" = local ]; then
    echo; echo "passed:${PASSED% }"; echo "failed:${FAILED% }"
    echo "logs and run folders: three_layer_architecture/results/smoke_tests/"
    [ -z "${FAILED// /}" ] && [ -n "${PASSED// /}" ]
    exit
fi
squeue --me
# afterwards, on the login node (from the repo root):
#   conda activate snn && python three_layer_architecture/summarize_three_layer.py --results three_layer_architecture/results
