#!/usr/bin/env bash
# results_for_cnn_replication, batch 3 (2026-11-28), two-layer part (three-layer part: unity/submit_three_layer.sh; both write
# to the same folder). The linear probe (batch 2) showed that layer 1's spike counts hold far more digit information (96.6 %
# read linearly) than the 400-neuron top layer keeps (89-90 %): the top layer's few hundred whole-digit prototypes are the
# bottleneck. This batch gives the top layer 1,600 and 6,400 neurons on the best settings (MNIST: k = 2; Fashion-MNIST with input
# normalisation: k = 3), with 20,000 labelling images (a large layer needs more than 2,000) and snapshots every 900 batches
# (labelling is the expensive part), plus 400-neuron controls with the same labelling. Runs go to
# new_architecture_testing/snn_multi_layered_unshared/results_for_cnn_replication/03_batch3_more_top_neurons_15-20ep_20261128/
# (its README.md lists the questions). Batch 2's version of this script: git show 72e6026:unity/submit_multi_layer.sh
#
#   bash unity/submit_multi_layer.sh smoke              # ON YOUR OWN COMPUTER, no queue: each job's exact configuration on
#                                                       # tiny settings, one after another -> pass / fail per job
#   bash unity/submit_multi_layer.sh smoke c3_n1600     # ... only the jobs named
#   bash unity/submit_multi_layer.sh                    # the 10 jobs on Unity
#   bash unity/submit_multi_layer.sh c3_n6400 c3_f6400  # only the jobs named (e.g. to resubmit failed ones)
#
# Fashion-MNIST is downloaded to <repo>/data/FashionMNIST on first use. Unity compute nodes may have no internet, so in Unity
# mode this script downloads it first, here on the login node (with the snn environment active), before submitting.
# Local smoke runs use the python on your PATH (activate the project's environment first) or PYTHON=/path/to/python.
set -euo pipefail
cd "$(dirname "$0")/.."                         # repo root
S=new_architecture_testing/snn_multi_layered_unshared/multi_layer_unshared.py
SDIR=$(dirname "$S")
OUT=results_for_cnn_replication/03_batch3_more_top_neurons_15-20ep_20261128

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

COMMON="--theta-tau 30000 --snapshot-interval 900 --assign-images 20000 --results-dir $OUT"   # 20k labelling images, snapshots every 900 batches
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
# time limits: the top layer's STDP and inhibition grow with its size, and the runs are 15-20 epochs long
T4=30:00:00; T16=3-00:00:00; T64=5-00:00:00                     # times with days go to the long QoS (see job())
FM="--dataset fmnist --input-norm"
# MNIST, k = 2 (batches 1-2: 89.0 % over three seeds with 400 neurons and 2,000 labelling images)
job c3_n400   $T4  $COMMON $E15 $BEST --l2-k 2 --neurons 400 --seed 0          # control: same labelling as the large layers
job c3_n1600  $T16 $COMMON $E15 $BEST --l2-k 2 --neurons 1600 --seed 0
job c3_n16s1  $T16 $COMMON $E15 $BEST --l2-k 2 --neurons 1600 --seed 1
job c3_n6400  $T64 $COMMON $E20 $BEST --l2-k 2 --neurons 6400 --seed 0
job c3_n64s1  $T64 $COMMON $E20 $BEST --l2-k 2 --neurons 6400 --seed 1
job c3_n16k3  $T16 $COMMON $E15 $BEST --l2-k 3 --neurons 1600 --seed 0         # k = 3 at 1,600
job c3_n16w1  $T16 $COMMON $E15 $BEST --neurons 1600 --seed 0                  # one winner at 1,600: what size alone does
# Fashion-MNIST with input normalisation, k = 3 (batch 2: 76.1 % over two seeds with 400 neurons)
job c3_f400   $T4  $COMMON $E15 $BEST $FM --l2-k 3 --neurons 400 --seed 0      # control
job c3_f1600  $T16 $COMMON $E15 $BEST $FM --l2-k 3 --neurons 1600 --seed 0
job c3_f6400  $T64 $COMMON $E20 $BEST $FM --l2-k 3 --neurons 6400 --seed 0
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
