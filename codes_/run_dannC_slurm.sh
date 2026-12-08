#!/bin/bash
# One dANN-C condition, trainings in parallel (like the CDL script).
# sbatch run_dannC_slurm.sh FRACTION LAMBDA      (NJOBS = parallel trainings, default 24)
export FRACTION=$1 LAMBDA=$2
NJOBS=${NJOBS:-24}
THREADS=${THREADS_PER_RUN:-4}

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1

# Environment setup that worked on the cluster
module --force purge
source "$HOME/shared/ebrains_project/sc_venv_template/activate.sh"

echo "python: $(which python)"
python -c "import numpy, keras; keras.datasets.fashion_mnist.load_data(); print('ENV OK')" || exit 1

export DATA_DIR="../DATA_C"
FRAC_TAG=$(python -c "print(int(round(float('$FRACTION') * 100)))")
LAM_TAG=$(python -c "print(str(float('$LAMBDA')).replace('.', 'p'))")
export MODEL_DIR="$DATA_DIR/results_fmnist_1_layer/dend_ann_local_rfs_C_frac${FRAC_TAG}_lam${LAM_TAG}"
export LOG_DIR="$DATA_DIR/logs_dannC_frac${FRAC_TAG}_lam${LAM_TAG}"
export FAILED_LIST="$LOG_DIR/failed_runs.txt"
mkdir -p "$MODEL_DIR" "$LOG_DIR"
rm -f "$FAILED_LIST"

echo "fraction=$FRACTION lambda=$LAMBDA  parallel trainings=$NJOBS x $THREADS threads"

export OMP_NUM_THREADS=$THREADS TF_NUM_INTRAOP_THREADS=$THREADS TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2

run_one() {
    D=$1 S=$2 T=$3
    TAG="trial_${T}_dends_${D}_soma_${S}"
    if [ -f "$MODEL_DIR/results_sigma_0.0_${TAG}.pkl" ]; then
        echo "SKIP:  $TAG"
    else
        echo "START: $TAG"
        if python main.py -1 0 0 "$T" 13 0 fmnist "$D" "$S" 1 16 0 0 0.001 \
            "$DATA_DIR" "$FRACTION" "$LAMBDA" > "$LOG_DIR/$TAG.log" 2>&1
        then rm -f "$LOG_DIR/$TAG.log"; echo "DONE:  $TAG"
        else echo "FAIL:  $TAG (see $LOG_DIR/$TAG.log)"; echo "$TAG" >> "$FAILED_LIST"
        fi
    fi
}
export -f run_one

# largest networks first
for D in 2 4 8 16 32 64; do
    for S in 32 64 128 256 512; do
        for T in 1 2 3 4 5; do
            echo "$((D * S)) $D $S $T"
        done
    done
done | sort -k1,1nr | cut -d' ' -f2- | xargs -P "$NJOBS" -n 3 bash -c 'run_one "$@"' _

N_FAILED=0
[ -f "$FAILED_LIST" ] && N_FAILED=$(wc -l < "$FAILED_LIST")
echo "CONDITION FINISHED: fraction=$FRACTION lambda=$LAMBDA failed=$N_FAILED"
[ "$N_FAILED" -eq 0 ]
