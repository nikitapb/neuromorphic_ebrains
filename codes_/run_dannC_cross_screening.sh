#!/bin/bash
# bash run_dannC_cross_screening.sh test   -> submit one condition (0.1 0.1)
# bash run_dannC_cross_screening.sh 1      -> submit all 25, one AFTER the other
# Optional: NJOBS=12 bash run_dannC_cross_screening.sh 1   (parallel trainings per condition)

MODE="${1:-}"
export NJOBS=${NJOBS:-24}
FRACTIONS=(0.1 0.2 0.3 0.4 0.5)
LAMBDAS=(0.05 0.1 0.15 0.2 0.25)

if [ "$MODE" = "test" ]; then
    FRACTIONS=(0.1); LAMBDAS=(0.1)
elif [ "$MODE" != "1" ]; then
    echo "Usage: bash run_dannC_cross_screening.sh test|1"; exit 1
fi

PREV=""
for F in "${FRACTIONS[@]}"; do
    for L in "${LAMBDAS[@]}"; do
        DEP=""
        [ -n "$PREV" ] && DEP="--dependency=afterany:$PREV"   # start when previous job has ended
        PREV=$(sbatch --parsable $DEP --export=ALL,NJOBS=$NJOBS \
            --account=ebrains-0000018 --partition=gpus --gres=gpu:1 --nodes=1 \
            --time=24:00:00 --job-name=dannC_f${F}_l${L} \
            --output=slurm_dannC_f${F}_l${L}_%j.out \
            run_dannC_slurm.sh "$F" "$L") || { echo "submit failed"; exit 1; }
        echo "submitted f=$F l=$L as job $PREV"
    done
done
