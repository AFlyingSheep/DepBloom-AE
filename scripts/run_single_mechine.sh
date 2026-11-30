#!/bin/bash

EPOCHS=${1}
DATA=${2}
NPROC_PER_NODE=${3:-1}
shift 3
EXTRA_ARGS=("$@")

export OMP_NUM_THREADS=8

for arg in "${EXTRA_ARGS[@]}"; do
    case "$arg" in
        --PRES|--PRISM)
            if [[ "$NPROC_PER_NODE" != 1 ]]; then
                echo "The author reference trainers require NPROC_PER_NODE=1." >&2
                exit 2
            fi
            script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
            exec python "$script_dir/run_reference_baseline.py" \
                --epoch "$EPOCHS" --data "$DATA" "${EXTRA_ARGS[@]}"
            ;;
    esac
done


if [[ $NPROC_PER_NODE -gt 1 ]]; then
    cmd=(torchrun --master_port=29500 --nproc_per_node="$NPROC_PER_NODE" ./scripts/pipeTrain3.py --epoch "$EPOCHS" --data "$DATA" "${EXTRA_ARGS[@]}")
else
    cmd=(python ./scripts/pipeTrain3.py --epoch "$EPOCHS" --data "$DATA" "${EXTRA_ARGS[@]}")
fi

echo "Executing command: ${cmd[*]}"

"${cmd[@]}"