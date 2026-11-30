#!/usr/bin/env bash
# Run serial one-GPU TGN comparisons from the PipeTGL repository root.
set -euo pipefail

epochs=${1:?usage: run_matrix.sh EPOCHS OUTPUT_DIRECTORY [DATASET ...]}
output=${2:?provide a new output directory}
shift 2
if (( $# == 0 )); then
    set -- WIKI REDDIT WIKI_TALK
fi

gpu=${BENCHMARK_GPU:-4}
references=${BENCHMARK_REFERENCE_ROOT:-$PWD/artifacts/reference_baselines}
pres_env=${BENCHMARK_PRES_ENV:-/staff/zhaoyang/anaconda3/envs/disttgl}
prism_env=${BENCHMARK_PRISM_ENV:-/staff/zhaoyang/anaconda3/envs/py313_torch210_cu128}
prism_deps=${BENCHMARK_PRISM_DEPS:-$references/prism-deps}
pipe_extension=${BENCHMARK_PIPETGL_EXTENSION:-}
job_timeout=${BENCHMARK_TIMEOUT:-6h}
batch_size=${BENCHMARK_BATCH_SIZE:-600}

mkdir -- "$output"
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHON_GIL=1

idle() {
    local jobs
    jobs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ -z "$jobs" ]] &&
        ! pgrep -f '[p]ython[^ ]* (.* )?(.*pipeTrain3\.py|.*run_reference_baseline\.py)' >/dev/null
}

failed=0
for data in "$@"; do
    for method in PipeTGL PRES PRISM; do
        if ! idle; then
            printf 'GPU %s or the PipeTGL shared-memory runtime is in use\n' "$gpu" >&2
            exit 75
        fi
        stem="$output/$data-$method"
        status=0
        case "$method" in
            PipeTGL)
                PIPETGL_REFERENCE_METRICS=1 \
                    PYTHONPATH="${pipe_extension:+$pipe_extension:}${PYTHONPATH:-}" \
                    timeout -k 20s "$job_timeout" \
                    "$pres_env/bin/torchrun" --standalone --nproc-per-node=1 \
                    scripts/pipeTrain3.py --epoch "$epochs" --data "$data" \
                    --gnn-type TGN --sub-chain-num 1 --batch-size "$batch_size" \
                    --seed 42 --critical-recv-optim --critical-send-optim \
                    > "$stem.stdout" 2>&1 || status=$?
                ;;
            PRES|PRISM)
                run_env=$pres_env
                run_pythonpath=${PYTHONPATH:-}
                method_args=()
                if [[ "$method" == PRISM ]]; then
                    run_env=$prism_env
                    run_pythonpath=$prism_deps${PYTHONPATH:+:$PYTHONPATH}
                    if [[ "$data" == WIKI_TALK ]]; then
                        method_args+=(--prism-chunk-size "${BENCHMARK_WIKI_TALK_CHUNK_SIZE:-1024}")
                    fi
                fi
                PATH="$run_env/bin:$PATH" PYTHONPATH="$run_pythonpath" \
                    timeout -k 20s "$job_timeout" bash scripts/run_single_mechine.sh \
                    "$epochs" "$data" 1 "--$method" --batch-size "$batch_size" \
                    --seed 42 --reference-root "$references" --run-dir "$stem" "${method_args[@]}" \
                    > "$stem.stdout" 2>&1 || status=$?
                ;;
        esac
        printf '%s,%s,%s\n' "$data" "$method" "$status" >> "$output/exit_status.csv"
        if [[ "$status" != 0 ]] || ! idle; then
            failed=1
            continue
        fi
        if grep -q 'SampleLayerRecentKernel invalid root node' "$stem.stdout"; then
            printf '%s,%s,invalid_sampler_output\n' "$data" "$method" >> "$output/invalid.csv"
            failed=1
            continue
        fi
        if ! grep '^BENCHMARK_EPOCH ' "$stem.stdout" |
            sed 's/^BENCHMARK_EPOCH //' >> "$output/epochs.jsonl"; then
            failed=1
        fi
    done
done
exit "$failed"
