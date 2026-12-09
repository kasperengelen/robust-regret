#!/usr/bin/env bash
set -euo pipefail

WORKERS="${1:-4}"
BENCHMARK="${2:-${BENCHMARK:-data-center-climate}}"
NUM_BINS="${NUM_BINS:-10}"
read -ra SEEDS <<< "${SEEDS:-0 1 2}"
read -ra PORTFOLIO_SIZES <<< "${PORTFOLIO_SIZES:-1 2 3 5 7 10}"
NUM_SAMPLES="${NUM_SAMPLES:-1000}"
SPARSE="${SPARSE:-}"
DO_UCB="${DO_UCB:-1}"
UCB_HORIZON="${UCB_HORIZON:-100}"
UCB_ERROR="${UCB_ERROR:-1e-3}"
UCB_MAX_STEPS="${UCB_MAX_STEPS:-1000000}"
UCB_NUM_SAMPLES="${UCB_NUM_SAMPLES:-30}"
WATCH="${WATCH:-}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BENCHMARK
export SPARSE

run_stage() {
    local stage_name="$1"
    shift
    uv run python -m "robust_regret.experiments.${stage_name//-/_}" "$@"
}
RUN_DIR="working_dir/results/$BENCHMARK"
LOG_DIR="$RUN_DIR/logs"

mkdir -p "$RUN_DIR"
cat > "$RUN_DIR/env_vars.txt" <<EOF
WORKERS=$WORKERS
SPARSE=${SPARSE:-0}
DO_UCB=$DO_UCB
WATCH=${WATCH:-0}
EOF

worker_split_cells() {
    run_stage split-cells --benchmark "$BENCHMARK" ${SPARSE:+--sparse}
}

worker_eval_candidates() {
    seq 0 $((WORKERS - 1)) | xargs -P "$WORKERS" -I{} \
        uv run python -m robust_regret.experiments.eval_candidates --benchmark "$BENCHMARK" --chunk-index {} --total-num-chunks "$WORKERS" ${SPARSE:+--sparse}
}

worker_portfolio_cluster() {
    run_stage list-k-seed-pairs --benchmark "$BENCHMARK" | xargs -P "$WORKERS" -n2 sh -c \
        'uv run python -m robust_regret.experiments.portfolio_cluster \
            --benchmark "$BENCHMARK" --k "$0" --seed "$1" ${SPARSE:+--sparse}'
}

worker_portfolio_eval_regret() {
    run_stage list-k-seed-pairs --benchmark "$BENCHMARK" | xargs -P "$WORKERS" -n2 sh -c \
        'uv run python -m robust_regret.experiments.portfolio_eval_regret \
            --benchmark "$BENCHMARK" --k "$0" --seed "$1" ${SPARSE:+--sparse}'
}

worker_minimax_eval_regret() {
    run_stage list-seeds --benchmark "$BENCHMARK" | xargs -P "$WORKERS" -n1 sh -c \
        'uv run python -m robust_regret.experiments.minimax_eval_regret \
            --benchmark "$BENCHMARK" --seed "$0" ${SPARSE:+--sparse}'
}

worker_ranked_eval_regret() {
    run_stage list-k-seed-pairs --benchmark "$BENCHMARK" | xargs -P "$WORKERS" -n2 sh -c \
        'uv run python -m robust_regret.experiments.ranked_eval_regret \
            --benchmark "$BENCHMARK" --k "$0" --seed "$1" ${SPARSE:+--sparse}'
}

worker_portfolio_eval_ucb() {
    run_stage list-k-seed-pairs --benchmark "$BENCHMARK" --min-k 2 | xargs -P "$WORKERS" -n2 sh -c \
        'uv run python -m robust_regret.experiments.portfolio_eval_ucb \
            --benchmark "$BENCHMARK" --k "$0" --seed "$1" ${SPARSE:+--sparse}'
}

run_watched_stage() {
    local stage_name="$1"
    shift
    local fn="worker_${stage_name//-/_}"
    if [[ -n "$WATCH" && "$WATCH" != "0" ]]; then
        mkdir -p "$LOG_DIR"
        local log_file="$LOG_DIR/${stage_name}.log"
        echo "(watching ${stage_name}; worker output -> $log_file)"
        "$fn" >"$log_file" 2>&1 &
        local worker_pid=$!
        uv run python scripts/watch.py --stage "$stage_name" --benchmark "$BENCHMARK" \
            "$@"
        wait "$worker_pid"
    else
        "$fn"
    fi
}

echo "=== set-configuration ==="
run_stage set-configuration --benchmark "$BENCHMARK" --num-bins "$NUM_BINS" \
    --seeds "${SEEDS[@]}" --portfolio-sizes "${PORTFOLIO_SIZES[@]}" --num-samples "$NUM_SAMPLES" \
    --ucb-horizon "$UCB_HORIZON" --ucb-error "$UCB_ERROR" --ucb-max-steps "$UCB_MAX_STEPS" \
    --ucb-num-samples "$UCB_NUM_SAMPLES"

echo "=== Phase A: split cells ==="
run_watched_stage "split-cells"

echo "=== Phase A: candidate build (${WORKERS} chunks) ==="
run_watched_stage "eval-candidates" --total-num-chunks "$WORKERS"
run_stage merge-candidates --benchmark "$BENCHMARK" --total-num-chunks "$WORKERS" ${SPARSE:+--sparse}
run_stage minimax-single-policy --benchmark "$BENCHMARK" ${SPARSE:+--sparse}
run_stage ranked-portfolio --benchmark "$BENCHMARK"

echo "=== Phase B: portfolio construction (clustering) (${WORKERS} workers) ==="
run_watched_stage "portfolio-cluster"

echo "=== Phase B: portfolio evaluation (sampling) (${WORKERS} workers) ==="
run_watched_stage "portfolio-eval-regret"

echo "=== Phase B: minimax policy evaluation (sampling) (${WORKERS} workers) ==="
run_watched_stage "minimax-eval-regret"

echo "=== Phase B: ranked portfolio evaluation (sampling) (${WORKERS} workers) ==="
run_watched_stage "ranked-eval-regret"

if [[ -n "$DO_UCB" && "$DO_UCB" != "0" ]]; then
    echo "=== Phase B: UCB evaluation (online) (${WORKERS} workers) ==="
    run_watched_stage "portfolio-eval-ucb"
else
    echo "=== Phase B: UCB evaluation skipped (DO_UCB=${DO_UCB:-<unset>}) ==="
fi

echo "=== aggregate ==="
run_stage aggregate-results --benchmark "$BENCHMARK" ${SPARSE:+--sparse}

if [[ -n "$DO_UCB" && "$DO_UCB" != "0" ]]; then
    echo "=== UCB pick-up curve ==="
    run_stage ucb-plot --benchmark "$BENCHMARK"
fi

echo "=== timings ==="
run_stage timings --benchmark "$BENCHMARK"
