#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "Usage: bash reproduce.sh RERANK_WORKSPACE NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
export RERANK_ROOT="$(cd "$1" && pwd)"
code="$(cd "$(dirname "$0")" && pwd)"
lr_code="$code/../../../2026-12-02/coarse-lr/code"
archive="$RERANK_ROOT/experiments/lr-gbdt-oof-diagnosis-20261203"
python="$RERANK_ROOT/ranking-model/.venv/bin/python"
out="$("$python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$2")"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export DYLD_LIBRARY_PATH="$RERANK_ROOT/experiments/feature-exploration-extension-20261105/runtime/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
run() {
    "$python" -B "$@"
}
run "$lr_code/training_experiments.py" --output "$out/lr/results"
run "$archive/gbdt/run.py" --output "$out/gbdt/results"
scores=(--lr "$out/lr/results/scores.npz" --gbdt "$out/gbdt/results/scores.npz")
run "$code/evaluate.py" "${scores[@]}" --split dev --output "$out/development"
run "$code/diagnose.py" "${scores[@]}" --split dev --output "$out/errors/dev-results"
lock="$out/development/development-lock.json"
run "$code/evaluate.py" "${scores[@]}" --split historical --lock "$lock" --output "$out/historical"
run "$code/diagnose.py" "${scores[@]}" --split historical --development-audit "$out/errors/dev-results/audit.json" --output "$out/errors/historical-results"
run "$archive/summarize.py" --dev "$out/development" --historical "$out/historical" --dev-errors "$out/errors/dev-results" --hist-errors "$out/errors/historical-results" --out "$out/comparison"
run "$archive/errors/capacity.py" --dev "$out/errors/dev-results/per-query.csv" --historical "$out/errors/historical-results/per-query.csv" --output "$out/errors/capacity-counts.csv"
run "$archive/pool-check/run.py" --artifacts "$out" --split dev --output "$out/pool-check/development"
run "$archive/pool-check/run.py" --artifacts "$out" --split historical --lock "$lock" --output "$out/pool-check/historical"
run "$code/publish_tables.py" "$out" "$out/public-results"
for name in cascade-by-model controls loss-breakdown high-grade-errors case-examples pool-sensitivity; do
    cmp "$out/public-results/$name.csv" "$code/../results/$name.csv"
done
echo "Verified six published cascade tables."
