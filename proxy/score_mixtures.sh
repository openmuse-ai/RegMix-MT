#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf 'Usage: bash %s REASONING_DATASET_DIR DOMAIN_VALIDATION_DIR\n' "$0" >&2
  exit 2
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
scripts="$repo_root/proxy/cpt4math"
reasoning_dir="$1"
validation_dir="$2"
model_root="${PROXY_MODEL_DIR:-$repo_root/proxy/saves}"
output_dir="$repo_root/output/proxy-scores"

if [[ ! -d "$reasoning_dir" || ! -s "$validation_dir/dataset_info.json" ]]; then
  printf 'Provide the saved reasoning dataset and the validation dataset directory with dataset_info.json.\n' >&2
  exit 1
fi

model_root="$(cd "$model_root" && pwd)"
models=()
for sample in {1..512}; do
  model="$model_root/sample${sample}_lr2e-5"
  if [[ ! -s "$model/config.json" ]]; then
    printf 'Missing proxy checkpoint: %s\n' "$model" >&2
    exit 1
  fi
  models+=("$model")
done

mkdir -p "$output_dir"
run_dir="$(mktemp -d "$output_dir/eval.XXXXXX")"
printf 'Evaluation logs: %s\n' "$run_dir"

python "$scripts/compute_reasoning_nll.py" \
  --model-paths "${models[@]}" --data-path "$reasoning_dir" \
  --log-dir "$run_dir/math-nll" --output "$run_dir/nll.csv"

log_dirs=()
for domain in dclm flan stackexchange pes2o wiki; do
  log_dir="$run_dir/$domain-val-log"
  python "$scripts/run_batch_eval.py" \
    --root "$model_root" --dataset-dir "$validation_dir" \
    --eval-dataset "$domain-val" --log-dir "$log_dir" "${models[@]}"
  log_dirs+=("$log_dir")
done

python "$scripts/summarize_eval_losses.py" "${log_dirs[@]}" --csv "$run_dir/loss.csv"
awk -F, -v expected_rows="${#models[@]}" '
  NR > 1 {
    for (column = 2; column <= 10; column += 2)
      if ($column == "") missing = 1
  }
  END { exit (NR != expected_rows + 1 || missing) }
' "$run_dir/loss.csv" || {
  printf 'Expected a loss for each of the five domains on every proxy checkpoint. See %s.\n' "$run_dir" >&2
  exit 1
}

cp "$run_dir/nll.csv" "$run_dir/loss.csv" "$output_dir/"
