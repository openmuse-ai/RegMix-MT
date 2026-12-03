#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dataset_dir="${DATASET_DIR:-$repo_root/output/proxy-data}"
recipe="$repo_root/output/proxy_dataset_info.json"
: "${EVAL_FILE:?Set EVAL_FILE to the absolute path of mathinstruct-sample.jsonl.}"

if [[ ! -s "$recipe" ]]; then
  printf 'Generate the mixture manifest in README Step 1. Missing: %s\n' "$recipe" >&2
  exit 1
fi
if [[ ! -s "$EVAL_FILE" ]]; then
  printf 'Missing evaluation data: %s\n' "$EVAL_FILE" >&2
  exit 1
fi
if [[ ! -d "$dataset_dir/sources" ]]; then
  printf 'Download the source data into %s/sources/.\n' "$dataset_dir" >&2
  exit 1
fi

DATASET_DIR="$(cd "$dataset_dir" && pwd)"
export DATASET_DIR
export EVAL_DATASET="mathinstruct-sample"
source_dir="$DATASET_DIR/sources"

unpack() {
  local output="$1"
  shift
  [[ -s "$output" ]] && return 0

  local archive temp_file
  for archive in "$@"; do
    if [[ ! -s "$archive" ]]; then
      printf 'Missing source archive: %s\n' "$archive" >&2
      return 1
    fi
  done

  temp_file="$(mktemp "$output.XXXXXX")"
  if gzip -dc "$@" > "$temp_file"; then
    mv "$temp_file" "$output"
  else
    rm -f "$temp_file"
    return 1
  fi
}

dclm_shards=()
for shard in {1..18}; do
  dclm_shards+=("$source_dir/dclm-all-$(printf '%03d' "$shard").jsonl.gz")
done
unpack "$source_dir/dclm.jsonl" "${dclm_shards[@]}"
for domain in flan math pes2o stackexchange wiki; do
  unpack "$source_dir/$domain.jsonl" "$source_dir/$domain.jsonl.gz"
done

eval_copy="$DATASET_DIR/$EVAL_DATASET.jsonl"
if [[ ! "$EVAL_FILE" -ef "$eval_copy" ]]; then
  cp "$EVAL_FILE" "$eval_copy"
fi

python "$repo_root/proxy/cpt4math/generate_data_by_dataset_info.py" \
  "$source_dir" "$DATASET_DIR" "$recipe" --total_count 50000 --seed 41

python - "$recipe" "$DATASET_DIR/dataset_info.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
manifest["mathinstruct-sample"] = {
    "file_name": "mathinstruct-sample.jsonl",
    "columns": {"prompt": "text"},
}
Path(sys.argv[2]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

cd "$repo_root/proxy"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-HuggingFaceTB/SmolLM2-135M}" \
  bash train_batch.sh --keys sample{1..512} --learning-rates 2e-5 "$@"
