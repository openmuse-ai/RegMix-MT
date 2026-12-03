#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dataset_dir="${DATASET_DIR:-$repo_root/output/target-data}"
dataset_key="sample_r2006"
mixture="dataset_bin/$dataset_key/optimal.jsonl"
: "${EVAL_FILE:?Set EVAL_FILE to the absolute path of mathinstruct-sample.jsonl.}"

train_file="$dataset_dir/$mixture"
if [[ "${1:-}" == "--data" ]]; then
  if [[ $# -lt 2 ]]; then
    printf 'Usage: bash targets/train.sh [--data TRAIN_JSONL] [SEED ...]\n' >&2
    exit 1
  fi
  train_file="$2"
  shift 2
fi
if [[ ! -f "$train_file" || ! -s "$train_file" ]]; then
  printf 'Missing training data: %s. Use --data TRAIN_JSONL to select a file.\n' "$train_file" >&2
  exit 1
fi

if [[ ! "$train_file" -ef "$dataset_dir/$mixture" ]]; then
  mixture="$(cd "$(dirname "$train_file")" && pwd -P)/$(basename "$train_file")"
  dataset_key="$(python - "$mixture" <<'PY'
import hashlib
import re
import sys
from pathlib import Path

path = Path(sys.argv[1]).resolve()
name = path.parent.name if path.name == "optimal.jsonl" else path.stem
label = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-_") or "mixture"
file_id = hashlib.sha256(str(path).encode()).hexdigest()[:10]
print(f"{label}-{file_id}")
PY
  )"
  dataset_dir="$dataset_dir/custom/$dataset_key"
fi
if [[ ! -s "$EVAL_FILE" ]]; then
  printf 'Missing evaluation data: %s\n' "$EVAL_FILE" >&2
  exit 1
fi
if [[ $# -eq 0 ]]; then
  set -- 42
fi
for seed in "$@"; do
  if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    printf 'Invalid seed: %s\n' "$seed" >&2
    exit 1
  fi
done

mkdir -p "$dataset_dir"
DATASET_DIR="$(cd "$dataset_dir" && pwd)"
export DATASET_DIR
export EVAL_DATASET="mathinstruct-sample"

eval_copy="$DATASET_DIR/$EVAL_DATASET.jsonl"
if [[ ! "$EVAL_FILE" -ef "$eval_copy" ]]; then
  cp "$EVAL_FILE" "$eval_copy"
fi

python - "$DATASET_DIR" "$dataset_key" "$mixture" "$EVAL_DATASET" <<'PY'
import json
import sys
import tempfile
from pathlib import Path

data_dir, key, mixture, eval_key = sys.argv[1:]
data_dir = Path(data_dir)
manifest = {
    key: {"file_name": mixture, "columns": {"prompt": "text"}},
    eval_key: {"file_name": f"{eval_key}.jsonl", "columns": {"prompt": "text"}},
}
with tempfile.NamedTemporaryFile(dir=data_dir, mode="w", encoding="utf-8", delete=False) as temp:
    json.dump(manifest, temp, indent=2)
    temp.write("\n")
Path(temp.name).replace(data_dir / "dataset_info.json")
PY

train() {
  local model="$1" launcher="$2" seed="$3"
  MODEL_NAME_OR_PATH="$model" bash "$launcher" "$dataset_key" \
    --seed "$seed" --output_dir "../runs/${model##*/}/${dataset_key}_seed$seed"
}

cd "$repo_root/targets"
for seed in "$@"; do
  train HuggingFaceTB/SmolLM2-360M baseline_8gpu_smolLM2_360M.sh "$seed"
  train meta-llama/Llama-3.2-1B baseline_8gpu_llama.sh "$seed"
  train HuggingFaceTB/SmolLM2-1.7B baseline_8gpu_smolLM2.sh "$seed"
  train meta-llama/Llama-3.1-8B baseline_8gpu_llama_8B.sh "$seed"
done
