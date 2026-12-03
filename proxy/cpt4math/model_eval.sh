#!/bin/bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "用法: $0 <OUTPUT_DIR> <DATASET_DIR> <eval_dataset>" >&2
  exit 1
fi

OUTPUT_DIR="$1"
DATASET_DIR="$2"
eval_dataset="$3"

llamafactory-cli train \
  --model_name_or_path "$OUTPUT_DIR" \
  --trust_remote_code true \
  --finetuning_type full \
  --stage pt \
  --dataset_dir "$DATASET_DIR" \
  --eval_dataset "$eval_dataset" \
  --seed 42 \
  --data_seed 42 \
  --do_train false \
  --do_eval true \
  --cutoff_len 4096 \
  --packing true \
  --overwrite_cache true \
  --report_to none \
  --per_device_eval_batch_size 1 \
  --eval_strategy no \
  --ddp_timeout 180000000
