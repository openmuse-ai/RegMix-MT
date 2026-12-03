# Training and evaluation

Run the commands from the repository root.

## Setup

Use Python 3.10 or later. Install the Python dependencies.

```bash
python -m pip install -r requirements-training.txt
```

For GPU training, set up LLaMA-Factory, PyTorch, CUDA, DeepSpeed, and FlashAttention 2. Set `EVAL_FILE` to the absolute path of `mathinstruct-sample.jsonl`.

## Train the proxy models

Follow [README Steps 1 and 2](README.md#1-generate-512-data-mixtures). Step 1 writes the 512 mixture recipes to `output/proxy_dataset_info.json`. Step 2 builds the datasets and starts the training jobs.

Add `--dry-run` to `bash proxy/train_512.sh` to check the launch commands. The released proxy script uses one GPU and 125 steps. This gives about 524M nominal token slots per run. The paper reports a 1B-token budget.

## Fit the regressors and select a mixture

Collect Math NLL and domain losses from the 512 proxy runs. Use the CSV formats in [data/demo](data/demo/).

```bash
python proxy/train/regmix_train.py \
  --nll_path /path/to/proxy-math-nll.csv \
  --loss_path /path/to/proxy-domain-loss.csv \
  --dataset_info output/proxy_dataset_info.json \
  --output_dir output/regmix \
  --single_pool
```

The script fits two LightGBM models. The models score one pool of 100,000 mixtures. Stage 1 filters for at least 30% DCLM and keeps the top 10% by predicted Math NLL. Stage 2 selects the candidate with the lowest predicted General Loss. The script saves the mixture to `output/regmix/single_pool_mixture.json`.

## Train the target models

Follow [README Step 4](README.md#4-train-the-360m-1b-17b-and-8b-models). Use `--data` to select a local JSONL file. List the seeds after the file path. Set `CUDA_DEVICES` to choose the GPUs.

## Lighteval evaluation

Use a separate Python and CUDA environment. Install the pinned Lighteval version.

```bash
python -m pip install \
  'lighteval[accelerate,extended_tasks,vllm] @ git+https://github.com/huggingface/lighteval.git@ea46419a93fb390e8f694f7c6c64c1e684487c9d' \
  word2number 'datasets<4'
```

Set `REGMIX_EVAL_DATA_DIR` to a folder containing `math_tasks_fixed`, `piqa_parquet`, and `gpqa_diamond`. Then run the [README evaluation command](README.md#evaluation).

The released presets use 0-shot MMLU-STEM and HellaSwag. The paper reports 5-shot MMLU-STEM and 10-shot HellaSwag. HumanEval and MBPP use a separate BigCode evaluation pipeline.
