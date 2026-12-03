# Beyond Manual Tuning: Proxy-Based Data Mixture Optimization for Mid-Training

## Abstract

Mid-training has become the standard approach for injecting domain expertise into foundation models; however, determining optimal data mixtures remains an open problem.

Mixture selection is difficult, as mathematical reasoning and general language modeling are anti-correlated across 512 controlled experiments, exhibiting a multi-objective conflict ($\rho = -0.594$, $p < 0.0001$ via permutation test), so no single mixture simultaneously minimizes both.

We present RegMix-MT (RegMix for Mid-Training), a two-stage framework for mid-training mixture selection. It adopts negative log-likelihood (NLL) on expert step-by-step solution traces—rather than accuracy metrics—as a continuous proxy that ranks mixtures at 135M scale, then navigates the conflict via priority-based selection—selecting a high-reasoning mixture that best preserves general capabilities under a minimum general-data constraint.

Across five models (360M–8B) spanning two architecture families, a single ratio discovered by a 135M proxy consistently improves math reasoning (GSM8K: +6pp on SmolLM2-1.7B, +14.5pp on Llama-3.1-8B) while maintaining general and code ability—at 8.1% of the FLOPs of a target-scale search.

## Datasets

The source data comes from the OLMo 2 DOLMino mix released by the Allen Institute for AI (Ai2). [Ai2 DOLMino Mix](https://huggingface.co/datasets/allenai/dolmino-mix-1124)

- **Source data (`sources/`).** The source data covers six domains. DCLM is split into 18 gzip shards. [Source files](https://huggingface.co/datasets/openmuse/RegMix-MT-Datasets/tree/main/sources)
- **Prepared mixtures (`dataset_bin/`).** This directory contains training data for selected mixture configurations. Each dataset follows the domain proportions of its configuration. [Prepared files](https://huggingface.co/datasets/openmuse/RegMix-MT-Datasets/tree/main/dataset_bin)
- **Dataset manifest (`dataset_info.json`).** Steps 2 and 5 generate a manifest that maps dataset names to their training and evaluation files.

To train on the prepared `r2006` mixture, go directly to [Step 5](#5-train-the-360m-1b-17b-and-8b-models).

## How to run

Run the commands from the repository root. For training, set `EVAL_FILE` to the absolute path of your local `mathinstruct-sample.jsonl`. [Training setup](TRAINING.md)

### 1. Generate 512 data mixtures

```bash
python -m pip install -r requirements-training.txt
python proxy/cpt4math/synthesize_mixture.py \
  --output-manifest output/proxy_dataset_info.json
```

### 2. Train 512 SmolLM2-135M models

Download the [source data from Hugging Face](https://huggingface.co/datasets/openmuse/RegMix-MT-Datasets/tree/main/sources) into `output/proxy-data/sources/`.

```bash
bash proxy/train_512.sh
```

### 3. Score the 512 mixtures with the trained 135M models

Use the checkpoints from Step 2 to measure Math NLL and the five general-domain validation losses. [Evaluation data setup](TRAINING.md#score-the-proxy-mixtures)

```bash
bash proxy/score_mixtures.sh /path/to/OpenMathInstruct-2-sample /path/to/domain-validation
```

### 4. Fit the regressors and select a mixture

Fit the regressors on the scores from Step 3. The regressors score 100,000 candidate mixtures. Stages 1 and 2 select the final mixture.

```bash
python proxy/train/regmix_train.py \
  --nll_path output/proxy-scores/nll.csv \
  --loss_path output/proxy-scores/loss.csv \
  --dataset_info output/proxy_dataset_info.json \
  --output_dir output/regmix \
  --single_pool
```

### 5. Train the 360M, 1B, 1.7B, and 8B models

Download [the prepared r2006 mixture](https://huggingface.co/datasets/openmuse/RegMix-MT-Datasets/tree/main/dataset_bin/sample_r2006) to `output/target-data/dataset_bin/sample_r2006/optimal.jsonl`. Train each model with seeds 42, 123, and 456.

```bash
bash targets/train.sh --data output/target-data/dataset_bin/sample_r2006/optimal.jsonl 42 123 456
```

To train on another mixture, pass its local JSONL file with `--data`.

```bash
bash targets/train.sh --data /path/to/sample_r2001/optimal.jsonl 42 123 456
```

## Evaluation

Run from the repository root with the local benchmark snapshots described in [TRAINING.md](TRAINING.md).

```bash
export REGMIX_EVAL_DATA_DIR=/path/to/evaluation-data
PYTHONPATH="$PWD" python proxy/cpt4math/run_lighteval.py \
  --models runs/SmolLM2-1.7B/sample_r2006_seed42 \
  --tasks math general --tp 1 \
  --custom-tasks proxy.cpt4math.tasks
```

Results are saved under the model's `evaluation_results/lighteval` directory. The wrapper skips completed tasks; the archived `arc` alias may rerun because Lighteval records `arc:challenge`.

## Checkpoints

Download the released `r2006` checkpoints from [Hugging Face](https://huggingface.co/models?author=openmuse&search=r2006).
