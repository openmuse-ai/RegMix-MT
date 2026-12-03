import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from gpu_batch_runner import prepare_gpu_pool, run_jobs


def compute_nll(model, tokenizer, text, max_length=2048):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    return outputs.loss.item()


def compute_model_reasoning_nll(model_path, reasoning_traces):
    model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()

    nlls = []
    for trace in tqdm(reasoning_traces, desc=os.path.basename(model_path)):
        text = f"Problem: {trace['problem']}\nSolution: {trace['generated_solution']}"
        nll = compute_nll(model, tokenizer, text)
        nlls.append(nll)
    return sum(nlls) / len(nlls)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-paths", nargs="+", help="Model paths")
    parser.add_argument("--model-dir", help="Directory containing models")
    parser.add_argument("--data-path", default="local/OpenMathInstruct-2-sampled")
    parser.add_argument("--output", default="output/reasoning_nll_results.csv")
    parser.add_argument("--log-dir", default="logs/reasoning_nll")
    parser.add_argument("--gpu", default=None, help="Comma separated GPU ids")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.model_dir:
        model_dir = Path(args.model_dir)
        model_paths = [str(p) for p in model_dir.iterdir() if p.is_dir()]
    elif args.model_paths:
        model_paths = args.model_paths
    else:
        sys.exit("Must specify --model-paths or --model-dir")

    if not model_paths:
        sys.exit("No models found")

    active_gpu_ids, max_workers = prepare_gpu_pool(args.gpu, args.max_workers)
    print(f"Using {len(active_gpu_ids)} GPUs: {', '.join(active_gpu_ids)}", flush=True)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    script_path = Path(__file__).resolve()
    failures = run_jobs(
        model_paths,
        build_command=lambda p: [
            sys.executable, str(script_path), "--worker",
            "--model-path", p,
            "--data-path", args.data_path,
            "--output", str(log_dir / f"{Path(p).name}.csv"),
        ],
        log_path=lambda p: log_dir / f"{Path(p).name}.log",
        label=lambda p: Path(p).name,
        active_gpu_ids=active_gpu_ids,
        max_workers=max_workers,
        dry_run=args.dry_run,
    )
    if failures:
        print(f"Failed: {', '.join(Path(p).name for p in failures)}", flush=True)
        sys.exit(1)
    if args.dry_run:
        return

    # Workers write one result each. Assemble the regression CSV after they finish.
    scores = pd.concat(
        [pd.read_csv(log_dir / f"{Path(p).name}.csv") for p in model_paths],
        ignore_index=True,
    )
    scores.insert(1, "checkpoint", scores["model"])
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_path, index=False, header=False)


def worker_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    ds = load_from_disk(args.data_path)
    avg_nll = compute_model_reasoning_nll(args.model_path, ds)
    model_name = os.path.basename(args.model_path)
    print(f"{model_name}: NLL = {avg_nll:.4f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{"model": model_name, "reasoning_nll": avg_nll}]).to_csv(
        output_path, index=False
    )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_main()
    else:
        main()
