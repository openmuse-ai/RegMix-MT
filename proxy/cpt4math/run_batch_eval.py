#!/usr/bin/env python3
"""Batch evaluation helper that invokes model_eval.sh per model directory."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional

from gpu_batch_runner import prepare_gpu_pool, run_jobs


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SAVES_DIR = PROJECT_ROOT / "saves"
SHELL_SCRIPT = PROJECT_ROOT / "model_eval.sh"


def _ensure_shell_script() -> None:
    if not SHELL_SCRIPT.exists():
        raise SystemExit(f"未找到 shell 脚本: {SHELL_SCRIPT}")
    if not SHELL_SCRIPT.is_file():
        raise SystemExit(f"shell 脚本不是文件: {SHELL_SCRIPT}")


def _resolve_dataset_dir(arg: Optional[str]) -> Path:
    candidate = arg or os.environ.get("DATASET_DIR")
    if not candidate:
        raise SystemExit("需要通过 --dataset-dir 或环境变量 DATASET_DIR 指定数据集目录")
    path = Path(candidate).expanduser().resolve()
    if not path.is_dir():
        raise SystemExit(f"数据集目录不存在: {path}")
    return path


def _resolve_eval_dataset(arg: Optional[str]) -> str:
    candidate = arg or os.environ.get("eval_dataset")
    if not candidate:
        raise SystemExit("需要通过 --eval-dataset 或环境变量 eval_dataset 指定评估数据集名称")
    return candidate


def _resolve_model_paths(cli_args: Iterable[str], root: Path) -> List[Path]:
    dirs: List[Path] = []
    for arg in cli_args or []:
        path = Path(arg).expanduser()
        if not path.is_absolute():
            candidates = [root / path, PROJECT_ROOT / path, DEFAULT_SAVES_DIR / path]
        else:
            candidates = [path]
        resolved = next((c.resolve() for c in candidates if c.is_dir()), None)
        if resolved:
            dirs.append(resolved)
        else:
            print(f"[WARN] 跳过不存在的目录: {arg}", file=sys.stderr)
    if not dirs:
        if not root.is_dir():
            raise SystemExit(f"未找到模型目录: {root}")
        dirs = sorted(path.resolve() for path in root.iterdir() if path.is_dir())
    return list(dict.fromkeys(dirs))


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """CLI argument parser wrapper for easier testing."""

    parser = argparse.ArgumentParser(
        description="批量执行模型评估，默认遍历指定根目录 (默认 saves/) 下所有模型目录"
    )
    parser.add_argument(
        "--root",
        default=None,
        help="模型根目录，默认使用项目下的 saves/",
    )
    parser.add_argument(
        "--dataset-dir",
        dest="dataset_dir",
        default=None,
        help="评估所用数据集目录 (默认读取环境变量 DATASET_DIR)",
    )
    parser.add_argument(
        "--eval-dataset",
        dest="eval_dataset",
        default=None,
        help="评估数据集名称 (默认读取环境变量 eval_dataset)",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="指定 GPU ID 列表（逗号分隔），默认使用 CUDA_VISIBLE_DEVICES 或系统检测",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="并发执行的最大任务数 (默认与 GPU 数相同)",
    )
    parser.add_argument(
        "--log-dir",
        default="logs/model_eval",
        help="保存每个模型日志的目录 (默认 logs/model_eval)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印命令不执行",
    )
    parser.add_argument(
        "models",
        nargs="*",
        help="可选：指定模型目录或名称 (支持绝对路径 / 相对于项目根目录或 saves/ 的路径)",
    )
    if argv is None:
        return parser.parse_args()
    return parser.parse_args(list(argv))


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    _ensure_shell_script()

    dataset_dir = _resolve_dataset_dir(args.dataset_dir)
    eval_dataset = _resolve_eval_dataset(args.eval_dataset)

    root_dir = Path(args.root).expanduser().resolve() if args.root else DEFAULT_SAVES_DIR
    model_dirs = _resolve_model_paths(args.models, root_dir)

    active_gpu_ids, max_workers = prepare_gpu_pool(args.gpu, args.max_workers)
    print(
        f"[INFO] 将使用 {max_workers} 个并发任务，GPU: {', '.join(active_gpu_ids)}",
        file=sys.stderr,
    )

    log_dir_path = Path(args.log_dir).expanduser().resolve()
    log_dir_path.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] 日志目录: {log_dir_path}", file=sys.stderr)

    def build_command(model_path: Path) -> List[str]:
        return [
            "bash",
            str(SHELL_SCRIPT),
            str(model_path),
            str(dataset_dir),
            eval_dataset,
        ]

    def label(model_path: Path) -> str:
        return str(model_path)

    def log_path(model_path: Path) -> Path:
        try:
            rel = model_path.relative_to(root_dir)
            safe_name = "__".join(rel.parts)
        except ValueError:
            safe_name = "__".join(model_path.parts)
        if not safe_name:
            safe_name = model_path.name or "model"
        return log_dir_path / f"{safe_name}.log"

    failures = run_jobs(
        model_dirs,
        build_command=build_command,
        log_path=log_path,
        label=label,
        active_gpu_ids=active_gpu_ids,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        return

    if failures:
        print(f"[WARN] 以下模型评估失败: {', '.join(str(f) for f in failures)}", file=sys.stderr)
        sys.exit(1)

    print("\n[INFO] 所有模型评估任务已完成.", file=sys.stderr)


if __name__ == "__main__":
    main()
