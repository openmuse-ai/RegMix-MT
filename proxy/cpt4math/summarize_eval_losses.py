#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scan evaluation logs and summarize the recorded eval_loss and perplexity values."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict

LOSS_PATTERN = re.compile(r"eval_loss\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
PERPLEXITY_PATTERN = re.compile(r"perplexity\s*[:=]\s*([-+]?\d*\.?\d+)" )

@dataclass
class EvalResult:
    loss: Optional[float]
    perplexity: Optional[float]

def extract_last_eval(log_path: Path) -> EvalResult:
    last_loss = None
    last_ppl = None
    try:
        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                loss_match = LOSS_PATTERN.search(line)
                if loss_match:
                    try:
                        last_loss = float(loss_match.group(1))
                    except ValueError:
                        continue
                ppl_match = PERPLEXITY_PATTERN.search(line)
                if ppl_match:
                    try:
                        last_ppl = float(ppl_match.group(1))
                    except ValueError:
                        continue
    except Exception as e:
        pass
    return EvalResult(loss=last_loss, perplexity=last_ppl)

def parse_args():
    parser = argparse.ArgumentParser(description="Summarize last eval_loss/perplexity for all logs, multi-dir, output as CSV.")
    parser.add_argument("log_dirs", nargs='+', help="Log directories or .log files")
    parser.add_argument("--csv", default="output.csv", help="CSV file path")
    return parser.parse_args()

def main():
    args = parse_args()
    # structure: {logname: {dirname: EvalResult}}
    agg: Dict[str, Dict[str, EvalResult]] = {}
    dirnames = []
    for d in args.log_dirs:
        d_path = Path(d).expanduser().resolve()
        if d_path.is_dir():
            logs = sorted(d_path.glob("*.log"))
            dirname = d_path.name
        elif d_path.is_file() and d_path.suffix == ".log":
            logs = [d_path]
            dirname = d_path.parent.name
        else:
            continue
        dirnames.append(dirname)
        for logf in logs:
            logbase = logf.stem
            res = extract_last_eval(logf)
            if logbase not in agg:
                agg[logbase] = {}
            agg[logbase][dirname] = res
    # 合成csv
    fieldnames = ["log"]
    for dn in dirnames:
        fieldnames += [f"{dn}.eval_loss", f"{dn}.perplexity"]
    rows = []
    for logbase, bydir in agg.items():
        row = {"log": logbase}
        for dn in dirnames:
            res = bydir.get(dn)
            row[f"{dn}.eval_loss"] = res.loss if res and res.loss is not None else ""
            row[f"{dn}.perplexity"] = res.perplexity if res and res.perplexity is not None else ""
        rows.append(row)
    with open(args.csv, "w", newline='', encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"[DONE] Exported to {args.csv}")

if __name__ == "__main__":
    main()
