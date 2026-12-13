#!/usr/bin/env python3
"""Summarize graph perturbation variants for their recorded model seed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SCALAR_METRICS = [
    "graph_edges", "graph_density", "joint_accuracy", "concept_accuracy",
    "task_accuracy", "task_accuracy_perturb", "task_accuracy_perturb_block",
    "cace", "cace_block", "pns_mean",
]
VECTOR_METRICS = ["acc_int", "acc_int_only_concept", "acc_int_only_label", "acc_int_abs"]


def summarize(input_dir: Path, output_file: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(input_dir.glob("*.csv")):
        frame = pd.read_csv(path)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No graph result CSVs found in {input_dir}")
    data = pd.concat(frames, ignore_index=True)
    rows = []
    for variant, group in data.groupby("variant", sort=False):
        for metric in SCALAR_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            rows.append({
                "variant": variant,
                "metric": metric,
                "mean": float(values.mean()) if len(values) else np.nan,
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            })
        for metric in VECTOR_METRICS:
            parsed = [json.loads(value) for value in group[metric].dropna()]
            if not parsed:
                continue
            # intervention_from_root returns (per-step change, absolute accuracy curve).
            for curve_part, part_name in enumerate(["delta", "absolute"]):
                series = [item[curve_part] for item in parsed]
                width = min(map(len, series))
                for index in range(width):
                    values = np.asarray([item[index] for item in series], dtype=float)
                    rows.append({
                        "variant": variant,
                        "metric": f"{metric}_{part_name}[{index}]",
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    })
    summary = pd.DataFrame(rows)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_file, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("results/celeba_graph_sensitivity/supplied/metrics"))
    parser.add_argument("--output", type=Path, default=Path("results/celeba_graph_sensitivity/supplied/summary.csv"))
    args = parser.parse_args()
    result = summarize(args.input_dir, args.output)
    print(result.to_string(index=False))
    print(f"\nSaved summary to {args.output}")


if __name__ == "__main__":
    main()
