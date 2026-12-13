#!/usr/bin/env python3
"""Summarize graph variants and changes from the selected source-graph baseline."""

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
    if "baseline" not in set(data["variant"]):
        raise ValueError("The baseline is missing; wait for its job to finish")

    baseline = data[data["variant"] == "baseline"]
    rows = []
    for variant, group in data.groupby("variant", sort=False):
        for metric in SCALAR_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            base_values = pd.to_numeric(baseline[metric], errors="coerce").dropna()
            rows.append({
                "variant": variant,
                "metric": metric,
                "mean": float(values.mean()) if len(values) else np.nan,
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "delta_vs_baseline": float(values.mean() - base_values.mean()) if len(values) and len(base_values) else np.nan,
            })
        for metric in VECTOR_METRICS:
            parsed = [json.loads(value) for value in group[metric].dropna()]
            parsed_base = [json.loads(value) for value in baseline[metric].dropna()]
            if not parsed:
                continue
            # intervention_from_root returns (per-step change, absolute accuracy curve).
            for curve_part, part_name in enumerate(["delta", "absolute"]):
                series = [item[curve_part] for item in parsed]
                baseline_series = [item[curve_part] for item in parsed_base]
                width = min(map(len, series))
                base_width = min(map(len, baseline_series)) if baseline_series else 0
                for index in range(width):
                    values = np.asarray([item[index] for item in series], dtype=float)
                    base_values = np.asarray([item[index] for item in baseline_series], dtype=float) if index < base_width else np.asarray([])
                    rows.append({
                        "variant": variant,
                        "metric": f"{metric}_{part_name}[{index}]",
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                        "delta_vs_baseline": float(values.mean() - base_values.mean()) if len(base_values) else np.nan,
                    })
    summary = pd.DataFrame(rows)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_file, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("results/celeba_graph_sensitivity/learned/metrics"))
    parser.add_argument("--output", type=Path, default=Path("results/celeba_graph_sensitivity/learned/summary.csv"))
    args = parser.parse_args()
    result = summarize(args.input_dir, args.output)
    print(result.to_string(index=False))
    print(f"\nSaved summary to {args.output}")


if __name__ == "__main__":
    main()
