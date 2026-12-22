#!/usr/bin/env python3
"""Recompute graph intervention curves on clean CelebA test features.

Reads graph arrays and trained checkpoints from one graph-sensitivity result
folder. Writes separate CSV/PDF outputs under intervention_curves_clean/;
existing (noise-corrupted) intervention outputs are left untouched.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from sklearn.metrics import accuracy_score

from causalcgm.causalcgm import CausalCGM
from causalcgm.dataloader import load_dag, load_preprocessed_data


CURVES = ("concepts", "task", "all_symbols")


def get_variant_family(name: str) -> str:
    if name.startswith("topology_"):
        return "topology"
    if name.startswith("density_"):
        return "density"
    if name.startswith("graph_"):
        return "hamming"
    raise ValueError(f"Cannot determine graph family from variant name {name!r}")


def accuracy_for(prediction: torch.Tensor, truth: torch.Tensor, indices: list[int]) -> float:
    return float(accuracy_score(truth[:, indices].reshape(-1).cpu().numpy(),
                                (prediction[:, indices].reshape(-1) > 0.5).cpu().numpy()))


def intervention_order_from_graph(graph: np.ndarray, task_index: int) -> list[int]:
    """Use the project's descendant-count ordering for a reference graph."""
    nx_graph = nx.from_numpy_array((graph > 0.1).astype(np.int64), create_using=nx.DiGraph)
    reachability = graph.copy()
    for source in range(graph.shape[0]):
        for target in range(graph.shape[1]):
            if source != target and nx.has_path(nx_graph, source, target):
                reachability[source, target] = 1
    order = np.flip(np.argsort(reachability.sum(axis=1))).tolist()
    return [int(i) for i in order if int(i) != task_index]


def clean_curves(model: CausalCGM, graph: np.ndarray, x: torch.Tensor,
                 truth: torch.Tensor, *, install_graph: bool = True,
                 intervention_order: list[int] | None = None) -> list[dict]:
    """Mirror interventions_from_root's three scores, without perturbing x."""
    graph_tensor = torch.as_tensor(graph)
    task_index = truth.shape[1] - 1
    order = (intervention_order_from_graph(graph, task_index)
             if intervention_order is None else list(intervention_order))
    if task_index in order or set(order) != set(range(task_index)):
        raise ValueError("Intervention order must list every concept once and omit the task")

    if install_graph:
        model.concept_embedder.eq_model.fc1.weight = torch.nn.Parameter(
            graph_tensor.float(), requires_grad=False)
        model.concept_embedder.eq_model.edges_to_check = []
    model.concept_embedder.compute_parent_indices()
    model.eval()

    results = {name: [] for name in CURVES}
    intervened: list[int] = []
    with torch.no_grad():
        baseline = model(x)
        results["concepts"].append(accuracy_for(baseline, truth,
            [i for i in range(truth.shape[1] - 1)]))
        results["task"].append(accuracy_for(baseline, truth, [task_index]))
        results["all_symbols"].append(accuracy_for(baseline, truth,
            list(range(truth.shape[1]))))

        for node in order:
            intervened.append(node)
            prediction = model(x, c=truth, intervention_idxs=intervened)
            concept_indices = [i for i in range(task_index) if i not in intervened]
            if concept_indices:
                results["concepts"].append(accuracy_for(prediction, truth, concept_indices))
            results["task"].append(accuracy_for(prediction, truth, [task_index]))
            results["all_symbols"].append(accuracy_for(
                prediction, truth, list(range(truth.shape[1]))))

    rows = []
    for curve in CURVES:
        for step, value in enumerate(results[curve]):
            rows.append({"curve": curve, "intervened_nodes": step,
                         "absolute_accuracy": value})
    return rows


def run_graph_folder(result_root: Path, seed: int,
                     x_test: torch.Tensor, truth: torch.Tensor,
                     intervention_order: list[int]) -> int:
    graph_dir = result_root / "graphs"
    if not graph_dir.is_dir():
        return 0
    output_dir = result_root / "intervention_curves_clean"
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    plotted: dict[str, dict[str, list[float]]] = {name: {} for name in CURVES}
    n_concepts, n_classes = truth.shape[1] - 1, 1

    for graph_path in sorted(graph_dir.glob("*.npy")):
        variant = graph_path.stem
        if variant == "base":
            continue
        family = get_variant_family(variant)
        checkpoint_dir = result_root / "checkpoints" / family / variant / f"seed_{seed}"
        checkpoints = list(checkpoint_dir.glob("*.ckpt")) if checkpoint_dir.exists() else []
        if not checkpoints:
            print(f"SKIP {result_root.name}/{variant}: no checkpoint in {checkpoint_dir}")
            continue
        checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime)
        graph = (np.load(graph_path) > 0).astype(np.int64)
        model = CausalCGM(x_test.shape[1], 8, n_concepts, n_classes, 8, 1, 0,
                          0.0, probabilistic=False, no_out_task=False)
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state.get("state_dict", state))
        rows = clean_curves(model, graph, x_test, truth,
                            intervention_order=intervention_order)
        curve_values = {curve: [] for curve in CURVES}
        for row in rows:
            row.update({"base_kind": result_root.name, "variant": variant,
                        "seed": seed, "feature_input": "clean_test_features"})
            all_rows.append(row)
            curve_values[row["curve"]].append(row["absolute_accuracy"])
        for curve in CURVES:
            plotted[curve][variant] = curve_values[curve]
        print(f"Computed clean-feature curves for {result_root.name}/{variant} using {checkpoint.name}")

    if not all_rows:
        return 0
    csv_path = output_dir / f"seed_{seed}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["base_kind", "variant", "seed",
            "feature_input", "curve", "intervened_nodes", "absolute_accuracy"])
        writer.writeheader()
        writer.writerows(all_rows)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    for axis, curve in zip(axes, CURVES):
        for variant, values in plotted[curve].items():
            axis.plot(range(len(values)), values, marker="o", label=variant)
        axis.set_title(curve.replace("_", " ").title())
        axis.set_xlabel("Cumulatively intervened concepts")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Accuracy on clean test features")
    axes[-1].legend(fontsize="small", loc="best")
    fig.suptitle(f"{result_root.name.title()} graph variants: clean-feature interventions")
    fig.tight_layout()
    pdf_path = output_dir / f"seed_{seed}.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {csv_path}")
    print(f"Saved {pdf_path}")
    return len(plotted["all_symbols"])


def run_main_baselines(result_root: Path, x_test: torch.Tensor,
                       truth: torch.Tensor, seed: int,
                       intervention_order: list[int]) -> int:
    """Process the explicit best-checkpoint files written by reproduce_cgm/run.py."""
    checkpoint_root = result_root / "checkpoints"
    graph_root = result_root / "learned_graphs"
    output_root = result_root / "intervention_curves_clean" / f"seed_{seed}"
    output_root.mkdir(parents=True, exist_ok=True)
    n_concepts, n_classes = truth.shape[1] - 1, 1
    # The supplied graph is defined by the project dataloader.
    from causalcgm.dataloader import load_dag
    supplied_graph = load_dag("celeba")[0].numpy().astype(np.int64)
    model_specs = {
        "CausalCGM_given": (checkpoint_root / "CausalCGM_given" / f"seed_{seed}",
                            supplied_graph, True),
        "CausalCGM": (checkpoint_root / "CausalCGM" / f"seed_{seed}",
                      graph_root / f"learned_graph_seed_{seed}.npy", False),
    }
    rows_by_model: dict[str, dict[str, list[float]]] = {}
    csv_rows: list[dict] = []
    baseline_metric_rows: list[dict] = []
    for model_name, (model_checkpoint_dir, graph_source, install_graph) in model_specs.items():
        checkpoints = list(model_checkpoint_dir.glob("*.ckpt")) if model_checkpoint_dir.exists() else []
        if not checkpoints:
            print(f"SKIP baseline {model_name} seed {seed}: no explicit checkpoint in {model_checkpoint_dir}")
            continue
        checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime)
        if isinstance(graph_source, Path):
            if not graph_source.exists():
                print(f"SKIP baseline {model_name} seed {seed}: graph missing at {graph_source}")
                continue
            graph = np.load(graph_source)
        else:
            graph = graph_source
        model = CausalCGM(x_test.shape[1], 8, n_concepts, n_classes, 8, 1, 0,
                          0.0, probabilistic=False, no_out_task=False)
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state.get("state_dict", state))
        curve_rows = clean_curves(model, graph, x_test, truth,
                                  install_graph=install_graph,
                                  intervention_order=intervention_order)
        with torch.no_grad():
            prediction = model(x_test)
        truth_np = truth.numpy()
        pred_np = (prediction.numpy() > 0.5).astype(np.int64)
        task_index = truth.shape[1] - 1
        task_curve = sorted(
            (row for row in curve_rows if row["curve"] == "task"),
            key=lambda row: row["intervened_nodes"],
        )
        task_curve_x = np.asarray([row["intervened_nodes"] for row in task_curve], dtype=float)
        task_curve_y = np.asarray([row["absolute_accuracy"] for row in task_curve], dtype=float)
        intervention_auc = (
            float(np.trapz(task_curve_y, task_curve_x) /
                  (task_curve_x[-1] - task_curve_x[0]) * 100)
            if len(task_curve_x) >= 2 and task_curve_x[-1] > task_curve_x[0]
            else float("nan")
        )
        baseline_metric_rows.append({
            "model": model_name, "seed": seed,
            "task_accuracy_pct": float(accuracy_score(truth_np[:, task_index], pred_np[:, task_index]) * 100),
            "overall_concept_accuracy_pct": float(accuracy_score(
                truth_np[:, :task_index].reshape(-1), pred_np[:, :task_index].reshape(-1)) * 100),
            "clean_task_intervention_auc_pct": intervention_auc,
            "final_clean_task_intervention_accuracy_pct": (
                float(task_curve_y[-1] * 100) if len(task_curve_y) else float("nan")
            ),
            **{f"concept_{i:02d}_accuracy_pct": float(accuracy_score(
                truth_np[:, i], pred_np[:, i]) * 100) for i in range(task_index)},
        })
        rows_by_model[model_name] = {curve: [] for curve in CURVES}
        for row in curve_rows:
            row.update({"base_kind": "main_baseline", "variant": model_name,
                        "seed": seed, "feature_input": "clean_test_features"})
            csv_rows.append(row)
            rows_by_model[model_name][row["curve"]].append(row["absolute_accuracy"])
        print(f"Computed clean baseline curves for {model_name}, seed {seed}")

    if not csv_rows:
        return 0
    csv_path = output_root / "curves.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["base_kind", "variant", "seed",
            "feature_input", "curve", "intervened_nodes", "absolute_accuracy"])
        writer.writeheader()
        writer.writerows(csv_rows)
    metric_path = output_root / "baseline_metrics.csv"
    if baseline_metric_rows:
        with metric_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(baseline_metric_rows[0]))
            writer.writeheader()
            writer.writerows(baseline_metric_rows)
        print(f"Saved {metric_path}")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for axis, curve in zip(axes, CURVES):
        for model_name, values_by_curve in rows_by_model.items():
            values = values_by_curve[curve]
            axis.plot(range(len(values)), values, marker="o", label=model_name)
        axis.set_title(curve.replace("_", " ").title())
        axis.set_xlabel("Cumulatively intervened concepts")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Accuracy on clean test features")
    axes[-1].legend(fontsize="small", loc="best")
    fig.suptitle(f"Main CelebA baselines, seed {seed}: clean-feature interventions")
    fig.tight_layout()
    pdf_path = output_root / "curves.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {csv_path}")
    print(f"Saved {pdf_path}")
    return len(rows_by_model)


def run_component_freezing(result_root: Path, seed: int,
                           x_test: torch.Tensor, truth: torch.Tensor,
                           concept_names: list[str] | None = None,
                           intervention_order: list[int] | None = None) -> int:
    """Write clean curves grouped by freeze mode, with graph variants overlaid."""
    freeze_modes = (
        "resnet_only", "resnet_encoder", "resnet_encoder_generators",
        "resnet_encoder_predictors", "resnet_encoder_generators_predictors",
    )
    n_concepts, n_classes = truth.shape[1] - 1, 1
    output_root = result_root / "intervention_curves_clean"
    output_root.mkdir(parents=True, exist_ok=True)
    baseline_curves_path = (PROJECT_ROOT / "results" / "celeba" /
                            "intervention_curves_clean" / f"seed_{seed}" / "curves.csv")
    if not baseline_curves_path.exists():
        raise RuntimeError(
            f"Missing clean supplied baseline curves at {baseline_curves_path}. "
            "Run recompute_clean_intervention_curves.py --result-root results/celeba --main-baselines first."
        )
    import pandas as pd
    baseline_curves = pd.read_csv(baseline_curves_path)
    baseline_variant_column = "variant" if "variant" in baseline_curves else "model"
    baseline_curves = baseline_curves[
        (baseline_curves[baseline_variant_column] == "CausalCGM_given") &
        (baseline_curves["seed"] == seed)
    ]
    if baseline_curves.empty:
        raise RuntimeError(f"No CausalCGM_given seed {seed} curve in {baseline_curves_path}")
    all_family_rows: list[dict] = []
    variant_metric_rows: list[dict] = []
    total_variants = 0
    task_index = truth.shape[1] - 1
    n_concepts = task_index
    if concept_names is None:
        concept_names = [f"concept_{i:02d}" for i in range(n_concepts)]
    concept_columns = []
    for i in range(n_concepts):
        name = concept_names[i] if i < len(concept_names) else f"concept_{i:02d}"
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_").lower()
        concept_columns.append(f"concept_{i:02d}_{safe_name}_accuracy_pct")

    for freeze_mode in freeze_modes:
        mode_root = result_root / freeze_mode
        if not mode_root.is_dir():
            continue
        family_rows: list[dict] = []
        plotted: dict[str, dict[str, list[float]]] = {name: {} for name in CURVES}

        for graph_folder in sorted(mode_root.glob("graph_*")):
            graph_dir = graph_folder / "graphs"
            for graph_path in sorted(graph_dir.glob("*.npy")) if graph_dir.is_dir() else []:
                graph_name = graph_path.stem
                if graph_name == "base":
                    continue
                family = get_variant_family(graph_name)
                checkpoint_dir = (graph_folder / "checkpoints" / family / graph_name
                                  / f"seed_{seed}")
                checkpoints = list(checkpoint_dir.glob("*.ckpt")) if checkpoint_dir.exists() else []
                if not checkpoints:
                    print(f"SKIP {freeze_mode}/{graph_folder.name}: no checkpoint in {checkpoint_dir}")
                    continue
                checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime)
                graph = (np.load(graph_path) > 0).astype(np.int64)
                model = CausalCGM(x_test.shape[1], 8, n_concepts, n_classes, 8, 1, 0,
                                  0.0, probabilistic=False, no_out_task=False)
                state = torch.load(checkpoint, map_location="cpu")
                model.load_state_dict(state.get("state_dict", state))
                curve_rows = clean_curves(model, graph, x_test, truth,
                                          intervention_order=intervention_order)
                with torch.no_grad():
                    prediction = model(x_test)
                truth_np = truth.numpy()
                pred_np = (prediction.numpy() > 0.5).astype(np.int64)
                concept_accuracy = accuracy_score(
                    truth_np[:, :n_concepts].reshape(-1), pred_np[:, :n_concepts].reshape(-1)
                ) * 100
                task_accuracy = accuracy_score(truth_np[:, task_index], pred_np[:, task_index]) * 100
                task_curve = sorted(
                    (row for row in curve_rows if row["curve"] == "task"),
                    key=lambda row: row["intervened_nodes"],
                )
                task_curve_x = np.asarray([row["intervened_nodes"] for row in task_curve], dtype=float)
                task_curve_y = np.asarray([row["absolute_accuracy"] for row in task_curve], dtype=float)
                intervention_auc = (
                    float(np.trapz(task_curve_y, task_curve_x) /
                          (task_curve_x[-1] - task_curve_x[0]) * 100)
                    if len(task_curve_x) >= 2 and task_curve_x[-1] > task_curve_x[0]
                    else float("nan")
                )
                graph_base_path = graph_dir / "graphs" / "base.npy"
                graph_base = np.load(graph_base_path) if graph_base_path.exists() else None
                metric_row = {
                    "freeze_mode": freeze_mode,
                    "graph_variant": graph_folder.name,
                    "model_graph": graph_name,
                    "seed": seed,
                    "graph_edges": int(graph.sum()),
                    "adjacency_hamming_distance_cells": (
                        int(np.count_nonzero(graph != graph_base)) if graph_base is not None else np.nan
                    ),
                    "task_accuracy_pct": float(task_accuracy),
                    "overall_concept_accuracy_pct": float(concept_accuracy),
                    "clean_task_intervention_auc_pct": intervention_auc,
                    "final_clean_task_intervention_accuracy_pct": (
                        float(task_curve_y[-1] * 100) if len(task_curve_y) else float("nan")
                    ),
                }
                for i, column in enumerate(concept_columns):
                    metric_row[column] = float(
                        accuracy_score(truth_np[:, i], pred_np[:, i]) * 100
                    )
                variant_metric_rows.append(metric_row)
                values = {curve: [] for curve in CURVES}
                for row in curve_rows:
                    row.update({
                        "base_kind": "component_freezing",
                        "freeze_mode": freeze_mode,
                        "graph_variant": graph_folder.name,
                        "model_graph": graph_name,
                        "seed": seed,
                        "feature_input": "clean_test_features",
                    })
                    family_rows.append(row)
                    all_family_rows.append(row.copy())
                    values[row["curve"]].append(row["absolute_accuracy"])
                for curve in CURVES:
                    plotted[curve][graph_folder.name] = values[curve]
                total_variants += 1
                print(f"Computed clean-feature curves for {freeze_mode}/{graph_folder.name}")

        if not family_rows:
            continue
        # Include the one original supplied-graph model as a visible reference
        # in every freeze-mode figure and family-wise curve CSV.
        for _, baseline_row in baseline_curves.iterrows():
            curve_name = baseline_row["curve"]
            row = {
                "base_kind": "main_baseline",
                "freeze_mode": freeze_mode,
                "graph_variant": "original_supplied_baseline",
                "model_graph": "CausalCGM_given",
                "seed": seed,
                "feature_input": "clean_test_features",
                "curve": curve_name,
                "intervened_nodes": int(baseline_row["intervened_nodes"]),
                "absolute_accuracy": float(baseline_row["absolute_accuracy"]),
            }
            family_rows.append(row)
            all_family_rows.append(row.copy())
            plotted[curve_name].setdefault("original_supplied_baseline", []).append(
                float(baseline_row["absolute_accuracy"])
            )
        mode_output = output_root / freeze_mode
        mode_output.mkdir(parents=True, exist_ok=True)
        fields = ["base_kind", "freeze_mode", "graph_variant", "model_graph", "seed",
                  "feature_input", "curve", "intervened_nodes", "absolute_accuracy"]
        csv_path = mode_output / f"seed_{seed}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(family_rows)

        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
        for axis, curve in zip(axes, CURVES):
            for graph_variant, values in plotted[curve].items():
                if graph_variant == "original_supplied_baseline":
                    axis.plot(range(len(values)), values, marker="o", linestyle="--",
                              color="black", linewidth=2.2, label="Original supplied CGM (seed 0)")
                else:
                    axis.plot(range(len(values)), values, marker="o", label=graph_variant)
            axis.set_title(curve.replace("_", " ").title())
            axis.set_xlabel("Cumulatively intervened concepts")
            axis.grid(True, alpha=0.3)
        axes[0].set_ylabel("Accuracy on clean test features")
        axes[-1].legend(fontsize="small", loc="best", title="Graph variant")
        fig.suptitle(f"{freeze_mode}: clean-feature interventions across graph variants, seed {seed}")
        fig.tight_layout()
        pdf_path = mode_output / f"seed_{seed}.pdf"
        fig.savefig(pdf_path)
        plt.close(fig)
        print(f"Saved {csv_path}")
        print(f"Saved {pdf_path}")

    if all_family_rows:
        combined_path = output_root / f"all_freeze_modes_seed_{seed}.csv"
        fields = ["base_kind", "freeze_mode", "graph_variant", "model_graph", "seed",
                  "feature_input", "curve", "intervened_nodes", "absolute_accuracy"]
        with combined_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_family_rows)
        print(f"Saved combined family-wise curves {combined_path}")

    if variant_metric_rows:
        metric_output = result_root / "clean_metrics"
        metric_output.mkdir(parents=True, exist_ok=True)
        base_metrics = ["task_accuracy_pct", "overall_concept_accuracy_pct",
                        "clean_task_intervention_auc_pct",
                        "final_clean_task_intervention_accuracy_pct"]
        delta_metrics = base_metrics + concept_columns
        metrics_by_mode: dict[str, list[dict]] = {}
        for row in variant_metric_rows:
            metrics_by_mode.setdefault(row["freeze_mode"], []).append(row)
        baseline_path = (PROJECT_ROOT / "results" / "celeba" /
                         "intervention_curves_clean" / f"seed_{seed}" / "baseline_metrics.csv")
        baseline_row = None
        if baseline_path.exists():
            baseline_df = __import__("pandas").read_csv(baseline_path)
            matched = baseline_df[(baseline_df["model"] == "CausalCGM_given") &
                                  (baseline_df["seed"] == seed)]
            if not matched.empty:
                baseline_row = matched.iloc[0].to_dict()
        if baseline_row is None:
            raise RuntimeError(
                f"Missing supplied seed-{seed} baseline metrics at {baseline_path}. "
                "Run recompute_clean_intervention_curves.py --result-root results/celeba --main-baselines first."
            )
        baseline_values = {
            "task_accuracy_pct": baseline_row["task_accuracy_pct"],
            "overall_concept_accuracy_pct": baseline_row["overall_concept_accuracy_pct"],
            "clean_task_intervention_auc_pct": np.nan,
            "final_clean_task_intervention_accuracy_pct": np.nan,
        }
        baseline_curve_path = baseline_path.parent / "curves.csv"
        baseline_curve = __import__("pandas").read_csv(baseline_curve_path)
        baseline_curve = baseline_curve[(baseline_curve["model" if "model" in baseline_curve else "variant"] == "CausalCGM_given") &
                                        (baseline_curve["curve"] == "task")]
        baseline_curve = baseline_curve.sort_values("intervened_nodes")
        if not baseline_curve.empty:
            bx = baseline_curve["intervened_nodes"].to_numpy(dtype=float)
            by = baseline_curve["absolute_accuracy"].to_numpy(dtype=float)
            baseline_values["clean_task_intervention_auc_pct"] = float(
                np.trapz(by, bx) / (bx[-1] - bx[0]) * 100) if len(bx) > 1 and bx[-1] > bx[0] else np.nan
            baseline_values["final_clean_task_intervention_accuracy_pct"] = float(by[-1] * 100)
        for i in range(len(concept_columns)):
            baseline_values[concept_columns[i]] = baseline_row.get(f"concept_{i:02d}_accuracy_pct", np.nan)
        for mode, rows in metrics_by_mode.items():
            for row in rows:
                for column in delta_metrics:
                    delta_column = f"delta_{column.removesuffix('_pct')}_pp"
                    reference_value = baseline_values.get(column, np.nan)
                    row[delta_column] = (abs(row[column] - reference_value)
                                         if np.isfinite(row[column]) and np.isfinite(reference_value) else np.nan)
                row["delta_reference"] = "main_CausalCGM_given_seed_0"

        variant_fields = ["freeze_mode", "graph_variant", "model_graph", "seed", "delta_reference", "graph_edges",
                          "adjacency_hamming_distance_cells"]
        for metric in base_metrics:
            variant_fields.extend([metric, f"delta_{metric.removesuffix('_pct')}_pp"])
        for column in concept_columns:
            variant_fields.extend([column, f"delta_{column.removesuffix('_pct')}_pp"])
        variant_path = metric_output / f"variant_metrics_seed_{seed}.csv"
        with variant_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=variant_fields)
            writer.writeheader()
            writer.writerows(variant_metric_rows)

        individual_path = metric_output / f"individual_concept_metrics_seed_{seed}.csv"
        individual_fields = ["freeze_mode", "graph_variant", "model_graph", "seed",
                             "concept_index", "concept_name", "accuracy_pct", "delta_accuracy_pp"]
        with individual_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=individual_fields)
            writer.writeheader()
            for row in variant_metric_rows:
                for i, column in enumerate(concept_columns):
                    writer.writerow({
                        "freeze_mode": row["freeze_mode"],
                        "graph_variant": row["graph_variant"],
                        "model_graph": row["model_graph"],
                        "seed": seed,
                        "concept_index": i,
                        "concept_name": concept_names[i] if i < len(concept_names) else column,
                        "accuracy_pct": row[column],
                        "delta_accuracy_pp": row[f"delta_{column.removesuffix('_pct')}_pp"],
                    })

        delta_columns = [f"delta_{column.removesuffix('_pct')}_pp" for column in base_metrics]
        concept_delta_columns = [f"delta_{column.removesuffix('_pct')}_pp"
                                 for column in concept_columns]
        summary_metrics = (["graph_edges", "adjacency_hamming_distance_cells"] + base_metrics
                           + delta_columns + concept_columns + concept_delta_columns)
        summary_fields = ["freeze_mode", "graph_variant_count"]
        for column in summary_metrics:
            summary_fields.extend([f"{column}_mean", f"{column}_std"])
        summary_rows = []
        for mode, rows in metrics_by_mode.items():
            summary = {"freeze_mode": mode, "graph_variant_count": len(rows)}
            for column in summary_metrics:
                vals = np.asarray([row[column] for row in rows], dtype=float)
                vals = vals[np.isfinite(vals)]
                summary[f"{column}_mean"] = float(vals.mean()) if len(vals) else np.nan
                summary[f"{column}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else np.nan)
            summary_rows.append(summary)
        summary_path = metric_output / f"family_mean_std_seed_{seed}.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Saved per-variant metrics {variant_path}")
        print(f"Saved per-concept metrics {individual_path}")
        print(f"Saved family mean/std summary {summary_path}")
    return total_variants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True,
                        help="Graph result folder, component_freezing folder, or results/celeba for --main-baselines")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "datasets" / "celeba")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--main-baselines", action="store_true",
                        help="Process explicit results/celeba/checkpoints saved by run.py")
    args = parser.parse_args()
    result_root = args.result_root.resolve()
    (*_, x_test, c_test, y_test, _, _, concept_names) = load_preprocessed_data(str(args.data_root))
    x_test = x_test.float()
    truth = torch.cat((c_test.float(), y_test.float()), dim=1)
    supplied_graph = load_dag("celeba")[0].numpy().astype(np.int64)
    shared_order = intervention_order_from_graph(supplied_graph, truth.shape[1] - 1)
    if args.main_baselines:
        count = run_main_baselines(result_root, x_test, truth, args.seed, shared_order)
        if not count:
            raise RuntimeError("No explicit baseline checkpoints found. Rerun the main experiment with the updated run.py first.")
    elif (result_root / "resnet_only").is_dir() or (result_root / "resnet_encoder").is_dir():
        count = run_component_freezing(result_root, args.seed, x_test, truth,
                                       concept_names, shared_order)
        if not count:
            raise RuntimeError("No component-freezing checkpoints found; wait for runs to finish or check their checkpoint folders.")
    else:
        graph_dirs = sorted({path.parent.parent for path in result_root.rglob("graphs/*.npy")})
        if not graph_dirs:
            parser.error(f"No graph folders found beneath {result_root}")
        count = sum(run_graph_folder(folder, args.seed, x_test, truth, shared_order)
                    for folder in graph_dirs)
        if not count:
            raise RuntimeError("No graph checkpoints found; wait for runs to finish or check their checkpoint folders.")


if __name__ == "__main__":
    main()
