#!/usr/bin/env python3
"""Recompute graph intervention curves on clean CelebA test features.

Reads graph arrays and trained checkpoints from one graph-sensitivity result
folder. Writes separate CSV/PDF outputs under intervention_curves_clean/;
existing (noise-corrupted) intervention outputs are left untouched.
"""

from __future__ import annotations

import argparse
import csv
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
from causalcgm.dataloader import load_preprocessed_data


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


def clean_curves(model: CausalCGM, graph: np.ndarray, x: torch.Tensor,
                 truth: torch.Tensor, *, install_graph: bool = True) -> list[dict]:
    """Mirror interventions_from_root's three scores, without perturbing x."""
    graph_tensor = torch.as_tensor(graph)
    nx_graph = nx.from_numpy_array((graph > 0.1).astype(np.int64), create_using=nx.DiGraph)

    # Keep the repository's existing intervention order: descending number of
    # reachable descendants, with the task output excluded from interventions.
    reachability = graph.copy()
    for source in range(graph.shape[0]):
        for target in range(graph.shape[1]):
            if source != target and nx.has_path(nx_graph, source, target):
                reachability[source, target] = 1
    order = np.flip(np.argsort(reachability.sum(axis=1))).tolist()
    task_index = truth.shape[1] - 1
    order = [int(i) for i in order if int(i) != task_index]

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
                     x_test: torch.Tensor, truth: torch.Tensor) -> int:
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
        rows = clean_curves(model, graph, x_test, truth)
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
                       truth: torch.Tensor, seed: int) -> int:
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
        curve_rows = clean_curves(model, graph, x_test, truth, install_graph=install_graph)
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
    (*_, x_test, c_test, y_test, _, _, _) = load_preprocessed_data(str(args.data_root))
    x_test = x_test.float()
    truth = torch.cat((c_test.float(), y_test.float()), dim=1)
    if args.main_baselines:
        count = run_main_baselines(result_root, x_test, truth, args.seed)
        if not count:
            raise RuntimeError("No explicit baseline checkpoints found. Rerun the main experiment with the updated run.py first.")
    else:
        graph_dirs = sorted({path.parent.parent for path in result_root.rglob("graphs/*.npy")})
        if not graph_dirs:
            parser.error(f"No graph folders found beneath {result_root}")
        count = sum(run_graph_folder(folder, args.seed, x_test, truth)
                    for folder in graph_dirs)
        if not count:
            raise RuntimeError("No graph checkpoints found; wait for runs to finish or check their checkpoint folders.")


if __name__ == "__main__":
    main()
