#!/usr/bin/env python3
"""Train fixed-graph CausalCGM runs on supplied and learned CelebA DAG variants."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# When Python runs this file by path, sys.path[0] is this script's folder,
# not the repository root containing the causalcgm package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns
import torch
import pytorch_lightning as pl
from pytorch_lightning import Trainer, seed_everything
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

from causalcgm.causalcgm import CausalCGM
from causalcgm.dataloader import load_dag, load_preprocessed_data
from causalcgm.utils import cace_score, compute_pns_matrix, interventions_from_root


DENSITY_MULTIPLIERS = [0.50, 0.75, 1.25, 1.50, 1.75]
HAMMING_REPLACEMENT_PCTS = [0, 20, 50, 80, 100]
MODEL_SEEDS = [0]
FREEZE_MODES = ["resnet_only", "resnet_encoder", "resnet_encoder_generators", "resnet_encoder_predictors", "resnet_encoder_generators_predictors"]
METRIC_FIELDS = [
    "base_kind", "family", "variant", "model", "seed", "graph_edges", "graph_density",
    "freeze_mode", "freeze_feature_encoder", "freeze_context_generators", "freeze_graph_equations", "freeze_predictors",
    "graph_edge_replacements", "graph_hamming_cells", "graph_hamming_pct",
    "joint_accuracy", "concept_accuracy", "task_accuracy",
    "task_accuracy_perturb", "task_accuracy_perturb_block",
    "cace", "cace_block", "acc_int", "acc_int_only_concept",
    "acc_int_only_label", "acc_int_abs", "pns_mean",
]


def is_dag(adjacency: np.ndarray) -> bool:
    n = adjacency.shape[0]
    indegree = adjacency.sum(axis=0).astype(int).tolist()
    queue = [i for i, d in enumerate(indegree) if d == 0]
    visited = 0
    while queue:
        node = queue.pop()
        visited += 1
        for child in np.flatnonzero(adjacency[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(int(child))
    return visited == n


def reference_intervention_order(graph: np.ndarray, task_index: int) -> list[int]:
    """Use the supplied graph's descendant-count ordering for all variants."""
    binary = (graph > 0.1).astype(np.int64)
    graph_nx = nx.from_numpy_array(binary, create_using=nx.DiGraph)
    reachability = binary.copy()
    for source in range(binary.shape[0]):
        for target in range(binary.shape[1]):
            if source != target and nx.has_path(graph_nx, source, target):
                reachability[source, target] = 1
    order = np.flip(np.argsort(reachability.sum(axis=1))).tolist()
    return [int(node) for node in order if int(node) != task_index]


def make_topology_variant(base: np.ndarray, seed: int) -> np.ndarray:
    """Randomly rewire edges with directed 2-switches; preserve degree and DAG."""
    rng = np.random.default_rng(seed)
    graph = base.copy().astype(np.int64)
    edges = [tuple(map(int, e)) for e in np.argwhere(graph == 1)]
    if len(edges) < 2:
        raise ValueError("The source graph needs at least two edges to rewire")
    accepted = 0
    attempts = 0
    target = max(10, len(edges) * 4)
    while accepted < target and attempts < target * 100:
        attempts += 1
        i, j = rng.choice(len(edges), size=2, replace=False)
        a, b = edges[i]
        c, d = edges[j]
        if a == c or b == d or a == d or c == b:
            continue
        candidate = graph.copy()
        candidate[a, b] = candidate[c, d] = 0
        candidate[a, d] = candidate[c, b] = 1
        if candidate[a, d] == 0 or candidate[c, b] == 0:
            continue
        if candidate.sum() != graph.sum() or not is_dag(candidate):
            continue
        graph = candidate
        edges[i], edges[j] = (a, d), (c, b)
        accepted += 1
    if accepted == 0 or np.array_equal(graph, base):
        raise RuntimeError(f"Could not produce a distinct valid topology for seed {seed}")
    if not np.array_equal(graph.sum(axis=0), base.sum(axis=0)) or not np.array_equal(graph.sum(axis=1), base.sum(axis=1)):
        raise RuntimeError("Topology rewiring changed node degrees")
    return graph


def make_density_variant(base: np.ndarray, variant: int, seed: int) -> np.ndarray:
    """Change edge count while preserving a valid topological order."""
    multiplier = DENSITY_MULTIPLIERS[variant - 1]
    rng = np.random.default_rng(seed)
    graph = base.copy().astype(np.int64)
    n = graph.shape[0]
    edge_count = int(round(base.sum() * multiplier))
    # A topological order from the original DAG constrains additions to stay acyclic.
    indegree = graph.sum(axis=0).astype(int).tolist()
    queue = [i for i, d in enumerate(indegree) if d == 0]
    order = []
    while queue:
        node = queue.pop(0)
        order.append(node)
        for child in np.flatnonzero(graph[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(int(child))
    if len(order) != n:
        raise ValueError("Supplied CelebA graph is not acyclic")
    possible = [(order[i], order[j]) for i in range(n - 1) for j in range(i + 1, n)]
    current = [tuple(map(int, e)) for e in np.argwhere(graph == 1)]
    if edge_count < len(current):
        remove = rng.choice(len(current), size=len(current) - edge_count, replace=False)
        for i in remove:
            graph[current[int(i)]] = 0
    elif edge_count > len(current):
        absent = [edge for edge in possible if graph[edge] == 0]
        requested = edge_count - len(current)
        if requested > len(absent):
            raise ValueError(f"Requested {edge_count} edges, but at most {len(current) + len(absent)} fit this DAG ordering")
        add = rng.choice(len(absent), size=requested, replace=False)
        for i in add:
            graph[absent[int(i)]] = 1
    if not is_dag(graph):
        raise RuntimeError("Density variant violated DAG constraint")
    return graph


def make_hamming_variant(base: np.ndarray, percent: int, seed: int) -> tuple[np.ndarray, int]:
    """Replace a requested fraction of source edges while preserving edge count and DAG-ness.

    Percentage is measured against the number of source edges replaced. Each replacement
    flips two adjacency cells (remove one edge, add one edge).
    """
    base = (np.asarray(base) > 0).astype(np.int64)
    if not is_dag(base):
        raise ValueError("The supplied CelebA graph must be a DAG")
    rng = np.random.default_rng(seed)
    original_edges = [tuple(map(int, e)) for e in np.argwhere(base == 1)]
    replacements = int(round(len(original_edges) * percent / 100))
    if replacements == 0:
        return base.copy(), 0

    indegree = base.sum(axis=0).astype(int).tolist()
    queue = [i for i, degree in enumerate(indegree) if degree == 0]
    order = []
    while queue:
        node = queue.pop(0)
        order.append(node)
        for child in np.flatnonzero(base[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(int(child))
    if len(order) != base.shape[0]:
        raise ValueError("The supplied CelebA graph is not acyclic")
    # Use the graph's actual topological order. The supplied CelebA adjacency
    # does not make the final task symbol a sink, so do not impose that constraint.
    original_set = set(original_edges)
    additions = [(order[i], order[j]) for i in range(base.shape[0] - 1)
                 for j in range(i + 1, base.shape[0])
                 if (order[i], order[j]) not in original_set]
    if replacements > min(len(original_edges), len(additions)):
        raise ValueError(
            f"Cannot replace {replacements} of {len(original_edges)} edges while preserving a DAG"
        )
    removed_indices = rng.choice(len(original_edges), size=replacements, replace=False)
    added_indices = rng.choice(len(additions), size=replacements, replace=False)
    graph = base.copy()
    for index in removed_indices:
        graph[original_edges[int(index)]] = 0
    for index in added_indices:
        graph[additions[int(index)]] = 1
    if graph.sum() != base.sum() or not is_dag(graph):
        raise RuntimeError("Hamming variant violated edge-count or DAG constraints")
    if int(np.count_nonzero(graph != base)) != 2 * replacements:
        raise RuntimeError("Hamming variant does not have the requested adjacency distance")
    return graph, replacements


def load_graph(family: str, variant: int, output_root: Path, base_graph: np.ndarray) -> tuple[np.ndarray, str, int]:
    base = (np.asarray(base_graph) > 0).astype(np.int64)
    if not is_dag(base):
        raise ValueError("The learned CelebA graph must be a DAG")
    replacements = 0
    if family == "hamming":
        percent = HAMMING_REPLACEMENT_PCTS[variant - 1]
        graph, replacements = make_hamming_variant(base, percent, 62000 + variant)
        name = f"graph_{percent:02d}"
    elif family == "topology":
        graph = make_topology_variant(base, 42000 + variant)
        name = f"topology_{variant}"
    else:
        graph = make_density_variant(base, variant, 52000 + variant)
        name = f"density_{variant}_{str(DENSITY_MULTIPLIERS[variant - 1]).replace('.', 'p')}x"
    graph_dir = output_root / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    np.save(graph_dir / f"{name}.npy", graph)
    np.save(graph_dir / "base.npy", base)
    return graph, name, replacements


def fit_and_score(graph: np.ndarray, base_kind: str, family: str, variant_name: str, seed: int, data_root: Path, output_root: Path, freeze_mode: str = "resnet_only", graph_edge_replacements: int = 0, graph_hamming_pct: float = 0.0, intervention_order: list[int] | None = None) -> dict:
    seed_everything(seed, workers=True)
    (x_train, c_train, y_train, x_test, c_test, y_test, _, _, label_names) = load_preprocessed_data(str(data_root))
    n = x_train.shape[0]
    permutation = torch.randperm(n)
    x_train, c_train, y_train = x_train[permutation], c_train[permutation], y_train[permutation]
    n_val = int(n * 0.2)
    x_val, c_val, y_val = x_train[-n_val:], c_train[-n_val:], y_train[-n_val:]
    x_train, c_train, y_train = x_train[:-n_val], c_train[:-n_val], y_train[:-n_val]

    train_loader = DataLoader(TensorDataset(x_train, c_train, y_train), batch_size=128, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, c_val, y_val), batch_size=128, shuffle=False)
    x_test = x_test.float()
    c_test, y_test = c_test.float(), y_test.float()
    s_test = torch.cat((c_test, y_test), dim=1)
    n_concepts, n_classes = c_train.shape[1], y_train.shape[1]
    model = CausalCGM(x_train.shape[1], 8, n_concepts, n_classes, 8, 1, 0, 0.0, probabilistic=False, no_out_task=False)
    # Install the fixed graph on the same device as the model before Lightning
    # starts its validation sanity check. Replacing fc1.weight with a CPU
    # Parameter here can leave the graph equation on CPU while batches are on
    # CUDA, producing a matmul device mismatch.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if graph.shape != (n_concepts + n_classes, n_concepts + n_classes):
        raise ValueError(f"Graph shape {graph.shape} does not match model symbols {n_concepts + n_classes}")
    graph_tensor = torch.as_tensor(graph, dtype=torch.float32, device=device)
    model.concept_embedder.eq_model.fc1.weight = torch.nn.Parameter(graph_tensor, requires_grad=False)
    model.concept_embedder.eq_model.edges_to_check = []
    freeze_encoder = freeze_mode != "resnet_only"
    freeze_generators = freeze_mode in {"resnet_encoder_generators", "resnet_encoder_generators_predictors"}
    freeze_predictors = freeze_mode in {"resnet_encoder_predictors", "resnet_encoder_generators_predictors"}
    # Graph-equation networks remain trainable in every ablation. The final
    # mode freezes the encoder, context generators, and predictors, leaving
    # these equations as the only trainable component.
    freeze_equations = False
    if freeze_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
    if freeze_generators:
        for parameter in model.concept_embedder.concept_context_generators.parameters():
            parameter.requires_grad = False
    if freeze_predictors:
        for module in (model.concept_embedder.concept_prob_predictor,
                       model.concept_embedder.concept_prob_predictor_post):
            for parameter in module.parameters():
                parameter.requires_grad = False
    if freeze_equations:
        for parameter in model.concept_embedder.eq_model.parameters():
            parameter.requires_grad = False

    checkpoint_dir = output_root / "checkpoints" / family / variant_name / f"seed_{seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    callback = pl.callbacks.ModelCheckpoint(
        dirpath=checkpoint_dir,
        monitor="val_concept_accuracy",
        mode="max",
        save_weights_only=True,
    )
    trainer = Trainer(
        max_epochs=40,
        accelerator="auto",
        enable_checkpointing=True,
        callbacks=[callback],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, train_loader, val_loader)
    if callback.best_model_path:
        model.load_state_dict(torch.load(callback.best_model_path, map_location="cpu")["state_dict"])
    # Scoring and intervention utilities below use CPU test tensors and NumPy
    # metrics. Return the trained model to CPU before inference to keep those
    # tensors and all model modules on one device.
    model = model.to(device="cpu")
    model.eval()

    adjacency = torch.from_numpy(graph).float()
    model.concept_embedder.compute_parent_indices()
    # Match the repository's fixed CelebA intervention and blocking indices.
    perturb_idx, block_idx = [2], [0, 1]
    s_fake_1, s_fake_0 = s_test.clone(), s_test.clone()
    s_fake_1[:, perturb_idx] = 1
    s_fake_0[:, perturb_idx] = 0
    s_perturb = s_test.clone()
    s_perturb[:, perturb_idx] = 1 - s_test[:, perturb_idx]
    with torch.no_grad():
        prediction = model.forward(x_test)
        pred_1 = model.forward(x_test, c=s_fake_1, intervention_idxs=perturb_idx)
        pred_0 = model.forward(x_test, c=s_fake_0, intervention_idxs=perturb_idx)
        pred_1_block = model.forward(x_test, c=s_fake_1, intervention_idxs=perturb_idx + block_idx)
        pred_0_block = model.forward(x_test, c=s_fake_0, intervention_idxs=perturb_idx + block_idx)
        pred_perturb = model.forward(x_test, c=s_perturb, intervention_idxs=perturb_idx)
        pred_perturb_block = model.forward(x_test, c=s_perturb, intervention_idxs=perturb_idx + block_idx)

    # Fix the random noise used inside interventions_from_root for comparable metrics.
    torch.manual_seed(seed + 81000)
    acc_int = interventions_from_root(adjacency.clone(), model, x_test, s_test, order=intervention_order, exclude=[], exclude_labels=[s_test.shape[1] - 1])
    torch.manual_seed(seed + 81000)
    acc_int_concept = interventions_from_root(adjacency.clone(), model, x_test, s_test, order=intervention_order, exclude=[s_test.shape[1] - 1], exclude_labels=[s_test.shape[1] - 1])
    torch.manual_seed(seed + 81000)
    acc_int_label = interventions_from_root(adjacency.clone(), model, x_test, s_test, order=intervention_order, exclude=[], exclude_labels=[s_test.shape[1] - 1], compute_label=True)
    torch.manual_seed(seed + 81000)
    acc_int_abs = interventions_from_root(adjacency.clone(), model, x_test, s_test, order=intervention_order, exclude=[], exclude_labels=[s_test.shape[1] - 1], absolute=True)
    torch.manual_seed(seed + 81000)
    pns = compute_pns_matrix(x_test, model, graph.copy())
    pns_values = [value[0] for row in pns for value in row if isinstance(value, tuple)]

    row = {
        "base_kind": base_kind,
        "family": family,
        "variant": variant_name,
        "model": "CausalCGM_given",
        "seed": seed,
        "graph_edges": int(graph.sum()),
        "graph_density": float(graph.sum() / (graph.shape[0] * (graph.shape[0] - 1) / 2)),
        "freeze_mode": freeze_mode,
        "freeze_feature_encoder": freeze_encoder,
        "freeze_context_generators": freeze_generators,
        "freeze_graph_equations": freeze_equations,
        "freeze_predictors": freeze_predictors,
        "graph_edge_replacements": graph_edge_replacements,
        "graph_hamming_cells": 2 * graph_edge_replacements if family == "hamming" else 0,
        "graph_hamming_pct": graph_hamming_pct,
        "joint_accuracy": float(accuracy_score(s_test.numpy().ravel(), prediction.numpy().ravel() > 0.5)),
        "concept_accuracy": float(accuracy_score(c_test.numpy().ravel(), prediction[:, :-1].numpy().ravel() > 0.5)),
        "task_accuracy": float(accuracy_score(y_test.numpy().ravel(), prediction[:, -1].numpy().ravel() > 0.5)),
        "task_accuracy_perturb": float(accuracy_score(y_test.numpy().ravel(), pred_perturb[:, -1].numpy().ravel() > 0.5)),
        "task_accuracy_perturb_block": float(accuracy_score(y_test.numpy().ravel(), pred_perturb_block[:, -1].numpy().ravel() > 0.5)),
        "cace": float(cace_score(pred_1[:, -1], pred_0[:, -1]).detach().item()),
        "cace_block": float(cace_score(pred_1_block[:, -1], pred_0_block[:, -1]).detach().item()),
        "acc_int": json.dumps(acc_int),
        "acc_int_only_concept": json.dumps(acc_int_concept),
        "acc_int_only_label": json.dumps(acc_int_label),
        "acc_int_abs": json.dumps(acc_int_abs),
        "pns_mean": float(np.mean(pns_values)) if pns_values else float("nan"),
    }
    return row


def save_intervention_curves(rows: list[dict], variant_name: str, output_root: Path) -> None:
    """Write intervention points and plot curves for the recorded model seeds."""
    curve_fields = {
        "concepts": "acc_int_only_concept",
        "task": "acc_int_only_label",
        "all_symbols": "acc_int_abs",
    }
    curve_dir = output_root / "intervention_curves"
    curve_dir.mkdir(parents=True, exist_ok=True)
    curve_rows = []
    parsed = {curve: [] for curve in curve_fields}
    for row in rows:
        for curve, field in curve_fields.items():
            delta, absolute = json.loads(row[field])
            parsed[curve].append((int(row["seed"]), delta, absolute))
            if absolute:
                curve_rows.append({
                    "variant": variant_name,
                    "seed": row["seed"],
                    "curve": curve,
                    "intervened_nodes": 0,
                    "delta_accuracy": np.nan,
                    "absolute_accuracy": absolute[0],
                })
            for step, value in enumerate(delta, start=1):
                curve_rows.append({
                    "variant": variant_name,
                    "seed": row["seed"],
                    "curve": curve,
                    "intervened_nodes": step,
                    "delta_accuracy": value,
                    "absolute_accuracy": absolute[step] if step < len(absolute) else np.nan,
                })
    import pandas as pd

    pd.DataFrame(curve_rows).to_csv(curve_dir / f"{variant_name}.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"concepts": "#3569a8", "task": "#d17a22", "all_symbols": "#548b57"}
    labels = {"concepts": "Concept accuracy", "task": "Task accuracy", "all_symbols": "All-symbol accuracy"}
    for curve, observations in parsed.items():
        max_steps = min(len(item[1]) for item in observations)
        deltas = np.asarray([item[1][:max_steps] for item in observations], dtype=float)
        x_delta = np.arange(1, max_steps + 1)
        delta_mean = deltas.mean(axis=0)
        delta_std = deltas.std(axis=0, ddof=1) if len(deltas) > 1 else np.zeros(max_steps)
        axes[0].plot(x_delta, delta_mean, marker="o", label=labels[curve], color=colors[curve])
        axes[0].fill_between(x_delta, delta_mean - delta_std, delta_mean + delta_std, color=colors[curve], alpha=0.15)

        max_points = min(len(item[2]) for item in observations)
        absolute = np.asarray([item[2][:max_points] for item in observations], dtype=float)
        x_absolute = np.arange(max_points)
        abs_mean = absolute.mean(axis=0)
        abs_std = absolute.std(axis=0, ddof=1) if len(absolute) > 1 else np.zeros(max_points)
        axes[1].plot(x_absolute, abs_mean, marker="o", label=labels[curve], color=colors[curve])
        axes[1].fill_between(x_absolute, abs_mean - abs_std, abs_mean + abs_std, color=colors[curve], alpha=0.15)

    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set(title="Change in accuracy after interventions", xlabel="Number of cumulatively intervened concepts", ylabel="Accuracy change")
    axes[1].set(title="Accuracy along the intervention sequence", xlabel="Number of cumulatively intervened concepts", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle(f"CelebA CausalCGM intervention curves: {variant_name}")
    fig.tight_layout()
    fig.savefig(curve_dir / f"{variant_name}.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-kind", choices=["supplied", "learned"], required=True)
    parser.add_argument("--family", choices=["topology", "density", "hamming"], required=True)
    parser.add_argument("--variant", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--base-graph", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--freeze-feature-encoder", action="store_true")
    parser.add_argument("--freeze-mode", choices=FREEZE_MODES, default=None)
    args = parser.parse_args()
    replacements = 0
    hamming_pct = 0.0
    if args.family == "hamming":
        hamming_pct = HAMMING_REPLACEMENT_PCTS[args.variant - 1]
        variant_name = f"graph_{hamming_pct:02d}"
    elif args.family == "topology":
        variant_name = f"topology_{args.variant}"
    else:
        variant_name = f"density_{args.variant}_{str(DENSITY_MULTIPLIERS[args.variant - 1]).replace('.', 'p')}x"
    supplied_tensor, _, _ = load_dag("celeba")
    supplied_graph = supplied_tensor.numpy().astype(np.int64)
    task_index = supplied_graph.shape[0] - 1
    shared_intervention_order = reference_intervention_order(supplied_graph, task_index)
    if args.base_kind == "supplied":
        base_graph = supplied_graph
    else:
        if args.base_graph is None:
            parser.error("--base-graph is required when --base-kind=learned")
        base_graph = (np.load(args.base_graph) > 0.01).astype(np.int64)
    if not is_dag(base_graph):
        raise ValueError(f"The {args.base_kind} CelebA graph must be a DAG")
    graph, variant_name, replacements = load_graph(args.family, args.variant, args.output_root, base_graph)
    if args.family == "hamming" and base_graph.sum():
        hamming_pct = 100.0 * replacements / float(base_graph.sum())
    label_names = load_dag("celeba")[2]
    plot_dir = args.output_root / "heatmaps"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 6))
    sns.heatmap(graph, xticklabels=label_names, yticklabels=label_names, cmap="coolwarm", cbar=True, vmin=0, vmax=1)
    plt.title(f"CelebA {args.base_kind} graph: {variant_name}")
    plt.tight_layout()
    plt.savefig(plot_dir / f"{variant_name}.pdf")
    plt.close()

    metric_dir = args.output_root / "metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)
    output_csv = metric_dir / f"{variant_name}.csv"
    freeze_mode = args.freeze_mode or ("resnet_encoder" if args.freeze_feature_encoder else "resnet_only")
    rows = [fit_and_score(graph, args.base_kind, args.family, variant_name, seed, args.data_root, args.output_root,
                          freeze_mode=freeze_mode,
                          graph_edge_replacements=replacements, graph_hamming_pct=hamming_pct,
                          intervention_order=shared_intervention_order)
            for seed in MODEL_SEEDS]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    save_intervention_curves(rows, variant_name, args.output_root)
    print(f"Saved {len(rows)} seed results to {output_csv}")


if __name__ == "__main__":
    main()
