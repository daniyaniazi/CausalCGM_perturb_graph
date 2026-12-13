#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/dani00003/CausalCGM_perturb_graph"
PYTHON_BIN="/home/dani00003/miniconda3/envs/cgm/bin/python"
CONDA_ENV_BIN="/home/dani00003/miniconda3/envs/cgm/bin"
DATA_ROOT="$PROJECT_ROOT/datasets/celeba"
LEARNED_GRAPH="$PROJECT_ROOT/results/celeba/learned_graphs/learned_graph_seed_0.npy"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: cgm Python environment not found: $PYTHON_BIN" >&2
    exit 127
fi
for array in train_features train_concepts train_tasks test_features test_concepts test_tasks; do
    if [[ ! -f "$DATA_ROOT/${array}.npy" ]]; then
        echo "ERROR: missing $DATA_ROOT/${array}.npy; run the main CelebA reproduction first" >&2
        exit 2
    fi
done

cd "$PROJECT_ROOT"
export PATH="$CONDA_ENV_BIN:$PATH"
BASE_KIND="${1:?Usage: run_graph_sensitivity.sh supplied|learned baseline|topology|density VARIANT}"
GRAPH_FAMILY="${2:?Usage: run_graph_sensitivity.sh supplied|learned baseline|topology|density VARIANT}"
GRAPH_VARIANT="${3:?Usage: run_graph_sensitivity.sh supplied|learned baseline|topology|density VARIANT}"
if [[ "$BASE_KIND" != "supplied" && "$BASE_KIND" != "learned" ]]; then
    echo "ERROR: base kind must be supplied or learned" >&2
    exit 2
fi
if [[ "$GRAPH_FAMILY" != "baseline" && "$GRAPH_FAMILY" != "topology" && "$GRAPH_FAMILY" != "density" ]]; then
    echo "ERROR: graph family must be baseline, topology, or density" >&2
    exit 2
fi
if [[ "$GRAPH_FAMILY" == "baseline" ]]; then
    [[ "$GRAPH_VARIANT" == "0" ]] || { echo "ERROR: baseline variant must be 0" >&2; exit 2; }
elif ! [[ "$GRAPH_VARIANT" =~ ^[1-5]$ ]]; then
    echo "ERROR: perturbed graph variant must be an integer from 1 to 5" >&2
    exit 2
fi
if [[ "$BASE_KIND" == "learned" && ! -f "$LEARNED_GRAPH" ]]; then
    echo "ERROR: saved learned graph not found: $LEARNED_GRAPH; run the main CelebA experiment first" >&2
    exit 2
fi

echo "HOST=$(hostname)"
echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "Base graph=$BASE_KIND; perturbation=$GRAPH_FAMILY variant=$GRAPH_VARIANT; model seeds=0..4"
"$PYTHON_BIN" -V
"$PYTHON_BIN" -c "import torch, pytorch_lightning, torchvision; print('torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), 'lightning=', pytorch_lightning.__version__)"
ARGS=(
    --base-kind "$BASE_KIND"
    --family "$GRAPH_FAMILY"
    --variant "$GRAPH_VARIANT"
    --data-root "$DATA_ROOT"
    --output-root "$PROJECT_ROOT/results/celeba_graph_sensitivity/$BASE_KIND"
)
if [[ "$BASE_KIND" == "learned" ]]; then
    ARGS+=(--base-graph "$LEARNED_GRAPH")
fi
"$PYTHON_BIN" server_scripts/perturb_graph/run_celeba_graph_sensitivity.py "${ARGS[@]}"
