#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/dani00003/CausalCGM_perturb_graph"
PYTHON_BIN="/home/dani00003/miniconda3/envs/cgm/bin/python"
CONDA_ENV_BIN="/home/dani00003/miniconda3/envs/cgm/bin"
DATA_ROOT="$PROJECT_ROOT/datasets/celeba"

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
GRAPH_FAMILY="${1:?Usage: run_graph_sensitivity.sh supplied|topology|density VARIANT}"
GRAPH_VARIANT="${2:?Usage: run_graph_sensitivity.sh supplied|topology|density VARIANT}"
if [[ "$GRAPH_FAMILY" != "supplied" && "$GRAPH_FAMILY" != "topology" && "$GRAPH_FAMILY" != "density" ]]; then
    echo "ERROR: graph family must be supplied, topology, or density" >&2
    exit 2
fi
if [[ "$GRAPH_FAMILY" == "supplied" ]]; then
    [[ "$GRAPH_VARIANT" == "0" ]] || { echo "ERROR: supplied graph variant must be 0" >&2; exit 2; }
elif ! [[ "$GRAPH_VARIANT" =~ ^[1-5]$ ]]; then
    echo "ERROR: perturbed graph variant must be an integer from 1 to 5" >&2
    exit 2
fi

echo "HOST=$(hostname)"
echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "Graph family=$GRAPH_FAMILY variant=$GRAPH_VARIANT; model seeds=0..4"
"$PYTHON_BIN" -V
"$PYTHON_BIN" -c "import torch, pytorch_lightning, torchvision; print('torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), 'lightning=', pytorch_lightning.__version__)"
"$PYTHON_BIN" server_scripts/perturb_graph/run_celeba_graph_sensitivity.py \
    --family "$GRAPH_FAMILY" \
    --variant "$GRAPH_VARIANT" \
    --data-root "$DATA_ROOT" \
    --output-root "$PROJECT_ROOT/results/celeba_graph_sensitivity"
