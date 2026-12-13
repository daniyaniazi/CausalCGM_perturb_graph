#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/dani00003/CausalCGM_perturb_graph"
PYTHON_BIN="/home/dani00003/miniconda3/envs/cgm/bin/python"
CONDA_ENV_BIN="/home/dani00003/miniconda3/envs/cgm/bin"
RAW_CELEBA="/home/dani00003/.cache/c2bm/CelebA/celeba"
DATA_ROOT="$PROJECT_ROOT/datasets/celeba"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: cgm Python environment not found: $PYTHON_BIN" >&2
    exit 127
fi
if [[ ! -d "$RAW_CELEBA/img_align_celeba" || ! -f "$RAW_CELEBA/list_attr_celeba.txt" || ! -f "$RAW_CELEBA/list_eval_partition.txt" ]]; then
    echo "ERROR: CelebA images/annotations not found under $RAW_CELEBA" >&2
    exit 2
fi

# Correct the earlier flat symlink layout, if present, without touching its target.
if [[ -L "$DATA_ROOT" && "$(readlink -f "$DATA_ROOT")" == "$(readlink -f "$RAW_CELEBA")" ]]; then
    rm -- "$DATA_ROOT"
fi
mkdir -p "$DATA_ROOT"
if [[ ! -d "$DATA_ROOT/celeba/img_align_celeba" ]]; then
    if [[ -d "$DATA_ROOT/img_align_celeba" ]]; then
        ln -s . "$DATA_ROOT/celeba"
    else
        ln -s "$RAW_CELEBA" "$DATA_ROOT/celeba"
    fi
fi

cd "$PROJECT_ROOT"
export PATH="$CONDA_ENV_BIN:$PATH"
export CGM_DATASETS=celeba
echo "HOST=$(hostname)"
echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "Raw CelebA=$RAW_CELEBA"
echo "Results=$PROJECT_ROOT/results/celeba"
"$PYTHON_BIN" -V
"$PYTHON_BIN" -c "import torch, torchvision, pytorch_lightning; print('torch=', torch.__version__, 'torchvision=', torchvision.__version__, 'lightning=', pytorch_lightning.__version__)"

ARRAYS=(train_features.npy train_concepts.npy train_tasks.npy test_features.npy test_concepts.npy test_tasks.npy concept_names.pt task_names.pt)
NEED_PREPROCESS=0
for file in "${ARRAYS[@]}"; do
    if [[ ! -f "$DATA_ROOT/$file" ]]; then
        NEED_PREPROCESS=1
        break
    fi
done
if [[ "$NEED_PREPROCESS" == "1" ]]; then
    echo "Preprocessed CelebA arrays missing; extracting ResNet-18 embeddings..."
    "$PYTHON_BIN" -c "from causalcgm.utils import preprocess_dataset; preprocess_dataset('celeba')"
fi

echo "Running the original CausalCGM experiment on CelebA only (five seeds; four models)."
"$PYTHON_BIN" run.py
echo "Main CelebA experiment finished. Results are in $PROJECT_ROOT/results/celeba/"
