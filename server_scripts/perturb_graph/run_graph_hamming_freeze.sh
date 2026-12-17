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

PERCENT="${1:?Usage: run_graph_hamming_freeze.sh 0|20|50|80|100 FREEZE_MODE}"
FREEZE_MODE="${2:?Usage: run_graph_hamming_freeze.sh 0|20|50|80|100 FREEZE_MODE}"
case "$PERCENT" in
    0) VARIANT=1 ;;
    20) VARIANT=2 ;;
    50) VARIANT=3 ;;
    80) VARIANT=4 ;;
    100) VARIANT=5 ;;
    *) echo "ERROR: Hamming percentage must be 0, 20, 50, 80, or 100" >&2; exit 2 ;;
esac
case "$FREEZE_MODE" in
    resnet_only|resnet_encoder|resnet_encoder_generators|resnet_encoder_predictors|resnet_encoder_generators_predictors) ;;
    *) echo "ERROR: unknown freeze mode: $FREEZE_MODE" >&2; exit 2 ;;
esac
PADDED_PERCENT=$(printf '%02d' "$PERCENT")
OUTPUT_ROOT="$PROJECT_ROOT/results/celeba_graph_sensitivity/component_freezing/$FREEZE_MODE/graph_$PADDED_PERCENT"

cd "$PROJECT_ROOT"
export PATH="$CONDA_ENV_BIN:$PATH"
echo "HOST=$(hostname)"
echo "Graph source=supplied; Hamming replacement=$PERCENT%; mode=$FREEZE_MODE; model seed=0"
ARGS=(
    --base-kind supplied
    --family hamming
    --variant "$VARIANT"
    --data-root "$DATA_ROOT"
    --output-root "$OUTPUT_ROOT"
)
ARGS+=(--freeze-mode "$FREEZE_MODE")
"$PYTHON_BIN" server_scripts/perturb_graph/run_celeba_graph_sensitivity.py \
    "${ARGS[@]}"
