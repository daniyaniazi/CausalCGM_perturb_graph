#!/usr/bin/env python
"""Train only the seed-0 supplied-graph CausalCGM on CelebA.

This writes the checkpoint expected by recompute_clean_intervention_curves.py
without rerunning the other main models/seeds or rewriting their metric CSVs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from causalcgm.causalcgm import CausalCGM
from causalcgm.dataloader import load_preprocessed_data

seed = 0
seed_everything(seed)
dataset = "celeba"
epochs = 40
embedding_size = 8
ce_size = embedding_size
gamma = 1
lambda_cace_2 = 0.0
batch_size = 128

data_dir = PROJECT_ROOT / "datasets" / dataset
arrays = [
    "train_features.npy", "train_concepts.npy", "train_tasks.npy",
    "test_features.npy", "test_concepts.npy", "test_tasks.npy",
]
missing = [name for name in arrays if not (data_dir / name).is_file()]
if missing:
    raise FileNotFoundError(
        f"Missing preprocessed CelebA arrays in {data_dir}: {', '.join(missing)}. "
        "Run the existing CelebA preprocessing step first."
    )

(x_train, c_train, y_train, _x_test, _c_test, _y_test,
 dag_init, to_check, _label_names) = load_preprocessed_data(base_dir=str(data_dir))

# Match run.py's seed-0 shuffle and 80/20 train/validation split.
idx = torch.randperm(x_train.shape[0])
x_train, c_train, y_train = x_train[idx], c_train[idx], y_train[idx]
split = int(x_train.shape[0] * 0.8)
x_val, c_val, y_val = x_train[split:], c_train[split:], y_train[split:]
x_train, c_train, y_train = x_train[:split], c_train[:split], y_train[:split]
s_train = torch.cat((c_train, y_train), dim=1)
s_val = torch.cat((c_val, y_val), dim=1)
train_loader = DataLoader(TensorDataset(x_train, s_train), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(x_val, s_val), batch_size=batch_size, shuffle=False)

n_concepts = c_train.shape[1]
n_classes = y_train.shape[1]
model = CausalCGM(
    x_train.shape[1], embedding_size, n_concepts, n_classes,
    ce_size, gamma, 0, lambda_cace_2,
    probabilistic=False, no_out_task=False,
)
if dag_init is not None:
    model.concept_embedder.eq_model.fc1.weight = torch.nn.Parameter(
        dag_init, requires_grad=False
    )
    model.concept_embedder.eq_model.edges_to_check = to_check

checkpoint_dir = PROJECT_ROOT / "results" / dataset / "checkpoints" / "CausalCGM_given" / "seed_0"
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint_callback = ModelCheckpoint(
    dirpath=str(checkpoint_dir),
    monitor="val_concept_accuracy",
    mode="max",
    save_weights_only=True,
)
print(f"Training only CausalCGM_given, CelebA seed 0; checkpoint directory: {checkpoint_dir}")
trainer = Trainer(
    max_epochs=epochs,
    accelerator="cpu",
    enable_checkpointing=True,
    callbacks=[checkpoint_callback],
)
trainer.fit(model, train_loader, val_loader)
if not checkpoint_callback.best_model_path:
    raise RuntimeError("Training finished without producing a best checkpoint")
print(f"Saved best seed-0 supplied-model checkpoint: {checkpoint_callback.best_model_path}")
