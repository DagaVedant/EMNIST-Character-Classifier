"""
src/evaluate.py
Load a saved checkpoint and run a full evaluation on the test set.
Prints per-class accuracy and optionally logs a confusion matrix to WandB.

Run from the project root:
    python src/evaluate.py
    python src/evaluate.py --checkpoint checkpoints/best_model.pth
    python src/evaluate.py --wandb        (log confusion matrix to WandB)
"""

import sys
import argparse
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).parent))

from model   import EMNISTClassifier
from dataset import get_dataloaders, EMNIST_LABELS
from utils   import load_config, get_device, load_checkpoint


# ── Args ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--config",     default="configs/config.yaml")
parser.add_argument("--checkpoint", default=None, help="Override checkpoint path from config")
parser.add_argument("--wandb",      action="store_true", help="Log confusion matrix to WandB")
args = parser.parse_args()


# ── Setup ─────────────────────────────────────────────────────────────────────

cfg    = load_config(args.config)
device = get_device()

ckpt_path = args.checkpoint or str(
    Path(cfg["checkpoints"]["dir"]) / cfg["checkpoints"]["filename"]
)

_, _, test_loader = get_dataloaders(
    raw_dir     = cfg["data"]["raw_dir"],
    batch_size  = cfg["training"]["batch_size"],
    num_workers = cfg["data"]["num_workers"],
)

model = EMNISTClassifier(
    num_classes   = cfg["data"]["num_classes"],
    conv_channels = cfg["model"]["conv_channels"],
    fc_hidden     = cfg["model"]["fc_hidden"],
    dropout_conv  = cfg["model"]["dropout_conv"],
    dropout_fc    = cfg["model"]["dropout_fc"],
).to(device)

load_checkpoint(model, ckpt_path, device)
model.eval()


# ── Collect predictions ───────────────────────────────────────────────────────

all_preds  = []
all_labels = []

print("\nRunning inference on test set...")

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        preds  = model(images).argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)

all_preds  = torch.cat(all_preds).numpy()
all_labels = torch.cat(all_labels).numpy()

overall_acc = 100.0 * (all_preds == all_labels).mean()
print(f"\nOverall test accuracy: {overall_acc:.2f}%\n")


# ── Per-class report ──────────────────────────────────────────────────────────

print("Per-class breakdown:")
print(classification_report(
    all_labels,
    all_preds,
    target_names=EMNIST_LABELS,
    digits=3,
))


# ── WandB confusion matrix ────────────────────────────────────────────────────

if args.wandb:
    try:
        import wandb

        wandb.init(
            project = cfg["wandb"]["project"],
            name    = "evaluate",
            job_type = "eval",
        )

        cm = confusion_matrix(all_labels, all_preds)

        wandb.log({
            "eval/confusion_matrix": wandb.plot.confusion_matrix(
                probs      = None,
                y_true     = all_labels.tolist(),
                preds      = all_preds.tolist(),
                class_names = EMNIST_LABELS,
            ),
            "eval/accuracy": overall_acc,
        })

        wandb.finish()
        print("\nConfusion matrix logged to WandB.")

    except ImportError:
        print("wandb not installed — skipping confusion matrix upload.")
