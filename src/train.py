"""
src/train.py
Main training script. Reads everything from configs/config.yaml.
Logs metrics, gradients, and sample predictions to Weights & Biases.

Run from the project root:
    python src/train.py
    python src/train.py --config configs/config.yaml   (explicit path)
"""

import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

# Make sure src/ is importable when run from project root
sys.path.insert(0, str(Path(__file__).parent))

from model   import EMNISTClassifier, count_parameters
from dataset import get_dataloaders, EMNIST_LABELS
from utils   import load_config, get_device, save_checkpoint, AverageMeter

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("wandb not installed — run `pip install wandb` to enable tracking.")


# ── Argument parsing ─────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML")
args = parser.parse_args()


# ── Load config ───────────────────────────────────────────────────────────────

cfg = load_config(args.config)
tc  = cfg["training"]
mc  = cfg["model"]
dc  = cfg["data"]
wc  = cfg["wandb"]

device = get_device()


# ── WandB init ────────────────────────────────────────────────────────────────

use_wandb = WANDB_AVAILABLE and wc.get("enabled", True)

if use_wandb:
    wandb.init(
        project = wc["project"],
        name    = cfg["project"]["name"],
        notes   = cfg["project"]["notes"],
        config  = {
            "epochs":        tc["epochs"],
            "batch_size":    tc["batch_size"],
            "learning_rate": tc["learning_rate"],
            "weight_decay":  tc["weight_decay"],
            "conv_channels": mc["conv_channels"],
            "fc_hidden":     mc["fc_hidden"],
            "dropout_conv":  mc["dropout_conv"],
            "dropout_fc":    mc["dropout_fc"],
            "val_split":     dc["val_split"],
            "num_classes":   dc["num_classes"],
        },
    )
    print(f"WandB run: {wandb.run.url}\n")
else:
    print("WandB disabled — metrics will only print to console.\n")


# ── Data ──────────────────────────────────────────────────────────────────────

train_loader, val_loader, test_loader = get_dataloaders(
    raw_dir     = dc["raw_dir"],
    batch_size  = tc["batch_size"],
    val_split   = dc["val_split"],
    num_workers = dc["num_workers"],
)


# ── Model ─────────────────────────────────────────────────────────────────────

model = EMNISTClassifier(
    num_classes    = dc["num_classes"],
    conv_channels  = mc["conv_channels"],
    fc_hidden      = mc["fc_hidden"],
    dropout_conv   = mc["dropout_conv"],
    dropout_fc     = mc["dropout_fc"],
).to(device)

print(f"\nModel parameters: {count_parameters(model):,}")

if use_wandb:
    wandb.watch(model, log="gradients", log_freq=100)


# ── Optimizer + scheduler ─────────────────────────────────────────────────────

optimizer = optim.Adam(
    model.parameters(),
    lr           = tc["learning_rate"],
    weight_decay = tc["weight_decay"],
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode      = "min",
    patience  = tc["scheduler"]["patience"],
    factor    = tc["scheduler"]["factor"],
    verbose   = True,
)

criterion = nn.CrossEntropyLoss()


# ── Helpers ───────────────────────────────────────────────────────────────────

def run_epoch(loader, train: bool):
    """One full pass through loader. Returns (avg_loss, accuracy %)."""
    model.train() if train else model.eval()
    loss_meter = AverageMeter("loss")
    correct    = 0
    total      = 0

    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for batch_idx, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss    = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            loss_meter.update(loss.item(), images.size(0))
            _, predicted = outputs.max(1)
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Log batch-level training loss to wandb
            if train and use_wandb and (batch_idx + 1) % wc["log_interval"] == 0:
                wandb.log({"batch/train_loss": loss.item()})

    return loss_meter.avg, 100.0 * correct / total


# ── Training loop ─────────────────────────────────────────────────────────────

best_val_acc  = 0.0
best_ckpt_path = None

print("\n" + "=" * 60)
print(" Training")
print("=" * 60 + "\n")

for epoch in range(1, tc["epochs"] + 1):

    train_loss, train_acc = run_epoch(train_loader, train=True)
    val_loss,   val_acc   = run_epoch(val_loader,   train=False)

    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch:02d}/{tc['epochs']:02d}  "
        f"| train loss {train_loss:.4f}  acc {train_acc:.2f}%"
        f"  | val loss {val_loss:.4f}  acc {val_acc:.2f}%"
        f"  | lr {current_lr:.6f}"
    )

    # ── WandB epoch log ──
    if use_wandb:
        wandb.log({
            "epoch":          epoch,
            "train/loss":     train_loss,
            "train/accuracy": train_acc,
            "val/loss":       val_loss,
            "val/accuracy":   val_acc,
            "lr":             current_lr,
        })

    # ── Save best model ──
    if val_acc > best_val_acc:
        best_val_acc   = val_acc
        best_ckpt_path = save_checkpoint(model, optimizer, epoch, val_acc, cfg)
        print(f"  ✓ New best saved → {best_ckpt_path}  ({best_val_acc:.2f}%)")

        if use_wandb:
            wandb.summary["best_val_acc"]   = best_val_acc
            wandb.summary["best_epoch"]     = epoch

print(f"\nTraining complete. Best val accuracy: {best_val_acc:.2f}%")


# ── Final test evaluation ─────────────────────────────────────────────────────

print("\nRunning final evaluation on test set...")
test_loss, test_acc = run_epoch(test_loader, train=False)
print(f"Test accuracy: {test_acc:.2f}%  |  Test loss: {test_loss:.4f}")

if use_wandb:
    wandb.summary["test_accuracy"] = test_acc
    wandb.summary["test_loss"]     = test_loss


# ── Log a sample prediction grid to WandB ────────────────────────────────────

if use_wandb:
    import torchvision
    import numpy as np

    model.eval()
    sample_images, sample_labels = next(iter(test_loader))
    sample_images = sample_images[:16].to(device)
    sample_labels = sample_labels[:16]

    with torch.no_grad():
        preds = model(sample_images).argmax(dim=1).cpu()

    wandb_images = []
    for i in range(16):
        img   = sample_images[i].cpu().squeeze().numpy()
        pred  = EMNIST_LABELS[preds[i].item()]
        truth = EMNIST_LABELS[sample_labels[i].item()]
        caption = f"pred: {pred}  truth: {truth}"
        wandb_images.append(wandb.Image(img, caption=caption))

    wandb.log({"test/sample_predictions": wandb_images})
    wandb.finish()

print("\nDone!")
