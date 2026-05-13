"""
src/utils.py
Shared helpers: config loading, checkpointing, device setup, logging.
"""

import os
import yaml
import torch
import torch.nn as nn
from pathlib import Path
from typing import Any, Dict


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load a YAML config file and return it as a nested dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ── Device ────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """Return CUDA if available, else CPU. Prints which one is being used."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Device : {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
    else:
        print("Device : CPU (no CUDA GPU found)")
    return device


# ── Checkpointing ─────────────────────────────────────────────────────────────

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_acc: float,
    config: Dict,
) -> str:
    """Save model + optimizer state. Returns the path it was saved to."""
    ckpt_dir  = Path(config["checkpoints"]["dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_path = ckpt_dir / config["checkpoints"]["filename"]

    torch.save(
        {
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc":              val_acc,
            "config":               config,
        },
        save_path,
    )
    return str(save_path)


def load_checkpoint(
    model: nn.Module,
    path: str,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
) -> Dict:
    """Load a checkpoint into model (and optionally optimizer). Returns the checkpoint dict."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"Loaded checkpoint from '{path}' (epoch {ckpt['epoch']}, val_acc {ckpt['val_acc']:.2f}%)")
    return ckpt


# ── Metrics ───────────────────────────────────────────────────────────────────

class AverageMeter:
    """Tracks a running average — used for loss and accuracy during an epoch."""

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0
