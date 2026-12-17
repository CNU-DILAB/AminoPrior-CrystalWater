"""Epoch-based validation-loss stopping, independent of checkpoint selection."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .common import write_json


class ValidationEarlyStopping:
    def __init__(self, patience: int = 30, min_delta: float = 0.0):
        if patience < 0 or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Early-stop patience/min_delta must be finite and nonnegative")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_epoch = None
        self.bad_epochs = 0
        self.history = []

    @property
    def stopped(self) -> bool:
        return self.patience > 0 and self.bad_epochs >= self.patience

    def observe(self, epoch: int, loss: float) -> bool:
        if epoch < 1 or (self.history and epoch <= self.history[-1]["epoch"]):
            raise ValueError("Early-stop epochs must be positive and strictly increasing")
        loss = float(loss)
        if math.isfinite(loss) and loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.best_epoch = epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        self.history.append({
            "epoch": epoch, "val_loss": loss if math.isfinite(loss) else None,
            "best_val_loss": self.best_loss if math.isfinite(self.best_loss) else None,
            "best_epoch": self.best_epoch, "bad_epochs": self.bad_epochs,
        })
        return self.stopped

    def save(self, path: Path) -> None:
        write_json(path, {
            "monitor": "val_loss", "mode": "min", "patience": self.patience,
            "min_delta": self.min_delta, "enabled": self.patience > 0,
            "stopped_early": self.stopped, "history": self.history,
            **(self.history[-1] if self.history else {}),
        })

    def restore(self, path: Path, checkpoint_epoch: int) -> bool:
        if not path.is_file():
            return False
        saved = json.loads(path.read_text())
        if saved["patience"] != self.patience or saved["min_delta"] != self.min_delta:
            raise ValueError("Early-stop settings changed on resume; keep the same settings or disable with patience=0")
        history = [row for row in saved["history"] if row["epoch"] <= checkpoint_epoch]
        if not history or history[-1]["epoch"] != checkpoint_epoch:
            raise ValueError(f"No early-stop state for resumed checkpoint epoch {checkpoint_epoch}")
        # A crash may leave the JSON ahead of the last periodic checkpoint.
        # Restore only the history belonging to the model being resumed.
        self.history = history
        state = history[-1]
        self.best_loss = state["best_val_loss"] if state["best_val_loss"] is not None else float("inf")
        self.best_epoch = state["best_epoch"]
        self.bad_epochs = state["bad_epochs"]
        return True
