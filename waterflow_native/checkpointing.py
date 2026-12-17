"""Select resumable official flow checkpoints, including legacy best-only runs."""
from __future__ import annotations

from pathlib import Path


def checkpoint_epoch(path: Path) -> int:
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    required = {"epoch", "model_state_dict", "optimizer_state_dict", "optimizer_step_count"}
    if not required.issubset(state):
        raise ValueError(f"Incomplete flow training checkpoint: {path}")
    epoch = state["epoch"]
    if not isinstance(epoch, int) or epoch < 1:
        raise ValueError(f"Invalid flow checkpoint epoch: {path}")
    return epoch


def latest_flow_checkpoint(directory: Path) -> Path | None:
    periodic = [path for path in directory.glob("epoch_*.pt")
                if path.stem.removeprefix("epoch_").isdigit()]
    candidates = []
    if periodic:
        candidates.append(max(periodic, key=lambda path: int(path.stem.removeprefix("epoch_"))))
    # Prefer last.pt on ties. Never substitute best weights without their optimizer.
    candidates.extend(path for path in (directory / "best.pt", directory / "last.pt") if path.is_file())
    if not candidates:
        return None
    return max(candidates, key=lambda path: (checkpoint_epoch(path), path.name == "last.pt"))
