"""Shared profiles and checkpoint utilities for the reproduction notebooks."""

import os
import random
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch


@dataclass(frozen=True)
class Profile:
    online_steps: int
    online_batch: int
    online_warmup: int
    update_interval: int
    replay_size: int
    transitions: int
    evaluation_runs: int
    context: int
    batch: int
    hidden: int
    layers: int
    steps_per_epoch: int
    random_epochs: int
    bc_epochs: int
    ipd_updates: int
    baseline_updates: int


PROFILES = {
    "debug": Profile(100, 16, 25, 5, 256, 100, 3, 4, 8, 32, 1, 4, 2, 1, 30, 4),
    "paper": Profile(
        1_000_000, 256, 1_000, 4, 100_000, 1_000_000, 100, 20, 64, 128, 3,
        10_000, 10, 15, 2_000, 100_000,
    ),
}


@dataclass(frozen=True)
class Run:
    name: str
    seed: int
    device: torch.device
    path: Path

    @property
    def profile(self):
        return PROFILES[self.name]


def make_run(root, name="debug", seed=2025, device="auto"):
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}. Choose from {tuple(PROFILES)}.")
    if not 0 <= seed < 2**32 - 2_000_000:
        raise ValueError("Use a nonnegative seed below 2**32 - 2,000,000.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() or name == "paper" else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install the CUDA build of PyTorch or explicitly select cpu.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    path = Path(os.environ.get("SCT_ARTIFACT_ROOT", Path(root) / "artifacts")) / name / f"seed-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return Run(name, seed, device, path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_arrays(path, **arrays):
    def write(temporary):
        with temporary.open("wb") as file:
            np.savez_compressed(file, **arrays)

    atomic_write(path, write)


def optimize(model, *, steps, checkpoint, rng, objective, after_step=None, report=print):
    """Resume a seeded offline optimizer from a consistent update boundary."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    first_step = 0
    diagnostics = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["sampling_rng"]
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], next(model.parameters()).device)
        first_step, diagnostics = state["step"], state["diagnostics"]
        if first_step > steps:
            raise ValueError(f"Checkpoint {checkpoint} exceeds the configured step count.")

    model.train()
    interval = min(250, max(1, steps // 5))
    rolling = torch.zeros((), device=next(model.parameters()).device)
    for step in range(first_step + 1, steps + 1):
        loss = objective()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if after_step is not None:
            after_step()
        rolling += loss.detach()
        if step % interval == 0 or step == steps:
            count = step - max(first_step, (step - 1) // interval * interval)
            average = rolling.item() / count
            if not np.isfinite(average):
                raise FloatingPointError(f"Non-finite loss at step {step} for {checkpoint.name}.")
            rolling.zero_()
            diagnostics.append((step, average))
            atomic_write(checkpoint, lambda path: torch.save({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "sampling_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state(next(model.parameters()).device)
                    if next(model.parameters()).is_cuda else None
                ),
                "diagnostics": diagnostics,
            }, path))
            report(f"{checkpoint.stem} {step:,}/{steps:,} · loss {average:.5f}")
    model.eval()
    return diagnostics
