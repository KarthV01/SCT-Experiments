"""Train an injected offline model on saved trajectory windows."""

import json
from pathlib import Path
from random import Random


def train_offline(
    dataset_path, model, optimizer, prepare_batch, compute_loss, save_model,
    *, sequence_length, batch_size, epochs, checkpoint_path, seed=0,
):
    """Train a differentiable SCT, MADT, RMADT, or compatible baseline.

    prepare_batch turns lists of transition windows into (inputs, targets).
    model(inputs) performs the forward pass and compute_loss(predictions,
    targets) returns a scalar with backward(). Supply an optimizer exposing
    zero_grad() and step(), and save_model(model, path) to write the weights.
    Each epoch shuffles overlapping full-length windows within episodes.
    """
    if min(sequence_length, batch_size, epochs) < 1:
        raise ValueError("sequence_length, batch_size, and epochs must be positive")

    with Path(dataset_path).open(encoding="utf-8") as dataset:
        trajectories = [json.loads(line) for line in dataset]
    windows = [
        (trajectory, start)
        for trajectory in trajectories
        for start in range(len(trajectory) - sequence_length + 1)
    ]
    if not windows:
        raise ValueError("dataset has no episodes long enough for sequence_length")

    rng = Random(seed)
    model.train()
    for _ in range(epochs):
        rng.shuffle(windows)
        for offset in range(0, len(windows), batch_size):
            batch = [
                trajectory[start:start + sequence_length]
                for trajectory, start in windows[offset:offset + batch_size]
            ]
            inputs, targets = prepare_batch(batch)
            optimizer.zero_grad()
            loss = compute_loss(model(inputs), targets)
            loss.backward()
            optimizer.step()

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, checkpoint_path)
    return checkpoint_path
