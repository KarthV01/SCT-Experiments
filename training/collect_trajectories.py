"""Collect offline trajectories from a frozen policy checkpoint."""

import json
from pathlib import Path

from ._rollout import transitions


def collect_trajectories(
    make_env, load_policy, *, checkpoint, dataset_path, episodes, seed=0,
    encode=None,
):
    """Write one JSON array of transitions per episode to a JSONL dataset.

    load_policy(checkpoint, env, seed=seed) returns an evaluation-ready
    policy exposing act(observations). Supply encode to convert types that
    JSON cannot serialize by default, such as NumPy arrays. The environment
    must expose close().
    """
    if episodes < 1:
        raise ValueError("episodes must be positive")

    dataset_path = Path(dataset_path)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    env = make_env()
    try:
        policy = load_policy(checkpoint, env, seed=seed)
        with dataset_path.open("x", encoding="utf-8") as dataset:
            for episode in range(episodes):
                trajectory = list(transitions(env, policy.act, seed=seed + episode))
                dataset.write(json.dumps(trajectory, default=encode) + "\n")
    finally:
        env.close()
    return dataset_path
