"""Time representative offline optimizer steps without touching research checkpoints."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from environments.particles import AGENTS, HORIZON, SCENARIOS
from .experiment import atomic_write, make_run, save_arrays, seed_everything
from .particle_data import ParticleDataset, QUALITIES, make_particles
from .particle_experiment import METHODS, _model, _objective, _steps


def _benchmark_dataset(path, scenario, seed):
    env = make_particles(scenario, research=True)
    rng = np.random.default_rng(seed)
    observations, actions, rewards = [], [], []
    for episode in range(8):
        obs, _ = env.reset(seed=seed + episode)
        history = [np.concatenate([obs[agent] for agent in AGENTS])]
        trajectory_actions, trajectory_rewards = [], []
        for _ in range(HORIZON):
            joint = rng.uniform(-1, 1, size=(len(AGENTS), 2)).astype(np.float32)
            obs, reward, _, _, _ = env.step(dict(zip(AGENTS, joint)))
            history.append(np.concatenate([obs[agent] for agent in AGENTS]))
            trajectory_actions.append(joint)
            trajectory_rewards.append([reward[agent] for agent in AGENTS])
        observations.append(history)
        actions.append(trajectory_actions)
        rewards.append(trajectory_rewards)
    save_arrays(path / "episodes-000000.npz", observations=np.array(observations, dtype=np.float32),
                actions=np.array(actions, dtype=np.float32), rewards=np.array(rewards, dtype=np.float32))
    return ParticleDataset(path, scenario, 8 * HORIZON)


def benchmark_offline(run, scenario, *, methods=METHODS, samples=10, warmup=3, report=print):
    """Time full update calls using eight random rollouts with research tensor shapes."""
    if samples < 1 or warmup < 1:
        raise ValueError("samples and warmup must be positive")
    if run.name != "research":
        raise ValueError("Use the research profile for representative timing.")
    rows = []
    cuda = run.device.type == "cuda"
    with TemporaryDirectory(dir=run.path) as work:
        dataset = _benchmark_dataset(Path(work), scenario, run.seed)
        for method in methods:
            seed_everything(run.seed)
            rng = np.random.default_rng(run.seed)
            model = _model(run, scenario, "expert", method).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=run.profile.learning_rate,
                                          weight_decay=run.profile.weight_decay)
            after_step = getattr(model, "update_targets", None)
            if cuda:
                torch.cuda.reset_peak_memory_stats(run.device)
            for index in range(warmup + samples):
                if index == warmup:
                    if cuda:
                        torch.cuda.synchronize(run.device)
                    started = perf_counter()
                optimizer.zero_grad(set_to_none=True)
                loss = _objective(run, dataset, model, method, rng)
                loss.backward()
                optimizer.step()
                if after_step is not None:
                    after_step()
            if cuda:
                torch.cuda.synchronize(run.device)
            seconds = (perf_counter() - started) / samples
            peak_mib = torch.cuda.max_memory_allocated(run.device) / 2**20 if cuda else np.nan
            for quality in QUALITIES:
                updates = _steps(run.profile, quality, method)
                rows.append((scenario, str(run.device), quality, method, samples, seconds, peak_mib,
                             updates, updates * seconds / 3_600))
            report(f"{scenario} / {method} / {seconds:.4f} s per update over {samples} updates")
            del optimizer, model, loss
    return pd.DataFrame(rows, columns=[
        "environment", "device", "dataset", "algorithm", "timed_updates", "seconds_per_update",
        "peak_cuda_mib", "planned_updates", "estimated_optimization_hours",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="simple_world")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    options = parser.parse_args()
    run = make_run(Path(__file__).resolve().parents[1], "research", device=options.device)
    results = benchmark_offline(run, options.scenario, methods=options.methods, samples=options.samples,
                                warmup=options.warmup)
    path = run.path / "benchmark" / f"offline-{options.scenario}-{run.device.type}.csv"
    atomic_write(path, lambda file: results.to_csv(file, index=False))
    print(results.groupby("dataset").estimated_optimization_hours.sum().to_string(), flush=True)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
