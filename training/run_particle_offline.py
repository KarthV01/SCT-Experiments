"""Fit disjoint offline models or evaluate complete particle datasets."""

import argparse
from pathlib import Path
from time import monotonic, sleep

import pandas as pd
import torch

from environments.particles import HORIZON, SCENARIOS
from .experiment import atomic_write, make_run
from .particle_data import ParticleDataset
from .particle_experiment import METHODS, benchmark_summary, evaluate_particles, fit_particle_dataset, read_ablation


QUALITY_ORDER = ("expert", "medium", "random")


def _wait_until(ready, description, wait_hours):
    deadline = monotonic() + 3600 * wait_hours
    while not ready():
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise RuntimeError(f"Required artifacts are unavailable for {description}.")
        print(f"Waiting for {description}", flush=True)
        sleep(min(60, remaining))


def _fit(run, scenario, quality, methods, wait_hours):
    root = run.path / scenario
    dataset_path = root / "datasets" / quality
    shard_count = (run.profile.transitions // HORIZON + 499) // 500
    _wait_until(lambda: len(list(dataset_path.glob("episodes-*.npz"))) == shard_count,
                f"{scenario} {quality} dataset ({shard_count} shards)", wait_hours)
    dataset = ParticleDataset(dataset_path, scenario, run.profile.transitions)
    for method in methods:
        path = root / "offline" / quality / f"{method}-training-summary.csv"
        if path.is_file() and path.with_name(f"{method}.pt").is_file():
            print(f"Reusing completed {scenario} {quality} {method}", flush=True)
            continue
        record = fit_particle_dataset(run, scenario, quality, dataset, methods=(method,))
        atomic_write(path, lambda temporary: record.to_csv(temporary, index=False))


def _evaluate(run, scenario, quality, wait_hours):
    root = run.path / scenario
    fit_paths = [root / "offline" / quality / f"{method}-training-summary.csv" for method in METHODS]
    expected = [root / "online" / "MADDPG-stage-validation.csv", *fit_paths]
    _wait_until(lambda: all(path.is_file() for path in expected),
                f"{scenario} {quality} offline fits and MADDPG checkpoint", wait_hours)
    full, _ = evaluate_particles(run, scenario, qualities=(quality,))
    summary = benchmark_summary(full)
    atomic_write(root / "evaluation" / quality / "summary.csv", lambda path: summary.to_csv(path, index=False))
    fitted = pd.concat((pd.read_csv(path) for path in fit_paths), ignore_index=True)
    atomic_write(root / "offline" / quality / "training_summary.csv", lambda path: fitted.to_csv(path, index=False))
    print(f"Completed {scenario} {quality} with {len(full):,} matched-seed evaluations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, help="Limit PyTorch CPU threads for this worker.")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument("--qualities", nargs="+", choices=QUALITY_ORDER, default=QUALITY_ORDER)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--wait-hours", type=float, default=0)
    opts = parser.parse_args()
    if opts.threads is not None:
        if opts.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(opts.threads)
    run = make_run(Path(__file__).resolve().parents[1], "research", opts.seed, opts.device)
    print(f"Research {opts.stage}: PyTorch {torch.__version__}, {run.device}, "
          f"{torch.get_num_threads()} CPU threads, seed {run.seed}", flush=True)
    for quality in opts.qualities:
        for scenario in opts.scenarios:
            if opts.stage == "fit":
                _fit(run, scenario, quality, opts.methods, opts.wait_hours)
            else:
                _evaluate(run, scenario, quality, opts.wait_hours)
        if opts.stage == "evaluate":
            completed = [name for name in QUALITY_ORDER if all(
                (run.path / scenario / "evaluation" / name / "summary.csv").is_file()
                for scenario in opts.scenarios
            )]
            read_ablation(run, qualities=completed, scenarios=opts.scenarios)


if __name__ == "__main__":
    main()
