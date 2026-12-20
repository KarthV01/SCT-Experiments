"""Train the research online policies and collect frozen MATD3 datasets."""

import argparse
from functools import partial
from pathlib import Path

import torch

from environments.particles import SCENARIOS
from .experiment import make_run
from .particle_data import ParticleDataset, collect_particle_dataset, train_online_particles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = Path(__file__).resolve().parents[1]
    run = make_run(root, "research", args.seed, args.device)
    report = partial(print, flush=True)

    report(f"Research online seed {run.seed}, device {run.device}, PyTorch {torch.__version__}, "
           f"{torch.get_num_threads()} CPU threads. Artifacts in {run.path}")
    for scenario in args.scenarios:
        train_online_particles(run, scenario, "MATD3", report=report)
        path = collect_particle_dataset(run, scenario, "expert", report=report)
        ParticleDataset(path, scenario, run.profile.transitions)
        train_online_particles(run, scenario, "MADDPG", report=report)
        for quality in ("medium", "random"):
            path = collect_particle_dataset(run, scenario, quality, report=report)
            ParticleDataset(path, scenario, run.profile.transitions)


if __name__ == "__main__":
    main()
