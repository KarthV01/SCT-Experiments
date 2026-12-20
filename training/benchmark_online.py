"""Time research online environment interactions and optimizer updates."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from environments.particles import AGENTS, HORIZON, SCENARIOS
from .experiment import make_run
from .particle_data import ONLINE, Replay, make_particles, observation_dims


def measure(run, scenario, method):
    env = make_particles(scenario, research=True)
    learner = ONLINE[method](env, seed=run.seed, batch_size=run.profile.online_batch, device=run.device)
    replay = Replay(1_000, observation_dims(env))
    rng = np.random.default_rng(run.seed)
    controls = rng.uniform(-1, 1, (replay.size, len(AGENTS), 2)).astype(np.float32)

    begun = perf_counter()
    for index, values in enumerate(controls):
        if index % HORIZON == 0:
            obs, _ = env.reset(seed=run.seed + index // HORIZON)
        actions = dict(zip(AGENTS, values))
        next_obs, rewards, _, done, _ = env.step(actions)
        replay.add(index + 1, obs, actions, rewards, next_obs, done)
        obs = next_obs
    environment = (perf_counter() - begun) / len(controls)

    inputs = {agent: obs[agent][None] for agent in AGENTS}
    begun = perf_counter()
    for _ in range(500):
        learner.act_continuous_batch(inputs, explore=True)
    inference = (perf_counter() - begun) / 500

    for _ in range(16):
        learner.update_batch(*replay.sample(replay.size, run.profile.online_batch, rng, run.device), tensor_losses=True)
    if run.device.type == "cuda":
        torch.cuda.synchronize(run.device)
    begun = perf_counter()
    for _ in range(160):
        losses = learner.update_batch(*replay.sample(replay.size, run.profile.online_batch, rng, run.device), tensor_losses=True)
        sum(loss["critic_loss"] for loss in losses.values())
    if run.device.type == "cuda":
        torch.cuda.synchronize(run.device)
    update = (perf_counter() - begun) / 160

    profile = run.profile
    interval = profile.update_interval
    updates = profile.online_steps // interval - (max(profile.online_batch, profile.online_warmup) - 1) // interval
    seconds = profile.online_steps * environment + (profile.online_steps - profile.online_warmup) * inference + updates * update
    return (run.device.type, torch.get_num_threads(), scenario, method, round(environment * 1e3, 4),
            round(inference * 1e3, 4), round(update * 1e3, 4), round(seconds / 60, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    devices = ("cpu", "cuda") if args.device == "both" else (args.device,)
    root = Path(__file__).resolve().parents[1]
    csv_out = csv.writer(sys.stdout, lineterminator="\n")
    csv_out.writerow(("device", "cpu_threads", "scenario", "method", "env_plus_replay_ms",
                      "exploratory_inference_ms", "update_ms", "estimated_minutes"))
    for scenario in SCENARIOS:
        for method in ONLINE:
            for device in devices:
                run = make_run(root, "research", args.seed, device)
                csv_out.writerow(measure(run, scenario, method))
                sys.stdout.flush()


if __name__ == "__main__":
    main()
