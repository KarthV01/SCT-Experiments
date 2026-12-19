"""Resumable online training and frozen MATD3 dataset collection."""

import numpy as np
import pandas as pd
import torch

from environments import simple_tag, simple_world
from environments.particles import AGENTS, HORIZON, PREDATORS, PREY, Particles
from policies.maddpg import MADDPG
from policies.matd3 import MATD3
from policies.scripted import Random
from .experiment import atomic_write, save_arrays


ONLINE = {"MATD3": MATD3, "MADDPG": MADDPG}
QUALITIES = ("random", "medium", "expert")
FACTORIES = {"simple_tag": simple_tag.make_env, "simple_world": simple_world.make_env}


def make_particles(scenario):
    return FACTORIES[scenario](Particles)


def observation_dims(env):
    return tuple(env.observation_space(agent).shape[0] for agent in AGENTS)


class Replay:
    def __init__(self, size, dims):
        self.columns = {
            "obs": np.zeros((size, sum(dims)), dtype=np.float32),
            "next_obs": np.zeros((size, sum(dims)), dtype=np.float32),
            "actions": np.zeros((size, len(AGENTS), 2), dtype=np.float32),
            "rewards": np.zeros((size, len(AGENTS)), dtype=np.float32),
            "done": np.zeros((size, 1), dtype=bool),
        }
        self.size, self.dims = size, dims

    def add(self, step, observations, actions, rewards, next_observations, done):
        idx = (step - 1) % self.size
        self.columns["obs"][idx] = np.concatenate([observations[a] for a in AGENTS])
        self.columns["next_obs"][idx] = np.concatenate([next_observations[a] for a in AGENTS])
        self.columns["actions"][idx] = [actions[a] for a in AGENTS]
        self.columns["rewards"][idx] = [rewards[a] for a in AGENTS]
        self.columns["done"][idx] = done

    def sample(self, step, batch, rng, device):
        indices = rng.integers(min(step, self.size), size=batch)
        columns = {name: torch.as_tensor(values[indices], device=device) for name, values in self.columns.items()}
        obs = dict(zip(AGENTS, columns["obs"].split(self.dims, dim=-1)))
        next_obs = dict(zip(AGENTS, columns["next_obs"].split(self.dims, dim=-1)))
        return obs, list(columns["actions"].unbind(1)), dict(zip(AGENTS, columns["rewards"].split(1, dim=1))), next_obs, columns["done"]


def _online_checkpoint(run, scenario, method, stage):
    return run.path / scenario / "online" / f"{method}-{stage}.pt"


def load_online(run, scenario, method, stage="expert", *, device="cpu"):
    agent = ONLINE[method](make_particles(scenario), batch_size=run.profile.online_batch, device=device)
    return agent.load(_online_checkpoint(run, scenario, method, stage))


def _validation(env, policy, seed):
    totals = []
    for index in range(8):
        obs, _ = env.reset(seed=seed + index)
        total = 0.0
        for _ in range(HORIZON):
            obs, rewards, _, _, _ = env.step(policy.act(obs, explore=False))
            total += sum(rewards[agent] for agent in PREDATORS)
        totals.append(total)
    return float(np.mean(totals))


def train_online_particles(run, scenario, method, *, report=print):
    p = run.profile
    seed = run.seed + (5_000 if method == "MADDPG" else 0)
    env = make_particles(scenario)
    learner = ONLINE[method](env, seed=seed, batch_size=p.online_batch, device=run.device)
    progress_path = _online_checkpoint(run, scenario, method, "resume")
    expert_path = _online_checkpoint(run, scenario, method, "expert")
    curve_path = expert_path.with_suffix(".csv")
    if expert_path.exists() and curve_path.exists():
        return pd.read_csv(curve_path)
    replay = Replay(p.replay_size, observation_dims(env))
    rng = np.random.default_rng(seed)
    first_step = 0
    rolling = []
    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=True)
        learner.load_state_dict(state["learner"])
        first_step, curve, rolling = state["step"], state["curve"], state["rolling"]
        rng.bit_generator.state = state["rng"]
        for name, values in state["replay"].items():
            replay.columns[name][:len(values)] = values.numpy()
    else:
        if method == "MATD3":
            atomic_write(_online_checkpoint(run, scenario, method, "random"), learner.save)
        curve = [(0, _validation(make_particles(scenario), learner, seed + 100_000), None)]

    medium_step = p.online_steps // (2 * HORIZON) * HORIZON
    interval = max(HORIZON, (p.online_steps // 20 // HORIZON) * HORIZON)
    for episode_start in range(first_step, p.online_steps, HORIZON):
        episode_seed = seed + episode_start // HORIZON
        obs, _ = env.reset(seed=episode_seed)
        random_policy = Random({agent: env.action_space(agent) for agent in AGENTS}, seed=episode_seed)
        episode_return = 0.0
        for index in range(HORIZON):
            step = episode_start + index + 1
            actions = random_policy.act(obs) if step <= p.online_warmup else learner.act(obs)
            next_obs, rewards, _, done, _ = env.step(actions)
            replay.add(step, obs, actions, rewards, next_obs, done)
            episode_return += sum(rewards[agent] for agent in PREDATORS)
            obs = next_obs
            if step >= max(p.online_batch, p.online_warmup) and step % p.update_interval == 0:
                learner.update_batch(*replay.sample(step, p.online_batch, rng, run.device))
        rolling.append(episode_return)
        if method == "MATD3" and step == medium_step:
            atomic_write(_online_checkpoint(run, scenario, method, "medium"), learner.save)
        if step % interval == 0 or step == p.online_steps:
            validation = _validation(make_particles(scenario), learner, seed + 100_000)
            curve.append((step, validation, float(np.mean(rolling))))
            rolling.clear()
            atomic_write(progress_path, lambda path: torch.save({
                "learner": learner.state_dict(), "step": step, "curve": curve, "rolling": rolling,
                "rng": rng.bit_generator.state,
                "replay": {name: torch.from_numpy(values[:min(step, replay.size)]) for name, values in replay.columns.items()},
            }, path))
            report(f"{scenario} {method} {step:,}/{p.online_steps:,} · validation return {validation:.2f}")

    curve = pd.DataFrame(curve, columns=["step", "validation_return", "training_return"])
    atomic_write(expert_path, learner.save)
    atomic_write(curve_path, lambda path: curve.to_csv(path, index=False))
    return curve


def collect_particle_dataset(run, scenario, quality, *, report=print):
    env = make_particles(scenario)
    dims = observation_dims(env)
    training_policy = load_online(run, scenario, "MATD3", quality)
    root = run.path / scenario / "datasets" / quality
    episodes = run.profile.transitions // HORIZON
    for start in range(0, episodes, 500):
        shard = root / f"episodes-{start:06d}.npz"
        if shard.exists():
            continue
        count = min(500, episodes - start)
        observations = np.empty((count, HORIZON + 1, sum(dims)), dtype=np.float32)
        actions = np.empty((count, HORIZON, len(AGENTS), 2), dtype=np.float32)
        rewards = np.empty((count, HORIZON, len(AGENTS)), dtype=np.float32)
        for index in range(count):
            obs, _ = env.reset(seed=run.seed + 200_000 + start + index)
            observations[index, 0] = np.concatenate(list(obs.values()))
            for step in range(HORIZON):
                joint_action = training_policy.act(obs, explore=False)
                obs, reward, _, _, _ = env.step(joint_action)
                observations[index, step + 1] = np.concatenate(list(obs.values()))
                actions[index, step] = list(joint_action.values())
                rewards[index, step] = list(reward.values())
        save_arrays(shard, observations=observations, actions=actions, rewards=rewards)
        report(f"{scenario} {quality} · {(start + count) * HORIZON:,}/{run.profile.transitions:,} transitions")
    return root


class ParticleDataset:
    def __init__(self, path, scenario, transitions):
        shards = sorted(path.glob("episodes-*.npz"))
        if not shards:
            raise FileNotFoundError(f"Collect trajectories into {path} first.")
        columns = {name: [] for name in ("observations", "actions", "rewards")}
        for shard in shards:
            with np.load(shard, allow_pickle=False) as file:
                for name in columns:
                    columns[name].append(file[name])
        self.observations, self.actions, self.rewards = (np.concatenate(parts) for parts in columns.values())
        if self.actions.shape[:2] != (transitions // HORIZON, HORIZON):
            raise ValueError(f"Dataset {path} has the wrong transition count.")
        self.dims = observation_dims(make_particles(scenario))
        self.predator_width = sum(self.dims[:-1])
        self.returns_to_go = self.rewards[..., :len(PREDATORS)].sum(axis=-1)[:, ::-1].cumsum(axis=1)[:, ::-1].copy()

    def windows(self, rng, batch, length, device):
        episodes = rng.integers(len(self.actions), size=batch)
        starts = rng.integers(HORIZON - length + 1, size=batch)
        times = starts[:, None] + np.arange(length)
        idx = (episodes[:, None], times)
        obs = torch.as_tensor(self.observations[idx][..., :self.predator_width], device=device)
        act = torch.as_tensor(self.actions[idx], device=device)
        returns = torch.as_tensor(self.returns_to_go[idx], device=device)
        return obs, act, returns

    def transitions(self, rng, batch, device):
        episodes = rng.integers(len(self.actions), size=batch)
        steps = rng.integers(HORIZON, size=batch)
        return tuple(torch.as_tensor(array, device=device) for array in (
            self.observations[episodes, steps, :self.predator_width],
            self.actions[episodes, steps, :len(PREDATORS)],
            self.rewards[episodes, steps, :len(PREDATORS)].sum(axis=1, keepdims=True),
            self.observations[episodes, steps + 1, :self.predator_width],
            (steps == HORIZON - 1)[:, None],
        ))
