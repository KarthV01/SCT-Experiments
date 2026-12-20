"""Resumable online training and frozen MATD3 dataset collection."""

from time import perf_counter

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


def make_particles(scenario, *, research=False):
    return FACTORIES[scenario](Particles, research=research)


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
    agent = ONLINE[method](make_particles(scenario, research=run.name == "research"),
                           batch_size=run.profile.online_batch, device=device)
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


def _validation_scores(scenario, policy, seeds, probe=None, *, benchmark_role="predators"):
    """Profile-compatible batch rollouts with one fixed seed per episode."""
    environments = [make_particles(scenario, research=True) for _ in seeds]
    observations = [env.reset(seed=seed)[0] for env, seed in zip(environments, seeds)]
    returns = np.zeros((len(seeds), 2))
    for _ in range(HORIZON):
        inputs = {agent: np.stack([obs[agent] for obs in observations]) for agent in AGENTS}
        actions = policy.act_continuous_batch(inputs)
        if probe is not None and benchmark_role == "predators":
            actions[:, -1:] = probe.act_continuous_batch({PREY: inputs[PREY]})
        if probe is not None and benchmark_role == "prey":
            actions[:, :-1] = probe.act_continuous_batch({agent: inputs[agent] for agent in PREDATORS})
        for index, env in enumerate(environments):
            observations[index], rewards, _, _, _ = env.step(dict(zip(AGENTS, actions[index])))
            returns[index, 0] += sum(rewards[agent] for agent in PREDATORS)
            returns[index, 1] += rewards[PREY]
    return returns


def _publish_research_checkpoints(run, scenario, method, curve, probe, report):
    """Select stages on validation, then verify differences on new matched seeds."""
    late = curve[curve.step >= run.profile.online_steps / 2]
    expert_index = late.validation_probe_return.idxmax()
    expert_step = int(curve.loc[expert_index, "step"])
    stages = {"expert": expert_step}
    if method == "MATD3":
        intermediate = curve[curve.step.between(1, expert_step - 1)]
        midpoint = (curve.validation_probe_return.iloc[0] + curve.loc[expert_index, "validation_probe_return"]) / 2
        medium_index = (intermediate.validation_probe_return - midpoint).abs().idxmin()
        stages = {"random": 0, "medium": int(curve.loc[medium_index, "step"]), **stages}

    verification_seeds = range(run.seed + 120_000, run.seed + 120_064)
    root = _online_checkpoint(run, scenario, method, "expert").parent
    records = []
    role = "predators" if method == "MATD3" else "prey"
    for stage, step in stages.items():
        selected = load_online(run, scenario, method, stage=f"candidate-{step:07d}")
        scores = _validation_scores(scenario, selected, verification_seeds, probe, benchmark_role=role)
        records.extend((stage, step, seed, *reward) for seed, reward in zip(verification_seeds, scores))
        atomic_write(_online_checkpoint(run, scenario, method, stage), selected.save)
    rows = pd.DataFrame(records, columns=["stage", "step", "seed", "predator_return", "prey_return"])
    if method == "MATD3":
        scores = rows.pivot(index="seed", columns="stage", values="predator_return")
        rng = np.random.default_rng(run.seed + 130_000)
        indices = rng.integers(len(scores), size=(5_000, len(scores)))
        checks = []
        for later, earlier in (("medium", "random"), ("expert", "medium"), ("expert", "random")):
            gaps = (scores[later] - scores[earlier]).to_numpy()
            low, high = np.quantile(gaps[indices].mean(axis=1), (0.025, 0.975))
            checks.append((later, earlier, gaps.mean(), low, high, bool(low > 5.0)))
            report(f"{scenario} MATD3 {later} vs {earlier}: paired return gap {gaps.mean():+.2f} "
                   f"(95% bootstrap CI {low:+.2f} to {high:+.2f}); verified improvement above 5 points: {low > 5}")
        gaps = pd.DataFrame(checks, columns=["stage", "baseline", "mean_gap", "ci_low", "ci_high", "verified"])
        atomic_write(root / f"{method}-stage-gaps.csv", lambda path: gaps.to_csv(path, index=False))
    atomic_write(root / f"{method}-stage-validation.csv", lambda path: rows.to_csv(path, index=False))


def train_online_particles(run, scenario, method, *, report=print):
    p = run.profile
    seed = run.seed + (5_000 if method == "MADDPG" else 0)
    research = run.name == "research"
    env = make_particles(scenario, research=research)
    learner = ONLINE[method](env, seed=seed, batch_size=p.online_batch, device=run.device)
    progress_path = _online_checkpoint(run, scenario, method, "resume")
    expert_path = _online_checkpoint(run, scenario, method, "expert")
    curve_path = expert_path.with_suffix(".csv")
    completion_path = expert_path.with_name(f"{method}-stage-validation.csv") if research else curve_path
    if expert_path.exists() and curve_path.exists() and completion_path.exists():
        return pd.read_csv(curve_path)
    replay = Replay(p.replay_size, observation_dims(env))
    rng = np.random.default_rng(seed)
    first_step = 0
    rolling = []
    repeated = range(seed + 100_000, seed + 100_016)
    selection_seeds = range(run.seed + 110_000, run.seed + 110_032)
    role = "predators" if method == "MATD3" else "prey"
    probe = ONLINE[method](env, seed=seed + 140_000, batch_size=p.online_batch) if research else None
    columns = ["step", "validation_return", "training_return"]
    if research:
        columns += ["validation_prey_return", "training_prey_return", "validation_probe_return",
                    "critic_loss", "actor_loss", "steps_per_second", "eta_seconds"]

    def validation_row(step, training_returns, loss_sums, loss_counts, rate):
        self_play = _validation_scores(scenario, learner, repeated).mean(axis=0)
        probe_scores = _validation_scores(scenario, learner, selection_seeds, probe, benchmark_role=role).mean(axis=0)
        mean_losses = loss_sums.cpu().numpy() / np.maximum(1, loss_counts)
        if not np.isfinite(mean_losses).all():
            raise FloatingPointError(f"{scenario} {method} has non-finite training loss at step {step}.")
        validation = probe_scores[0 if method == "MATD3" else 1]
        return (step, float(self_play[0]), training_returns[0], float(self_play[1]), training_returns[1],
                float(validation), float(mean_losses[0]) if loss_counts[0] else None,
                float(mean_losses[1]) if loss_counts[1] else None, rate, (p.online_steps - step) / rate if rate else None)

    loss_sums = torch.zeros(2, device=run.device)
    loss_counts = np.zeros(2, dtype=np.int64)
    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=True)
        learner.load_state_dict(state["learner"])
        first_step, curve, rolling = state["step"], state["curve"], state["rolling"]
        rng.bit_generator.state = state["rng"]
        for name, values in state["replay"].items():
            replay.columns[name][:len(values)] = values.numpy()
    else:
        if research:
            atomic_write(_online_checkpoint(run, scenario, method, "candidate-0000000"), learner.save)
            curve = [validation_row(0, (None, None), loss_sums, loss_counts, None)]
        else:
            curve = [(0, _validation(make_particles(scenario), learner, seed + 100_000), None)]
        if method == "MATD3" and not research:
            atomic_write(_online_checkpoint(run, scenario, method, "random"), learner.save)

    medium_step = p.online_steps // (2 * HORIZON) * HORIZON
    interval = max(HORIZON, (p.online_steps // 20 // HORIZON) * HORIZON)
    last_report, last_step = perf_counter(), first_step
    rolling_prey = []
    for episode_start in range(first_step, p.online_steps, HORIZON):
        episode_seed = seed + episode_start // HORIZON
        obs, _ = env.reset(seed=episode_seed)
        random_policy = Random({agent: env.action_space(agent) for agent in AGENTS}, seed=episode_seed)
        episode_return = 0.0
        prey_return = 0.0
        for index in range(HORIZON):
            step = episode_start + index + 1
            if step <= p.online_warmup:
                actions = random_policy.act(obs)
            elif research:
                action = learner.act_continuous_batch({agent: obs[agent][None] for agent in AGENTS}, explore=True)[0]
                actions = dict(zip(AGENTS, action))
            else:
                actions = learner.act(obs)
            next_obs, rewards, _, done, _ = env.step(actions)
            replay.add(step, obs, actions, rewards, next_obs, done)
            episode_return += sum(rewards[agent] for agent in PREDATORS)
            prey_return += rewards[PREY]
            obs = next_obs
            if step >= max(p.online_batch, p.online_warmup) and step % p.update_interval == 0:
                losses = learner.update_batch(*replay.sample(step, p.online_batch, rng, run.device), tensor_losses=research)
                if research:
                    for index, key in enumerate(("critic_loss", "actor_loss")):
                        if key in losses[PREY]:
                            loss_sums[index] += sum(loss[key] for loss in losses.values())
                            loss_counts[index] += len(losses)
        rolling.append(episode_return)
        rolling_prey.append(prey_return)
        if method == "MATD3" and step == medium_step and not research:
            atomic_write(_online_checkpoint(run, scenario, method, "medium"), learner.save)
        if step % interval == 0 or step == p.online_steps:
            rate = (step - last_step) / (perf_counter() - last_report)
            if research:
                row = validation_row(step, (float(np.mean(rolling)), float(np.mean(rolling_prey))),
                                     loss_sums, loss_counts, rate)
                curve.append(row)
                loss_sums.zero_()
                loss_counts.fill(0)
                atomic_write(_online_checkpoint(run, scenario, method, f"candidate-{step:07d}"), learner.save)
                atomic_write(curve_path, lambda path: pd.DataFrame(curve, columns=columns).to_csv(path, index=False))
                report(f"{scenario} {method} {step:,}/{p.online_steps:,}: training return {row[2]:.2f}, "
                       f"validation return {row[1]:.2f}, fixed-probe {row[5]:.2f}, "
                       f"critic/actor loss {row[6]}/{row[7]}, {rate:.0f} steps/s, ETA {row[9] / 60:.1f} min")
            else:
                validation = _validation(make_particles(scenario), learner, seed + 100_000)
                curve.append((step, validation, float(np.mean(rolling))))
                report(f"{scenario} {method} {step:,}/{p.online_steps:,} · validation return {validation:.2f}")
            rolling.clear()
            rolling_prey.clear()
            atomic_write(progress_path, lambda path: torch.save({
                "learner": learner.state_dict(), "step": step, "curve": curve, "rolling": rolling,
                "rng": rng.bit_generator.state,
                "replay": {name: torch.from_numpy(values[:min(step, replay.size)]) for name, values in replay.columns.items()},
            }, path))
            last_report, last_step = perf_counter(), step

    curve = pd.DataFrame(curve, columns=columns)
    if research:
        atomic_write(_online_checkpoint(run, scenario, method, "final"), learner.save)
        _publish_research_checkpoints(run, scenario, method, curve, probe, report)
    else:
        atomic_write(expert_path, learner.save)
    atomic_write(curve_path, lambda path: curve.to_csv(path, index=False))
    return curve


def collect_particle_dataset(run, scenario, quality, *, report=print):
    research = run.name == "research"
    env = make_particles(scenario, research=research)
    dims = observation_dims(env)
    training_policy = load_online(run, scenario, "MATD3", quality)
    root = run.path / scenario / "datasets" / quality
    if run.profile.transitions % HORIZON:
        raise ValueError("The dataset budget must contain whole episodes.")
    episodes = run.profile.transitions // HORIZON
    begun = perf_counter()
    collected = 0
    for start in range(0, episodes, 500):
        shard = root / f"episodes-{start:06d}.npz"
        if shard.exists():
            continue
        count = min(500, episodes - start)
        observations = np.empty((count, HORIZON + 1, sum(dims)), dtype=np.float32)
        actions = np.empty((count, HORIZON, len(AGENTS), 2), dtype=np.float32)
        rewards = np.empty((count, HORIZON, len(AGENTS)), dtype=np.float32)
        seeds = np.arange(run.seed + 200_000 + start, run.seed + 200_000 + start + count, dtype=np.int64)
        batch = 64 if research else 1
        for first in range(0, count, batch):
            selected = seeds[first:first + batch]
            environments = [make_particles(scenario, research=research) for _ in selected]
            obs = [instance.reset(seed=int(seed))[0] for instance, seed in zip(environments, selected)]
            observations[first:first + len(obs), 0] = [np.concatenate([row[agent] for agent in AGENTS]) for row in obs]
            for step in range(HORIZON):
                if research:
                    inputs = {agent: np.stack([row[agent] for row in obs]) for agent in AGENTS}
                    joint_actions = training_policy.act_continuous_batch(inputs)
                else:
                    action = training_policy.act(obs[0], explore=False)
                    joint_actions = [[action[agent] for agent in AGENTS]]
                for index, instance in enumerate(environments):
                    joint_action = dict(zip(AGENTS, joint_actions[index]))
                    obs[index], reward, _, truncated, _ = instance.step(joint_action)
                    if truncated != (step == HORIZON - 1):
                        raise RuntimeError("Unexpected particle trajectory length.")
                    observations[first + index, step + 1] = np.concatenate([obs[index][agent] for agent in AGENTS])
                    actions[first + index, step] = joint_actions[index]
                    rewards[first + index, step] = [reward[agent] for agent in AGENTS]
        save_arrays(shard, observations=observations, actions=actions, rewards=rewards, seeds=seeds)
        collected += count * HORIZON
        rate = collected / (perf_counter() - begun)
        remaining = run.profile.transitions - (start + count) * HORIZON
        report(f"{scenario} {quality}: {(start + count) * HORIZON:,}/{run.profile.transitions:,} "
               f"transitions, {rate:.0f}/s, ETA {remaining / rate / 60:.1f} min")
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
        self.dims = observation_dims(make_particles(scenario))
        episodes = transitions // HORIZON
        if (self.actions.shape != (episodes, HORIZON, len(AGENTS), 2)
                or self.observations.shape != (episodes, HORIZON + 1, sum(self.dims))
                or self.rewards.shape != (episodes, HORIZON, len(AGENTS))):
            raise ValueError(f"Dataset {path} has incompatible transition shapes.")
        if any(not np.isfinite(column).all() for column in (self.actions, self.observations, self.rewards)):
            raise ValueError(f"Dataset {path} contains non-finite values.")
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
