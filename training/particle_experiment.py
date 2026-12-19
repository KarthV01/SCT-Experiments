"""Offline particle benchmark, frozen paired evaluation, and ablation tables."""

from collections import deque
from itertools import product

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from environments.particles import AGENTS, HORIZON, PREDATORS, PREY, SCENARIOS
from policies.madt import MADT
from policies.offline_baselines import BehaviorCloning, MABCQ, OMAR
from policies.rmadt import RMADT
from policies.sct import SCT
from .experiment import atomic_write, optimize, seed_everything
from .particle_data import ParticleDataset, QUALITIES, load_online, make_particles, observation_dims


TRANSFORMERS = ("SCT", "MADT", "RMADT")
METHODS = (*TRANSFORMERS, "BC", "MA-BCQ", "OMAR")
OPPONENTS = {"MATD3": 1.0, "MADDPG": None, "Random": 0.0, "Still": None, "Blend": 0.5}
SWEEP = {"Blend 30%": 0.3, "Blend 70%": 0.7}
RETURN_SCALE = 100.0
ZERO_TOLERANCE = 1e-3


def _checkpoint(run, scenario, quality, method):
    return run.path / scenario / "offline" / quality / f"{method}.pt"


def _model(run, scenario, quality, method):
    p = run.profile
    dims = observation_dims(make_particles(scenario))[:-1]
    width = sum(dims)
    settings = dict(context_length=p.context, hidden_dim=p.hidden, layers=p.layers, heads=1)
    if method == "SCT":
        model = SCT(width + 1, 6, 2, **settings)
    elif method == "MADT":
        model = MADT((width + 1,), (6,), **settings)
    elif method == "RMADT":
        model = RMADT((width + 1,), (6,), 2, **settings)
    elif method == "BC":
        model = BehaviorCloning(width, p.context, p.hidden)
    elif method == "MA-BCQ":
        model = MABCQ(dims, p.hidden)
    elif method == "OMAR":
        model = OMAR(dims, p.hidden, {"random": 0.5, "medium": 0.7, "expert": 0.9}[quality])
    else:
        raise ValueError(f"Unknown offline method {method!r}.")
    return model.to(run.device)


def fit_particle_dataset(run, scenario, quality, dataset, *, report=print):
    p = run.profile
    target_path = run.path / scenario / "offline" / quality / "return_target.csv"
    target = float(np.quantile(dataset.returns_to_go[:, 0], 0.9))
    atomic_write(target_path, lambda file: pd.DataFrame({"return_target": [target]}).to_csv(file, index=False))
    records = []
    for index, method in enumerate(METHODS):
        seed = run.seed + 1_000_000 + 1_000 * SCENARIOS.index(scenario) + 100 * QUALITIES.index(quality) + index
        seed_everything(seed)
        rng = np.random.default_rng(seed)
        model = _model(run, scenario, quality, method)

        def objective():
            if method in ("MA-BCQ", "OMAR"):
                return model.loss(*dataset.transitions(rng, p.batch, run.device))
            length = min(p.context, int(rng.integers(1, HORIZON + 1)))
            obs, actions, returns = dataset.windows(rng, p.batch, length, run.device)
            predators = actions[..., :3, :].flatten(-2)
            prey = actions[..., 3, :]
            if method == "BC":
                return F.mse_loss(model(obs), predators[:, -1])
            obs = torch.cat((obs, returns.unsqueeze(-1) / RETURN_SCALE), dim=-1)
            if method == "SCT":
                return model.compute_loss(model(obs), (predators, prey))
            inputs = {"observations": (obs,), "actions": (predators,)}
            targets = (predators,) if method == "MADT" else ((predators,), prey)
            return model.compute_loss(model(inputs), targets)

        if method in TRANSFORMERS:
            steps = p.steps_per_epoch * (p.random_epochs if quality == "random" else 1)
        elif method == "BC":
            steps = p.steps_per_epoch * p.bc_epochs
        else:
            steps = p.baseline_updates
        report(f"{scenario} / {quality} / {method}")
        history = optimize(
            model, steps=steps, checkpoint=_checkpoint(run, scenario, quality, method), rng=rng,
            objective=objective, after_step=getattr(model, "update_targets", None), report=report,
        )
        records.append((scenario, quality, method, steps, history[-1][1]))
    return pd.DataFrame(records, columns=["environment", "dataset", "algorithm", "updates", "final_loss"])


class PredatorPolicy:
    def __init__(self, model, method, device, target, count, seed):
        self.model, self.method, self.device = model.eval(), method, device
        context = getattr(model, "context_length", getattr(model, "context", 1))
        self.obs = deque(maxlen=context)
        self.actions = deque(maxlen=context)
        self.tokens = deque(maxlen=context - 1)
        self.remaining = np.full((count, 1), target, dtype=np.float32)
        self.rng = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def act(self, obs):
        if self.method in TRANSFORMERS:
            obs = np.concatenate((obs, self.remaining / RETURN_SCALE), axis=-1)
        obs = torch.as_tensor(obs, device=self.device)
        belief = None
        if self.method == "SCT":
            tokens = [token for step in self.tokens for token in step]
            action, belief = self.model._predict(tokens, self.model.observation_embedding(obs))
            self.tokens.append(tuple(tokens[-3:]))
        elif self.method in ("MADT", "RMADT"):
            self.obs.append(obs)
            previous_steps = len(self.obs) - 1
            actions = [*list(self.actions)[-previous_steps:]] if previous_steps else []
            actions.append(obs.new_zeros((len(obs), 6)))
            inputs = {"observations": (torch.stack(tuple(self.obs), dim=1),), "actions": (torch.stack(actions, dim=1),)}
            output = self.model(inputs)
            if self.method == "RMADT":
                output, belief = output
                belief = belief[:, -1]
            action = output[0][:, -1]
            self.actions.append(action)
        elif self.method == "BC":
            self.obs.append(obs)
            action = self.model(torch.stack(tuple(self.obs), dim=1))
        elif self.method == "MA-BCQ":
            action = self.model(obs, generator=self.rng)
        else:
            action = self.model(obs)
        return action.cpu().numpy().reshape(-1, 3, 2), None if belief is None else belief.cpu().numpy()


def _online_actions(policy, agent, obs):
    actor = policy.agents[agent].actor
    with torch.no_grad():
        return actor(torch.as_tensor(obs, device=policy.device)).cpu().numpy()


def prediction_hit(belief, action):
    error = np.linalg.norm(belief - action, axis=-1)
    magnitude = np.linalg.norm(action, axis=-1)
    return np.where(magnitude == 0, error <= ZERO_TOLERANCE, error < 0.1 * magnitude)


def _rollout(scenario, seeds, opponent, probability, matd3, maddpg=None, predators=None, anchor=None):
    envs = [make_particles(scenario) for _ in seeds]
    observations = [env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)]
    prey_rngs = [np.random.default_rng(seed + 50_000) for seed in seeds]
    random_prey = np.array([rng.uniform(-1, 1, (HORIZON, 2)) for rng in prey_rngs], dtype=np.float32)
    coin = np.array([rng.random(HORIZON) for rng in prey_rngs])
    random_predators = np.array([
        np.random.default_rng(seed + 60_000).uniform(-1, 1, (HORIZON, 3, 2)) for seed in seeds
    ], dtype=np.float32)
    returns = np.zeros(len(seeds), dtype=np.float64)
    hits = np.zeros(len(seeds), dtype=np.float64)
    for step in range(HORIZON):
        by_agent = {agent: np.stack([obs[agent] for obs in observations]) for agent in AGENTS}
        if opponent == "Still":
            prey = np.zeros((len(seeds), 2), dtype=np.float32)
        elif opponent == "MADDPG":
            prey = _online_actions(maddpg, PREY, by_agent[PREY])
        else:
            prey = random_prey[:, step].copy()
            expert = coin[:, step] < probability
            if expert.any():
                prey[expert] = _online_actions(matd3, PREY, by_agent[PREY][expert])
        if predators is not None:
            actions, belief = predators.act(np.concatenate([by_agent[agent] for agent in PREDATORS], axis=1))
            if belief is not None:
                hits += prediction_hit(belief, prey)
        elif anchor == "expert":
            actions = np.stack([_online_actions(matd3, agent, by_agent[agent]) for agent in PREDATORS], axis=1)
        else:
            actions = random_predators[:, step]
        team_rewards = np.empty(len(seeds), dtype=np.float32)
        for index, env in enumerate(envs):
            joint = dict(zip(AGENTS, (*actions[index], prey[index])))
            obs, rewards, _, done, _ = env.step(joint, freeze_prey=opponent == "Still")
            if done != (step == HORIZON - 1):
                raise RuntimeError("Unexpected particle episode length.")
            observations[index] = obs
            team_rewards[index] = sum(rewards[agent] for agent in PREDATORS)
        returns += team_rewards
        if predators is not None:
            predators.remaining -= team_rewards[:, None]
    accuracy = hits / HORIZON if predators is not None and predators.method in ("RMADT", "SCT") else np.nan
    return pd.DataFrame({"seed": seeds, "raw_return": returns, "accuracy": accuracy})


def _load_fitted(run, scenario, quality, method):
    model = _model(run, scenario, quality, method)
    state = torch.load(_checkpoint(run, scenario, quality, method), map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval()


def evaluate_particles(run, scenario, *, report=print):
    seeds = list(range(run.seed + 400_000, run.seed + 400_000 + run.profile.evaluation_runs))
    path = run.path / scenario / "evaluation"
    matd3, maddpg = (load_online(run, scenario, method) for method in ("MATD3", "MADDPG"))
    anchors_path = path / "normalization.csv"
    if anchors_path.exists():
        anchors = pd.read_csv(anchors_path).iloc[0].to_dict()
    else:
        anchors = {name: _rollout(scenario, seeds, "MATD3", 1.0, matd3, anchor=name).raw_return.mean()
                   for name in ("random", "expert")}
        atomic_write(anchors_path, lambda file: pd.DataFrame([anchors]).to_csv(file, index=False))
    scale = anchors["expert"] - anchors["random"]
    if scale <= 1e-9:
        report(f"{scenario}: expert anchor did not exceed random; normalized scores are undefined.")
    records = []
    for quality, method in product(QUALITIES, METHODS):
        target_path = path.parent / "offline" / quality / "return_target.csv"
        target = float(pd.read_csv(target_path).return_target.iloc[0])
        opponents = {**OPPONENTS, **SWEEP} if method in TRANSFORMERS else OPPONENTS
        for opponent, probability in opponents.items():
            score_path = path / quality / method / f"{opponent}.csv"
            if score_path.exists():
                scores = pd.read_csv(score_path)
            else:
                model = _load_fitted(run, scenario, quality, method)
                policy = PredatorPolicy(model, method, run.device, target, len(seeds), seeds[0])
                scores = _rollout(scenario, seeds, opponent, probability, matd3, maddpg, policy)
                atomic_write(score_path, lambda file: scores.to_csv(file, index=False))
            scores["normalized_return"] = 100 * (scores.raw_return - anchors["random"]) / scale if scale > 1e-9 else np.nan
            records.append(scores.assign(environment=scenario, dataset=quality, algorithm=method,
                                         opponent=opponent,
                                         blend_probability=np.nan if probability is None else probability))
        report(f"{scenario} / {quality} / {method} · {len(opponents)} prey policies × {len(seeds)} seeds")
    full = pd.concat(records, ignore_index=True)
    atomic_write(path / "per_seed.csv", lambda file: full.to_csv(file, index=False))
    return full, anchors


def benchmark_summary(records):
    return records.groupby(["environment", "dataset", "algorithm", "opponent"], sort=False).agg(
        runs=("seed", "count"), raw_mean=("raw_return", "mean"), raw_std=("raw_return", "std"),
        normalized_mean=("normalized_return", "mean"), normalized_std=("normalized_return", "std"),
        prediction_accuracy=("accuracy", "mean"),
    ).reset_index()


def read_ablation(run):
    parts = []
    for scenario in SCENARIOS:
        path = run.path / scenario / "evaluation" / "per_seed.csv"
        if not path.exists():
            raise FileNotFoundError(f"Run notebook 02 with profile {run.name} and seed {run.seed} first: {path}")
        parts.append(pd.read_csv(path))
    full = pd.concat(parts, ignore_index=True)
    full = full.loc[full.algorithm.isin(TRANSFORMERS) & full.opponent.isin(OPPONENTS)].copy()
    summary = benchmark_summary(full)
    if len(summary) != len(SCENARIOS) * len(QUALITIES) * len(TRANSFORMERS) * len(OPPONENTS) or not summary.runs.eq(run.profile.evaluation_runs).all():
        raise ValueError("Particle results are incomplete or use a different evaluation profile.")
    index = ["environment", "dataset", "opponent", "seed"]
    raw = full.pivot(index=index, columns="algorithm", values="raw_return")
    normalized = full.pivot(index=index, columns="algorithm", values="normalized_return")
    gaps = raw.assign(sct_minus_madt=raw.SCT - raw.MADT, sct_minus_rmadt=raw.SCT - raw.RMADT)
    gaps["normalized_sct_minus_madt"] = normalized.SCT - normalized.MADT
    gaps["normalized_sct_minus_rmadt"] = normalized.SCT - normalized.RMADT
    paired = gaps.iloc[:, -4:].groupby(level=index[:-1], sort=False).agg(["mean", "std"])
    paired.columns = [f"{estimate}_{statistic}" for estimate, statistic in paired.columns]
    output = run.path / "ablation"
    atomic_write(output / "summary.csv", lambda file: summary.to_csv(file, index=False))
    atomic_write(output / "paired_differences.csv", lambda file: paired.to_csv(file))
    return summary, paired.reset_index()
