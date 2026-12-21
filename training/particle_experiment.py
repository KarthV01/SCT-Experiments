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
from policies.particle_sct import ParticleSCT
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
    research = run.name == "research"
    dims = observation_dims(make_particles(scenario, research=research))[:-1]
    width = sum(dims)
    settings = dict(context_length=p.context, hidden_dim=p.hidden, layers=p.layers, heads=getattr(p, "heads", 1))
    observation_dims_with_return = tuple(dim + 1 for dim in dims) if research else (width + 1,)
    action_dims = (2,) * len(PREDATORS) if research else (6,)
    if method == "SCT":
        if research:
            model = ParticleSCT(observation_dims_with_return, action_dims, 2, **settings)
        else:
            model = SCT(width + 1, 6, 2, **settings)
    elif method == "MADT":
        if research:
            settings["dropout"] = 0.0
        model = MADT(observation_dims_with_return, action_dims, **settings)
    elif method == "RMADT":
        if research:
            settings["dropout"] = 0.0
        model = RMADT(observation_dims_with_return, action_dims, 2, **settings)
    elif method == "BC":
        model = BehaviorCloning(width, p.context, p.hidden)
    elif method == "MA-BCQ":
        model = MABCQ(dims, p.hidden)
    elif method == "OMAR":
        model = OMAR(dims, p.hidden, {"random": 0.5, "medium": 0.7, "expert": 0.9}[quality])
    else:
        raise ValueError(f"Unknown offline method {method!r}.")
    return model.to(run.device)


def _steps(profile, quality, method):
    if method in TRANSFORMERS:
        epochs = profile.random_epochs if quality == "random" else profile.trained_epochs
        return profile.steps_per_epoch * epochs
    if method == "BC":
        return profile.steps_per_epoch * profile.bc_epochs
    return profile.baseline_updates


def _condition(obs, returns, dims):
    return tuple(torch.cat((value, returns / RETURN_SCALE), dim=-1) for value in obs.split(dims, dim=-1))


def _objective(run, dataset, model, method, rng):
    p = run.profile
    if method in ("MA-BCQ", "OMAR"):
        return model.loss(*dataset.transitions(rng, p.batch, run.device))
    research = run.name == "research"
    length = p.context if research and method != "BC" else min(p.context, int(rng.integers(1, HORIZON + 1)))
    obs, actions, returns = dataset.windows(rng, p.batch, length, run.device)
    predators = actions[..., :len(PREDATORS), :].flatten(-2)
    prey = actions[..., len(PREDATORS), :]
    if method == "BC":
        return F.mse_loss(model(obs), predators[:, -1])
    if research:
        local = _condition(obs, returns.unsqueeze(-1), dataset.dims[:-1])
        if method == "SCT":
            return model.compute_loss(model(local), (predators, prey))
        observations, actions = local, predators.split(model.action_dims, dim=-1)
    else:
        joint = torch.cat((obs, returns.unsqueeze(-1) / RETURN_SCALE), dim=-1)
        if method == "SCT":
            return model.compute_loss(model(joint), (predators, prey))
        observations, actions = (joint,), (predators,)
    inputs = {"observations": observations, "actions": actions}
    targets = actions if method == "MADT" else (actions, prey)
    return model.compute_loss(model(inputs), targets)


def fit_particle_dataset(run, scenario, quality, dataset, *, methods=METHODS, report=print):
    methods = tuple(methods)
    research = run.name == "research"
    target_path = run.path / scenario / "offline" / quality / "return_target.csv"
    target = float(np.quantile(dataset.returns_to_go[:, 0], 0.9))
    if not research or any(method in TRANSFORMERS for method in methods):
        atomic_write(target_path, lambda file: pd.DataFrame({"return_target": [target]}).to_csv(file, index=False))
    if research:
        validation_prey = load_online(run, scenario, "MATD3", quality)
        validation_seeds = list(range(run.seed + 300_000, run.seed + 300_016))
    records = []
    for method in methods:
        seed = run.seed + 1_000_000 + 1_000 * SCENARIOS.index(scenario) + 100 * QUALITIES.index(quality) + METHODS.index(method)
        seed_everything(seed)
        rng = np.random.default_rng(seed)
        model = _model(run, scenario, quality, method)

        def validate():
            policy = PredatorPolicy(model, method, run.device, target, len(validation_seeds), validation_seeds[0])
            scores = _rollout(scenario, validation_seeds, "MATD3", 1.0, validation_prey,
                              predators=policy, research=True)
            metrics = {"validation_return": float(scores.raw_return.mean())}
            if method in ("SCT", "RMADT"):
                metrics["validation_belief_mse"] = float(scores.belief_mse.mean())
            return metrics

        steps = _steps(run.profile, quality, method)
        options = dict(validate=validate, learning_rate=run.profile.learning_rate,
                       weight_decay=run.profile.weight_decay) if research else {}
        report(f"{scenario} / {quality} / {method}")
        history = optimize(
            model, steps=steps, checkpoint=_checkpoint(run, scenario, quality, method), rng=rng,
            objective=lambda: _objective(run, dataset, model, method, rng),
            after_step=getattr(model, "update_targets", None), report=report, **options,
        )
        training_path = _checkpoint(run, scenario, quality, method).with_suffix(".csv")
        curve = pd.DataFrame([{"step": row[0], "training_loss": row[1], **(row[2] if len(row) > 2 else {})}
                              for row in history])
        atomic_write(training_path, lambda file: curve.to_csv(file, index=False))
        records.append((scenario, quality, method, steps, history[-1][1], seed, str(run.device)))
    return pd.DataFrame(records, columns=["environment", "dataset", "algorithm", "updates", "final_loss", "training_seed",
                                         "training_device"])


class PredatorPolicy:
    def __init__(self, model, method, device, target, count, seed):
        self.model, self.method, self.device = model.eval(), method, device
        context = getattr(model, "context_length", getattr(model, "context", 1))
        self.obs = deque(maxlen=context)
        self.actions = deque(maxlen=context)
        self.tokens = deque(maxlen=context - 1)
        self.remaining = np.full((count, 1), target, dtype=np.float32)
        self.rng = torch.Generator(device=device).manual_seed(seed)

    @torch.inference_mode()
    def act(self, obs):
        obs = torch.as_tensor(obs, device=self.device)
        belief = None
        if isinstance(self.model, ParticleSCT):
            returns = torch.as_tensor(self.remaining, device=self.device)
            dims = tuple(dim - 1 for dim in self.model.observation_dims)
            local = _condition(obs, returns, dims)
            tokens = [token for step in self.tokens for token in step]
            action, belief = self.model.predict_step(tokens, local)
            self.tokens.append(tuple(tokens[-3:]))
        elif self.method == "SCT":
            returns = torch.as_tensor(self.remaining, device=self.device)
            obs = torch.cat((obs, returns / RETURN_SCALE), dim=-1)
            tokens = [token for step in self.tokens for token in step]
            action, belief = self.model._predict(tokens, self.model.observation_embedding(obs))
            self.tokens.append(tuple(tokens[-3:]))
        elif self.method in ("MADT", "RMADT"):
            returns = torch.as_tensor(self.remaining, device=self.device)
            dims = tuple(dim - 1 for dim in self.model.observation_dims)
            self.obs.append(_condition(obs, returns, dims))
            previous_steps = len(self.obs) - 1
            history = list(self.actions)[-previous_steps:] if previous_steps else []
            history.append(tuple(obs.new_zeros((len(obs), dim)) for dim in self.model.action_dims))
            inputs = {
                "observations": tuple(torch.stack(stream, dim=1) for stream in zip(*self.obs)),
                "actions": tuple(torch.stack(stream, dim=1) for stream in zip(*history)),
            }
            output = self.model(inputs)
            if self.method == "RMADT":
                output, belief = output
                belief = belief[:, -1]
            recent = tuple(stream[:, -1] for stream in output)
            self.actions.append(recent)
            action = torch.cat(recent, dim=-1)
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


@torch.inference_mode()
def _rollout(scenario, seeds, opponent, probability, matd3, maddpg=None, predators=None, anchor=None,
             *, research=False):
    envs = [make_particles(scenario, research=research) for _ in seeds]
    observations = [env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)]
    prey_rngs = [np.random.default_rng(seed + 50_000) for seed in seeds]
    random_prey = np.array([rng.uniform(-1, 1, (HORIZON, 2)) for rng in prey_rngs], dtype=np.float32)
    coin = np.array([rng.random(HORIZON) for rng in prey_rngs])
    random_predators = np.array([
        np.random.default_rng(seed + 60_000).uniform(-1, 1, (HORIZON, 3, 2)) for seed in seeds
    ], dtype=np.float32)
    returns = np.zeros(len(seeds), dtype=np.float64)
    hits = np.zeros(len(seeds), dtype=np.float64)
    squared_errors = np.zeros(len(seeds), dtype=np.float64)
    prey_sizes = np.zeros(len(seeds), dtype=np.float64)
    predator_sizes = np.zeros(len(seeds), dtype=np.float64)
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
                squared_errors += ((belief - prey) ** 2).mean(axis=-1)
        elif anchor == "expert":
            actions = np.stack([_online_actions(matd3, agent, by_agent[agent]) for agent in PREDATORS], axis=1)
        else:
            actions = random_predators[:, step]
        prey_sizes += np.linalg.norm(prey, axis=-1)
        predator_sizes += np.linalg.norm(actions, axis=-1).mean(axis=-1)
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
    predicts = predators is not None and predators.method in ("RMADT", "SCT")
    return pd.DataFrame({
        "seed": seeds, "raw_return": returns, "accuracy": hits / HORIZON if predicts else np.nan,
        "belief_mse": squared_errors / HORIZON if predicts else np.nan,
        "mean_prey_action_norm": prey_sizes / HORIZON,
        "mean_predator_action_norm": predator_sizes / HORIZON,
    })


def _load_fitted(run, scenario, quality, method):
    model = _model(run, scenario, quality, method)
    state = torch.load(_checkpoint(run, scenario, quality, method), map_location="cpu", weights_only=True)
    if state["step"] < _steps(run.profile, quality, method):
        raise ValueError(f"Incomplete offline training for {scenario} / {quality} / {method}.")
    model.load_state_dict(state["model"])
    return model.eval()


def evaluate_particles(run, scenario, *, qualities=QUALITIES, methods=METHODS, report=print):
    qualities, methods = tuple(qualities), tuple(methods)
    seeds = list(range(run.seed + 400_000, run.seed + 400_000 + run.profile.evaluation_runs))
    path = run.path / scenario / "evaluation"
    research = run.name == "research"
    matd3, maddpg = (load_online(run, scenario, method) for method in ("MATD3", "MADDPG"))
    online_paths = [path.parent / "online" / f"{method}-expert.pt" for method in ("MATD3", "MADDPG")]
    newest_online = max(checkpoint.stat().st_mtime_ns for checkpoint in online_paths)
    anchors_path = path / "normalization.csv"
    if anchors_path.exists() and (not research or anchors_path.stat().st_mtime_ns >= online_paths[0].stat().st_mtime_ns):
        anchors = pd.read_csv(anchors_path).iloc[0].to_dict()
    else:
        per_seed = pd.DataFrame({"seed": seeds})
        for name in ("random", "expert"):
            per_seed[name] = _rollout(scenario, seeds, "MATD3", 1.0, matd3, anchor=name,
                                      research=research).raw_return
        anchors = {name: per_seed[name].mean() for name in ("random", "expert")}
        if research:
            gap = per_seed.expert - per_seed.random
            draws = np.random.default_rng(seeds[0]).integers(0, len(seeds), (5_000, len(seeds)))
            low, high = np.quantile(gap.to_numpy()[draws].mean(axis=1), (0.025, 0.975))
            anchors.update(gap_ci_low=low, gap_ci_high=high)
            atomic_write(path / "normalization_per_seed.csv", lambda file: per_seed.to_csv(file, index=False))
        atomic_write(anchors_path, lambda file: pd.DataFrame([anchors]).to_csv(file, index=False))
    scale = anchors["expert"] - anchors["random"]
    valid_scale = scale > 1e-9 and anchors.get("gap_ci_low", scale) > 1e-9
    if not valid_scale:
        report(f"{scenario}: the paired anchors did not establish a positive scale. Normalized scores are undefined.")
    records = []
    for quality, method in product(qualities, methods):
        target_path = path.parent / "offline" / quality / "return_target.csv"
        target = float(pd.read_csv(target_path).return_target.iloc[0]) if method in TRANSFORMERS else 0.0
        model = _load_fitted(run, scenario, quality, method)
        newest_model = _checkpoint(run, scenario, quality, method).stat().st_mtime_ns
        opponents = {**OPPONENTS, **SWEEP} if method in TRANSFORMERS else OPPONENTS
        for opponent, probability in opponents.items():
            score_path = path / quality / method / f"{opponent}.csv"
            if score_path.exists() and (not research or score_path.stat().st_mtime_ns >= max(newest_online, newest_model)):
                scores = pd.read_csv(score_path)
                if scores.seed.tolist() != seeds:
                    raise ValueError(f"Saved evaluation seeds do not match this run in {score_path}.")
            else:
                policy = PredatorPolicy(model, method, run.device, target, len(seeds), seeds[0])
                scores = _rollout(scenario, seeds, opponent, probability, matd3, maddpg, policy, research=research)
                atomic_write(score_path, lambda file: scores.to_csv(file, index=False))
            scores["normalized_return"] = 100 * (scores.raw_return - anchors["random"]) / scale if valid_scale else np.nan
            records.append(scores.assign(environment=scenario, dataset=quality, algorithm=method,
                                         opponent=opponent,
                                         blend_probability=np.nan if probability is None else probability))
        report(f"{scenario} / {quality} / {method} · {len(opponents)} prey policies × {len(seeds)} seeds")
    full = pd.concat(records, ignore_index=True)
    summary_path = path / "per_seed.csv"
    combined = full
    if research and summary_path.exists():
        previous = pd.read_csv(summary_path)
        replacing = previous.dataset.isin(qualities) & previous.algorithm.isin(methods)
        combined = pd.concat((previous.loc[~replacing], full), ignore_index=True)
    atomic_write(summary_path, lambda file: combined.to_csv(file, index=False))
    return full, anchors


def benchmark_summary(records):
    metrics = dict(
        runs=("seed", "count"), raw_mean=("raw_return", "mean"), raw_std=("raw_return", "std"),
        normalized_mean=("normalized_return", "mean"), normalized_std=("normalized_return", "std"),
        prediction_accuracy=("accuracy", "mean"),
    )
    for name in ("belief_mse", "mean_prey_action_norm", "mean_predator_action_norm"):
        if name in records.columns:
            metrics[name] = (name, "mean")
    return records.groupby(["environment", "dataset", "algorithm", "opponent"], sort=False).agg(**metrics).reset_index()


def read_ablation(run, *, qualities=QUALITIES, scenarios=SCENARIOS):
    parts = []
    for scenario in scenarios:
        path = run.path / scenario / "evaluation" / "per_seed.csv"
        if not path.exists():
            raise FileNotFoundError(f"Run notebook 02 with profile {run.name} and seed {run.seed} first: {path}")
        parts.append(pd.read_csv(path))
    full = pd.concat(parts, ignore_index=True)
    full = full.loc[full.dataset.isin(qualities) & full.algorithm.isin(TRANSFORMERS) & full.opponent.isin(OPPONENTS)].copy()
    summary = benchmark_summary(full)
    if len(summary) != len(scenarios) * len(qualities) * len(TRANSFORMERS) * len(OPPONENTS) or not summary.runs.eq(run.profile.evaluation_runs).all():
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
