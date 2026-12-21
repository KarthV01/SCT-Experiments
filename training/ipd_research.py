"""Train and evaluate the research-profile SCT on deterministic IPD tournaments."""

import argparse
from collections import deque
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from policies.scripted import C, D, cooperation_to_defection, defection_to_cooperation, pavlov
from policies.sct import SCT
from .experiment import atomic_write, make_run, optimize, save_arrays, seed_everything
from .ipd_experiment import (
    FAMILIAR, PAYOFF, ROUNDS, _observation, held_out_strategies, round_robin,
    summarize_ipd, summarize_policy_switches,
)


PAPER_LIST = {name: strategy for name, strategy in FAMILIAR.items() if name != "pavlov"}
TOURNAMENTS = {"pavlov-included": FAMILIAR, "paper-list": PAPER_LIST}
SWITCHES = {
    "C to D": partial(cooperation_to_defection, horizon=ROUNDS),
    "D to C": partial(defection_to_cooperation, horizon=ROUNDS),
}
DEFAULT_SEEDS = (2025, 2026, 2027)


def _save_table(path, table):
    atomic_write(path, lambda file: table.to_csv(file, index=False))


def _matchup_split(names):
    """Hold out both perspectives of adjacent paper-list pairs in registry order."""
    shared = list(PAPER_LIST)
    held_pairs = {
        frozenset((left, right)) for left, right in zip(shared, shared[1:] + shared[:1])
    }
    validation = np.array([frozenset(pair) in held_pairs for pair in names])
    return np.flatnonzero(~validation), np.flatnonzero(validation)


@torch.inference_mode()
def play_matches_batched(model, groups):
    """Play independent deterministic episodes in parallel, with fresh history for every row."""
    model.eval()
    parameter = next(model.parameters())
    entries = [(group, name, opponent) for group, strategies in groups for name, opponent in strategies.items()]
    own, other = ([[] for _ in entries] for _ in range(2))
    history = deque(maxlen=model.context_length - 1)
    rows = []
    for step in range(1, ROUNDS + 1):
        observations = torch.as_tensor(
            [_observation(left, right) for left, right in zip(own, other)],
            dtype=parameter.dtype, device=parameter.device,
        )
        tokens = [token for previous in history for token in previous]
        actions, beliefs = model._predict(tokens, model.observation_embedding(observations))
        history.append(tuple(tokens[-3:]))
        predictions = torch.stack((actions.argmax(-1), beliefs.argmax(-1)), dim=-1).tolist()
        for (group, name, opponent), left, right, (action, belief) in zip(entries, own, other, predictions):
            actual = opponent(right, left)
            rows.append((group, name, step, action, actual, belief, PAYOFF[action, actual],
                         action == pavlov(left, right)))
            left.append(action)
            right.append(actual)
    trace = pd.DataFrame(rows, columns=[
        "group", "opponent", "round", "sct", "actual", "belief", "payoff", "matches_pavlov",
    ])
    trace["correct"] = trace.belief == trace.actual
    return trace


def _setup(run, dataset, training_indices):
    seed_everything(run.seed)
    p = run.profile
    model = SCT(6, 2, 2, discrete=True, context_length=p.context, hidden_dim=p.hidden,
                layers=p.layers, heads=p.heads).to(run.device)
    rng = np.random.default_rng(run.seed)
    observations = torch.as_tensor(dataset["observations"], device=run.device)
    actions = torch.as_tensor(dataset["actions"], dtype=torch.long, device=run.device)

    def objective(length=None):
        if length is None:
            length = min(p.context, int(rng.integers(1, ROUNDS + 1)))
        episodes = torch.as_tensor(rng.choice(training_indices, size=p.batch), device=run.device)
        starts = torch.as_tensor(rng.integers(ROUNDS - length + 1, size=p.batch), device=run.device)
        timesteps = starts[:, None] + torch.arange(length, device=run.device)
        own, opponent = actions[episodes[:, None], timesteps].unbind(dim=-1)
        return model.compute_loss(model(observations[episodes[:, None], timesteps]), (own, opponent))

    return model, rng, objective, observations, actions


def _train(run, dataset, path):
    train_ids, valid_ids = _matchup_split(dataset["names"])
    save_arrays(path / "split.npz", train=train_ids, validation=valid_ids)
    model, rng, objective, observations, actions = _setup(run, dataset, train_ids)
    p = run.profile
    valid_obs = observations[valid_ids].reshape(-1, p.context, observations.shape[-1])
    valid_actions = actions[valid_ids].reshape(-1, p.context, 2)

    def validate():
        total_loss, ego_correct, belief_correct = 0.0, 0, 0
        for chunk_obs, chunk_actions in zip(valid_obs.split(p.batch), valid_actions.split(p.batch)):
            logits = model(chunk_obs)
            own, other = chunk_actions.unbind(dim=-1)
            total_loss += float(model.compute_loss(logits, (own, other))) * own.numel()
            ego_correct += int(logits[0].argmax(-1).eq(own).sum())
            belief_correct += int(logits[1].argmax(-1).eq(other).sum())
        count = valid_actions.shape[0] * p.context
        rollouts = play_matches_batched(model, (("Familiar", PAPER_LIST),))
        return {
            "validation_loss": total_loss / count,
            "validation_ego_accuracy": ego_correct / count,
            "validation_belief_accuracy": belief_correct / count,
            "validation_mean_payoff": float(rollouts.groupby("opponent").payoff.sum().mean()),
            "validation_interactive_belief_accuracy": float(rollouts.correct.mean()),
        }

    # All runs use the final fixed-budget checkpoint. Validation is diagnostic only.
    losses = optimize(model, steps=p.ipd_updates, checkpoint=path / "sct.pt", rng=rng,
                      objective=objective, validate=validate, learning_rate=p.learning_rate,
                      weight_decay=p.weight_decay)
    history = pd.DataFrame([{"update": step, "loss": loss, **metrics} for step, loss, metrics in losses])
    _save_table(path / "training.csv", history)
    return model


def _evaluate(model, strategies, held_out, path):
    groups = (
        ("Familiar", strategies),
        ("Pavlov excluded", {} if "pavlov" in strategies else {"pavlov": pavlov}),
        ("Held out memory", held_out),
        ("Midpoint switch", SWITCHES),
    )
    trace = play_matches_batched(model, groups)
    scores = summarize_ipd(trace)
    scores["payoff_pct_theoretical_max"] = 100.0 * scores.cumulative_payoff / (ROUNDS * PAYOFF.max())
    moves = trace.assign(
        cooperation=trace.sct.eq(C),
        mutual_cooperation=trace.sct.eq(C) & trace.actual.eq(C),
        mutual_defection=trace.sct.eq(D) & trace.actual.eq(D),
    )
    outcomes = moves.groupby(["group", "opponent"], sort=False)[
        ["cooperation", "mutual_cooperation", "mutual_defection"]
    ].mean().add_suffix("_rate")
    scores = scores.join(outcomes, on=["group", "opponent"])
    switch_trace = trace.loc[trace.group.eq("Midpoint switch")]
    switches = summarize_policy_switches(switch_trace)
    for name, table in (("action_trace", trace), ("scores", scores), ("policy_switch_summary", switches)):
        _save_table(path / f"{name}.csv", table)


def _benchmark(run):
    path = run.path.parent / "ipd-benchmark" / run.device.type
    dataset = round_robin(path / "round_robin.npz")
    train_ids, _ = _matchup_split(dataset["names"])
    model, _, objective, _, _ = _setup(run, dataset, train_ids)
    p = run.profile
    optimizer = torch.optim.AdamW(model.parameters(), lr=p.learning_rate, weight_decay=p.weight_decay)
    samples = []
    for index in range(40):
        if run.device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        objective(p.context).backward()
        optimizer.step()
        if run.device.type == "cuda":
            torch.cuda.synchronize()
        if index >= 10:
            samples.append(perf_counter() - start)
    start = perf_counter()
    play_matches_batched(model, (("Familiar", PAPER_LIST),))
    rollout_seconds = perf_counter() - start
    seconds = float(np.mean(samples))
    timing = pd.DataFrame([{
        "torch": torch.__version__, "device": str(run.device), "samples": len(samples),
        "seconds_per_update": seconds, "seconds_per_validation_rollout": rollout_seconds,
        "estimated_minutes_six_fits": seconds * p.ipd_updates * 6 / 60,
    }])
    _save_table(path / "timing.csv", timing)
    print(timing.to_string(index=False), flush=True)


def _completed(path, updates):
    required = ("sct.pt", "split.npz", "training.csv", "action_trace.csv", "scores.csv", "policy_switch_summary.csv")
    if not all((path / name).is_file() for name in required):
        return False
    if pd.read_csv(path / "training.csv")["update"].iat[-1] != updates:
        return False
    scores = pd.read_csv(path / "scores.csv")
    expected = 100.0 * scores.cumulative_payoff / (ROUNDS * PAYOFF.max())
    if not np.allclose(scores.payoff_pct_theoretical_max, expected):
        return False
    state = torch.load(path / "sct.pt", map_location="cpu", weights_only=True)
    return state["step"] == updates


def run_research(root, seeds=DEFAULT_SEEDS, device="auto", variants=tuple(TOURNAMENTS)):
    for seed in seeds:
        run = make_run(root, "research", seed, device)
        shared = run.path.parent / "ipd-datasets"
        for variant in variants:
            strategies = TOURNAMENTS[variant]
            path = run.path / "ipd" / variant
            dataset = round_robin(shared / f"{variant}.npz", strategies=strategies)
            if _completed(path, run.profile.ipd_updates):
                print(f"Using completed IPD fit at {path}", flush=True)
                continue
            train_ids, valid_ids = _matchup_split(dataset["names"])
            print(f"IPD {variant}, training seed {seed}, {run.device}, "
                  f"{len(train_ids)} training and {len(valid_ids)} validation games", flush=True)
            model = _train(run, dataset, path)
            # The challenge roster is independent of the fitting/validation split.
            held_out, _ = held_out_strategies(shared / "held_out.csv")
            _evaluate(model, strategies, held_out, path)
            print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--variants", choices=TOURNAMENTS, nargs="+", default=tuple(TOURNAMENTS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--benchmark", action="store_true")
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if options.benchmark:
        _benchmark(make_run(root, "research", options.seeds[0], options.device))
    else:
        run_research(root, options.seeds, options.device, options.variants)


if __name__ == "__main__":
    main()
