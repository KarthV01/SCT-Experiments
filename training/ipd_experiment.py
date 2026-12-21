"""Round-robin data, offline SCT fitting, and frozen repeated-game evaluation."""

from functools import partial
from itertools import product

import numpy as np
import pandas as pd
import torch

from policies.scripted import C, IPD_POLICIES, cooperation_to_defection, defection_to_cooperation, pavlov
from policies.sct import SCT, SCTPolicy
from .experiment import atomic_write, optimize, save_arrays, seed_everything


ROUNDS = 100
PAYOFF = np.array([[3, 0], [5, 1]], dtype=np.int16)
FAMILIAR = {
    name: strategy for name, strategy in IPD_POLICIES.items()
    if name not in {"memory_based", "cooperation_to_defection", "defection_to_cooperation"}
}


def _memory_strategy(genotype, own_memory):
    def act(own, opponent):
        if len(own) < 2:
            return int(genotype[len(own)])
        if own_memory == 1:
            index = 4 * own[-1] + 2 * opponent[-2] + opponent[-1]
        else:
            index = 4 * own[-2] + 2 * own[-1] + opponent[-1]
        return int(genotype[2 + index])

    return act


def held_out_strategies(path):
    """Rank the two complete classes together as in Mathieu & Delahaye Exp8."""
    if path.exists():
        ranking = pd.read_csv(path)
    else:
        genotypes = np.array(list(product((0, 1), repeat=10)) * 2, dtype=np.int8)
        n = len(genotypes)
        agent = np.arange(n)
        memory_one = agent < n // 2
        states = np.arange(16, dtype=np.int8)
        own_older, own_last = (states >> 3) & 1, (states >> 2) & 1
        other_older, other_last = (states >> 1) & 1, states & 1
        indices = np.where(
            memory_one[:, None], 4 * own_last + 2 * other_older + other_last,
            4 * own_older + 2 * own_last + other_last,
        )
        response = genotypes[agent[:, None], indices + 2]
        swapped = ((states & 3) << 2) | (states >> 2)
        scores = np.empty(n, dtype=np.int64)
        for start in range(0, n, 32):
            left = genotypes[start:start + 32]
            own_next = response[start:start + 32, None, :]
            other_next = response[None, :, swapped]
            next_state = (own_last << 3) | (own_next << 2) | (other_last << 1) | other_next
            score = PAYOFF[own_next, other_next]
            score_total = PAYOFF[left[:, None, 0], genotypes[None, :, 0]].copy()
            score_total += PAYOFF[left[:, None, 1], genotypes[None, :, 1]]
            state = (
                (left[:, None, 0] << 3) | (left[:, None, 1] << 2)
                | (genotypes[None, :, 0] << 1) | genotypes[None, :, 1]
            )[..., None]
            # Compose the deterministic transition table to score 998 more rounds.
            remaining = 998
            while remaining:
                if remaining & 1:
                    score_total += np.take_along_axis(score, state, axis=-1)[..., 0]
                    state = np.take_along_axis(next_state, state, axis=-1)
                remaining >>= 1
                if remaining:
                    score = score + np.take_along_axis(score, next_state, axis=-1)
                    next_state = np.take_along_axis(next_state, next_state, axis=-1)
            scores[start:start + len(left)] = score_total.sum(axis=1)
        top = np.argsort(-scores, kind="stable")[:10]
        ranking = pd.DataFrame({
            "opponent": [f"mem_{i}" for i in range(1, 11)],
            "own_memory": np.where(memory_one[top], 1, 2),
            "genotype": ["".join("CD"[move] for move in genotypes[i]) for i in top],
            "tournament_payoff": scores[top],
        })
        atomic_write(path, lambda file: ranking.to_csv(file, index=False))
    return {
        row.opponent: _memory_strategy(tuple("CD".index(move) for move in row.genotype), row.own_memory)
        for row in ranking.itertuples()
    }, ranking


def _observation(own, opponent):
    if not own:
        return (1, 0, 0, 0, 0, 0)
    joint = 2 * own[-1] + opponent[-1]
    return (0, *(int(joint == outcome) for outcome in range(4)), len(own) / ROUNDS)


def round_robin(path, *, strategies=None):
    strategies = FAMILIAR if strategies is None else strategies
    if not path.exists():
        observations, next_observations, actions, names = [], [], [], []
        for (left_name, left), (right_name, right) in product(strategies.items(), repeat=2):
            own, opponent, episode = [], [], []
            for _ in range(ROUNDS):
                episode.append(_observation(own, opponent))
                a, b = left(own, opponent), right(opponent, own)
                own.append(a)
                opponent.append(b)
            observations.append(episode)
            next_observations.append([*episode[1:], _observation(own, opponent)])
            actions.append(list(zip(own, opponent)))
            names.append((left_name, right_name))
        actions = np.asarray(actions, dtype=np.int64)
        own, other = actions.transpose(2, 0, 1)
        terminated = np.zeros(actions.shape[:2], dtype=bool)
        terminated[:, -1] = True
        save_arrays(
            path, observations=np.asarray(observations, dtype=np.float32),
            next_observations=np.asarray(next_observations, dtype=np.float32), actions=actions,
            rewards=np.stack((PAYOFF[own, other], PAYOFF[other, own]), axis=-1),
            terminated=terminated, names=names,
        )
    with np.load(path, allow_pickle=False) as arrays:
        dataset = dict(arrays)
    if list(map(tuple, dataset["names"])) != list(product(strategies, repeat=2)):
        raise ValueError(f"Tournament strategy list does not match the saved dataset at {path}.")
    return dataset


def train_ipd(run, dataset):
    seed_everything(run.seed)
    p = run.profile
    model = SCT(6, 2, 2, discrete=True, context_length=p.context, hidden_dim=p.hidden, layers=p.layers)
    model = model.to(run.device)
    observations = torch.as_tensor(dataset["observations"], device=run.device)
    actions = torch.as_tensor(dataset["actions"], dtype=torch.long, device=run.device)
    rng = np.random.default_rng(run.seed)

    def objective():
        length = min(p.context, int(rng.integers(1, ROUNDS + 1)))
        episodes = torch.as_tensor(rng.integers(len(actions), size=p.batch), device=run.device)
        starts = torch.as_tensor(rng.integers(ROUNDS - length + 1, size=p.batch), device=run.device)
        indices = starts[:, None] + torch.arange(length, device=run.device)
        own, opponent = actions[episodes[:, None], indices].unbind(dim=-1)
        return model.compute_loss(model(observations[episodes[:, None], indices]), (own, opponent))

    history = optimize(
        model, steps=p.ipd_updates, checkpoint=run.path / "ipd" / "sct.pt", rng=rng, objective=objective,
    )
    return model, pd.DataFrame(history, columns=["update", "loss"])


def _play_matches(model, groups):
    policy = SCTPolicy(model)
    rows = []
    for group, strategies in groups:
        for name, opponent in strategies.items():
            policy.reset()
            own, other = [], []
            for step in range(ROUNDS):
                action = policy.act(_observation(own, other))
                opponent_action = opponent(other, own)
                rows.append((group, name, step + 1, action, opponent_action, policy.last_belief,
                             PAYOFF[action, opponent_action], action == pavlov(own, other)))
                own.append(action)
                other.append(opponent_action)
    trace = pd.DataFrame(rows, columns=[
        "group", "opponent", "round", "sct", "actual", "belief", "payoff", "matches_pavlov",
    ])
    trace["correct"] = trace.belief == trace.actual
    return trace


def evaluate_ipd(model, held_out, path):
    trace = _play_matches(model, (("Familiar", FAMILIAR), ("Held out", held_out)))
    summary = summarize_ipd(trace)
    summary["normalized_payoff"] = 100.0 * summary.cumulative_payoff / (ROUNDS * PAYOFF.max())
    atomic_write(path / "action_trace.csv", lambda file: trace.to_csv(file, index=False))
    atomic_write(path / "scores.csv", lambda file: summary.to_csv(file, index=False))
    return summary, trace


def summarize_ipd(trace):
    return trace.groupby(["group", "opponent"], sort=False).agg(
        cumulative_payoff=("payoff", "sum"), accuracy=("correct", "mean"),
        wins_stay_losses_shift_agreement=("matches_pavlov", "mean"),
    ).reset_index()


def evaluate_policy_switches(model, path):
    """Measure the first correct forecast and the onset of five correct forecasts."""
    strategies = {
        "C to D": partial(cooperation_to_defection, horizon=ROUNDS),
        "D to C": partial(defection_to_cooperation, horizon=ROUNDS),
    }
    trace = _play_matches(model, (("Midpoint switch", strategies),))
    summary = summarize_policy_switches(trace)
    atomic_write(path / "policy_switch_summary.csv", lambda file: summary.to_csv(file, index=False))
    atomic_write(path / "policy_switch_trace.csv", lambda file: trace.to_csv(file, index=False))
    return summary, trace


def summarize_policy_switches(trace):
    rows = []
    for name, match in trace.groupby("opponent", sort=False):
        changed = match.actual.ne(match.actual.shift()).iloc[1:]
        switch_round, = match.loc[changed.index[changed], "round"]
        before = match.loc[match["round"] < switch_round]
        after = match.loc[match["round"] >= switch_round]
        correct_rounds = after.loc[after.correct, "round"]
        sustained_ends = after.loc[after.correct.rolling(5).sum().eq(5), "round"]
        rows.append({
            "opponent": name,
            "switch_round": switch_round,
            "first_correct_delay": correct_rounds.iloc[0] - switch_round if len(correct_rounds) else pd.NA,
            "sustained_delay": sustained_ends.iloc[0] - 4 - switch_round if len(sustained_ends) else pd.NA,
            "pre_switch_accuracy": before.correct.mean(),
            "post_switch_accuracy": after.correct.mean(),
            "cooperation_before": before.sct.eq(C).mean(),
            "cooperation_after": after.sct.eq(C).mean(),
        })
    return pd.DataFrame(rows).astype({"first_correct_delay": "Int64", "sustained_delay": "Int64"})
