"""Deterministic IPD strategies and scripted MPE opponents.

IPD functions accept the player's and opponent's completed action histories
in chronological order, using C=0 and D=1. Pass fresh histories each episode.
MPE policies accept a mapping of agent names to action spaces and expose
both act_agent(agent, observation) and act(observations).
"""

from random import Random as _Random


C, D = 0, 1


def always_cooperate(own, opponent):
    return C


def always_defect(own, opponent):
    return D


def tit_for_tat(own, opponent):
    return opponent[-1] if len(opponent) else C


def tit_for_two_tats(own, opponent):
    return D if tuple(opponent[-2:]) == (D, D) else C


def hard_tft(own, opponent):
    return D if len(opponent) >= 2 and D in opponent[-2:] else C


def slow_tft(own, opponent):
    recent = tuple(opponent[-2:])
    if recent in ((C, C), (D, D)):
        return recent[0]
    return own[-1] if len(own) else C


def pavlov(own, opponent):
    return D if len(own) and own[-1] != opponent[-1] else C


def spiteful(own, opponent):
    return D if D in opponent else C


def soft_majority(own, opponent):
    return C if sum(opponent) * 2 <= len(opponent) else D


def hard_majority(own, opponent):
    return C if sum(opponent) * 2 < len(opponent) else D


def periodic_cd(own, opponent):
    return (C, D)[len(own) % 2]


def periodic_ccd(own, opponent):
    return (C, C, D)[len(own) % 3]


def periodic_ddc(own, opponent):
    return (D, D, C)[len(own) % 3]


def mistrust(own, opponent):
    return opponent[-1] if len(opponent) else D


def gradual(own, opponent):
    """Punish with one D per observed betrayal, then play two Cs to reconcile."""
    betrayals = punishment = reconciliation = 0
    for move in opponent:
        betrayals += move == D
        if punishment:
            punishment -= 1
        elif reconciliation:
            reconciliation -= 1
        elif move == D:
            punishment = betrayals
            reconciliation = 2
    return D if punishment else C


def prober(own, opponent):
    opening = (D, C, C)
    if len(own) < len(opening):
        return opening[len(own)]
    if tuple(opponent[1:3]) == (C, C):
        return D
    return tit_for_tat(own, opponent)


def mem2(own, opponent):
    """Select TFT, TF2T, or permanent defection at two-round boundaries."""
    if len(own) < 2:
        return tit_for_tat(own, opponent)
    defections = 0
    for boundary in range(2, len(own) + 1, 2):
        if tuple(own[boundary - 2:boundary]) == tuple(opponent[boundary - 2:boundary]) == (C, C):
            policy = tit_for_tat
        elif own[boundary - 1] != opponent[boundary - 1]:
            policy = tit_for_two_tats
        else:
            policy = always_defect
            defections += 1
            if defections == 2:
                return D
    return policy(own, opponent)


def memory_based(own, opponent):
    """Play Mathieu and Delahaye's winner12 strategy using memory (1, 2)."""
    if len(own) < 2:
        return C
    responses = (C, D, C, D, D, C, D, D)
    history_index = 4 * own[-1] + 2 * opponent[-2] + opponent[-1]
    return responses[history_index]


def _midpoint(own, horizon):
    if horizon < 2:
        raise ValueError("horizon must allow both phases")
    return len(own) >= (horizon + 1) // 2


def cooperation_to_defection(own, opponent, *, horizon):
    """Play C through the midpoint, then D (the first phase gets the odd round)."""
    return D if _midpoint(own, horizon) else C


def defection_to_cooperation(own, opponent, *, horizon):
    """Play D through the midpoint, then C (the first phase gets the odd round)."""
    return C if _midpoint(own, horizon) else D


IPD_POLICIES = {
    policy.__name__: policy for policy in (
        always_cooperate, always_defect, tit_for_tat, tit_for_two_tats,
        hard_tft, slow_tft, pavlov, spiteful, soft_majority, hard_majority,
        periodic_cd, periodic_ccd, periodic_ddc, mistrust, gradual, prober,
        mem2, memory_based, cooperation_to_defection, defection_to_cooperation,
    )
}


class Random:
    """Sample each agent's action space using independent, seedable copies."""

    def __init__(self, action_spaces, *, seed=None):
        from copy import deepcopy

        rng = _Random(seed)
        self.action_spaces = {}
        for agent, space in action_spaces.items():
            self.action_spaces[agent] = deepcopy(space)
            self.action_spaces[agent].seed(rng.getrandbits(32))

    def act_agent(self, agent, observation):
        return self.action_spaces[agent].sample()

    def act(self, observations):
        return {agent: self.act_agent(agent, obs) for agent, obs in observations.items()}


class Still:
    """Use zero for continuous MPE actions or the first discrete action."""

    def __init__(self, action_spaces):
        self.action_spaces = dict(action_spaces)

    def act_agent(self, agent, observation):
        space = self.action_spaces[agent]
        if hasattr(space, "n"):
            action = int(getattr(space, "start", 0))
        else:
            import numpy as np

            action = np.zeros(space.shape, dtype=space.dtype)
        if not space.contains(action):
            raise ValueError(f"action space for {agent!r} does not permit a no-op")
        return action

    def act(self, observations):
        return {agent: self.act_agent(agent, obs) for agent, obs in observations.items()}


class Blend(Random):
    """Choose the trained MATD3 action with probability p on each decision."""

    def __init__(self, action_spaces, matd3, *, p=0.5, seed=None):
        if not 0 <= p <= 1:
            raise ValueError("p must be between zero and one")
        self._coin = _Random(seed)
        super().__init__(action_spaces, seed=self._coin.getrandbits(32))
        self.matd3 = matd3
        self.p = p

    def act_agent(self, agent, observation):
        if self._coin.random() < self.p:
            return self.matd3.act_agent(agent, observation, explore=False)
        return super().act_agent(agent, observation)
