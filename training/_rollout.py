"""Shared rollout using an environment with episode-level stop flags."""


def transitions(env, act, *, seed):
    """Yield transitions from reset to termination or truncation.

    Reset returns (observations, info). Step returns (next observations,
    rewards, terminated, truncated, info). Multi-agent adapters must
    aggregate stop flags at the episode level and supply stable snapshots
    of observations, rewards, and actions.
    """
    observations, _ = env.reset(seed=seed)
    while True:
        actions = act(observations)
        next_observations, rewards, terminated, truncated, _ = env.step(actions)
        yield {
            "observations": observations,
            "actions": actions,
            "rewards": rewards,
            "next_observations": next_observations,
            "terminated": terminated,
            "truncated": truncated,
        }
        if terminated or truncated:
            return
        observations = next_observations
