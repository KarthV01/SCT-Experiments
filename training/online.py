"""Train an injected MATD3 or MADDPG policy using live interactions."""

from pathlib import Path

from ._rollout import transitions


def train_online(
    make_env, make_policy, make_replay, *, episodes, medium_episode,
    checkpoint_dir, seed=0,
):
    """Train one policy and save random, medium, and expert checkpoints.

    make_policy(env, seed=seed) returns an agent exposing act(observations),
    update(replay), and save(path). The agent handles warmup and sampling
    inside update. The replay buffer exposes add(transition), and the
    environment exposes close(). The initial policy supplies the random
    checkpoint. Choose medium_episode to match the desired training stage.
    """
    if not 0 < medium_episode < episodes:
        raise ValueError("medium_episode must be between 1 and episodes - 1")

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = {
        stage: checkpoint_dir / stage
        for stage in ("random", "medium", "expert")
    }
    env = make_env()
    try:
        policy = make_policy(env, seed=seed)
        replay = make_replay()
        policy.save(checkpoints["random"])
        for episode in range(1, episodes + 1):
            for transition in transitions(env, policy.act, seed=seed + episode - 1):
                replay.add(transition)
                policy.update(replay)
            if episode == medium_episode:
                policy.save(checkpoints["medium"])
        policy.save(checkpoints["expert"])
    finally:
        env.close()
    return checkpoints
