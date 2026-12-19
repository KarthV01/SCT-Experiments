"""Multi-agent TD3 with double centralized critics.

Based on Ackermann et al. (https://arxiv.org/abs/1910.01465) and their
reference implementation (https://github.com/JohannesAck/MATD3implementation).
"""

from .maddpg import MADDPG


class MATD3(MADDPG):
    """Add clipped twin targets, delayed actors, and target smoothing."""

    critic_count = 2

    def __init__(self, env, *, policy_delay=2, target_noise=0.2, noise_clip=0.5, **kwargs):
        if policy_delay < 1 or target_noise < 0 or noise_clip < 0:
            raise ValueError("invalid policy delay, target noise, or noise clip")
        self.policy_delay = policy_delay
        self.target_noise = target_noise
        self.noise_clip = noise_clip
        super().__init__(env, **kwargs)
