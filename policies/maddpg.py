"""Centralized training and decentralized actors for MADDPG.

Based on Lowe et al. (https://arxiv.org/abs/1706.02275) and the authors'
reference trainer (https://github.com/openai/maddpg). This PyTorch version
uses bounded deterministic actors and a straight-through discrete action
projection for discrete MPE environments.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import prod

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _network(input_size, output_size, hidden_size):
    return nn.Sequential(
        nn.Linear(input_size, hidden_size), nn.ReLU(),
        nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        nn.Linear(hidden_size, output_size),
    )


class _Actor(nn.Module):
    def __init__(self, observation_size, space, hidden_size):
        super().__init__()
        self.discrete = hasattr(space, "n")
        self.shape = space.shape
        self.dtype = space.dtype
        if self.discrete:
            self.size = int(space.n)
            self.start = int(getattr(space, "start", 0))
        else:
            if not hasattr(space, "low") or not hasattr(space, "high"):
                raise TypeError("action spaces must be Discrete or bounded Box")
            self.size = prod(self.shape)
            low = torch.as_tensor(space.low, dtype=torch.float32).reshape(-1)
            high = torch.as_tensor(space.high, dtype=torch.float32).reshape(-1)
            if not torch.isfinite(low).all() or not torch.isfinite(high).all():
                raise ValueError("Box action bounds must be finite")
            self.register_buffer("low", low)
            self.register_buffer("high", high)
        self.network = _network(observation_size, self.size, hidden_size)

    def forward(self, observations, noise=None):
        logits = self.network(observations)
        if self.discrete:
            if noise is not None:
                logits = logits + noise
            soft = logits.softmax(dim=-1)
            hard = F.one_hot(soft.argmax(dim=-1), self.size).to(soft.dtype)
            return hard + (soft - soft.detach())

        normalized = logits.tanh()
        if noise is not None:
            normalized = (normalized + noise).clamp(-1, 1)
        return self.low + (normalized + 1) * (self.high - self.low) / 2

    def encode(self, actions, device):
        if self.discrete:
            indices = torch.as_tensor(actions, device=device, dtype=torch.long)
            return F.one_hot(indices.reshape(-1) - self.start, self.size).float()
        return torch.as_tensor(np.asarray(actions), device=device, dtype=torch.float32).reshape(-1, self.size)

    def decode(self, action):
        if self.discrete:
            return int(action.argmax()) + self.start
        return action.cpu().numpy().reshape(self.shape).astype(self.dtype, copy=False)


@dataclass
class _Agent:
    actor: _Actor
    target_actor: _Actor
    critics: nn.ModuleList
    target_critics: nn.ModuleList
    actor_optimizer: torch.optim.Optimizer
    critic_optimizer: torch.optim.Optimizer


class MADDPG:
    """Train one actor and centralized critic per agent in a parallel MPE env.

    The environment exposes ``possible_agents``, ``observation_space(agent)``
    and ``action_space(agent)``. The replay buffer implements ``len(replay)``
    and ``sample(n)`` returning a sequence of rollout transition mappings.
    Observations and actions are agent-keyed mappings. Call ``act`` with
    ``explore=False`` for deterministic evaluation.
    """

    critic_count = 1
    policy_delay = 1
    target_noise = 0.0
    noise_clip = 0.0

    def __init__(
        self, env, *, seed=0, hidden_size=64, batch_size=128, gamma=0.95,
        tau=0.01, actor_lr=1e-3, critic_lr=1e-3, exploration_noise=0.1,
        device="cpu",
    ):
        if hidden_size < 1 or batch_size < 1 or exploration_noise < 0:
            raise ValueError("invalid network size, batch size, or exploration noise")
        if not 0 <= gamma <= 1 or not 0 < tau <= 1:
            raise ValueError("gamma must be in [0, 1] and tau in (0, 1]")
        self.agent_ids = tuple(env.possible_agents)
        if not self.agent_ids:
            raise ValueError("expected at least one agent")
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.exploration_noise = exploration_noise
        self.update_count = 0
        self.rng = torch.Generator().manual_seed(seed)
        self.observation_sizes = {
            agent: prod(env.observation_space(agent).shape) for agent in self.agent_ids
        }
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            actors = {
                agent: _Actor(self.observation_sizes[agent], env.action_space(agent), hidden_size)
                for agent in self.agent_ids
            }
            critic_input = sum(self.observation_sizes.values()) + sum(actor.size for actor in actors.values())
            self.agents = {}
            for agent, actor in actors.items():
                actor = actor.to(self.device)
                critics = nn.ModuleList(
                    _network(critic_input, 1, hidden_size) for _ in range(self.critic_count)
                ).to(self.device)
                self.agents[agent] = _Agent(
                    actor, deepcopy(actor).requires_grad_(False),
                    critics, deepcopy(critics).requires_grad_(False),
                    torch.optim.Adam(actor.parameters(), lr=actor_lr),
                    torch.optim.Adam(critics.parameters(), lr=critic_lr),
                )

    def _noise(self, shape, scale, clip=None):
        if scale == 0:
            return None
        noise = torch.randn(shape, generator=self.rng) * scale
        if clip is not None:
            noise.clamp_(-clip, clip)
        return noise.to(self.device)

    def _observations(self, observations, agent):
        return torch.as_tensor(
            np.asarray(observations), dtype=torch.float32, device=self.device,
        ).reshape(-1, self.observation_sizes[agent])

    @torch.no_grad()
    def act_agent(self, agent, observation, *, explore=False):
        actor = self.agents[agent].actor
        scale = self.exploration_noise if explore else 0.0
        action = actor(self._observations(observation, agent), self._noise((1, actor.size), scale))
        return actor.decode(action[0])

    def act(self, observations, *, explore=True):
        return {agent: self.act_agent(agent, obs, explore=explore) for agent, obs in observations.items()}

    @torch.no_grad()
    def act_continuous_batch(self, observations, *, explore=False):
        """Evaluate bounded continuous actors on a common batch of environments."""
        agents = tuple(observations)
        inputs = np.concatenate([observations[agent] for agent in agents], axis=1)
        inputs = torch.as_tensor(inputs, dtype=torch.float32, device=self.device)
        widths = [self.observation_sizes[agent] for agent in agents]
        scale = self.exploration_noise if explore else 0.0
        actions = []
        for agent, obs in zip(agents, inputs.split(widths, dim=1)):
            actor = self.agents[agent].actor
            if actor.discrete:
                raise ValueError("act_continuous_batch requires continuous action spaces")
            actions.append(actor(obs, self._noise((len(obs), actor.size), scale)))
        return torch.stack(actions, dim=1).cpu().numpy()

    @torch.no_grad()
    def _targets(self, next_observations):
        actions = []
        for agent in self.agent_ids:
            observation = next_observations[agent]
            actor = self.agents[agent].target_actor
            noise = self._noise((len(observation), actor.size), self.target_noise, self.noise_clip)
            actions.append(actor(observation, noise))
        joint = torch.cat([*next_observations.values(), *actions], dim=1)
        return {
            agent: torch.stack([critic(joint) for critic in nets.target_critics]).amin(dim=0)
            for agent, nets in self.agents.items()
        }

    def update(self, replay):
        """Apply one replay update and return per-agent losses after warmup."""
        if len(replay) < self.batch_size:
            return None
        batch = list(replay.sample(self.batch_size))
        terminated = torch.tensor(
            [row["terminated"] for row in batch], device=self.device, dtype=torch.bool,
        ).reshape(-1, 1)
        observations = {
            agent: self._observations([row["observations"][agent] for row in batch], agent)
            for agent in self.agent_ids
        }
        next_observations = {}
        for agent in self.agent_ids:
            next_observations[agent] = self._observations([
                np.zeros_like(row["observations"][agent])
                if row["terminated"] else row["next_observations"][agent]
                for row in batch
            ], agent)
        actions = [
            self.agents[agent].actor.encode([row["actions"][agent] for row in batch], self.device)
            for agent in self.agent_ids
        ]
        rewards = {
            agent: torch.as_tensor([row["rewards"][agent] for row in batch], device=self.device,
                                   dtype=torch.float32).reshape(-1, 1)
            for agent in self.agent_ids
        }
        return self.update_batch(observations, actions, rewards, next_observations, terminated)

    def update_batch(self, observations, actions, rewards, next_observations, terminated, *, tensor_losses=False):
        """Update from an already encoded, device-resident replay batch."""
        joint = torch.cat([*observations.values(), *actions], dim=1)
        targets = self._targets(next_observations)
        self.update_count += 1
        update_actors = self.update_count % self.policy_delay == 0
        losses = {}
        for index, (agent, nets) in enumerate(self.agents.items()):
            target = rewards[agent] + self.gamma * targets[agent].masked_fill(terminated, 0)
            critic_loss = sum(F.mse_loss(critic(joint), target) for critic in nets.critics)
            nets.critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            nets.critic_optimizer.step()
            losses[agent] = {"critic_loss": critic_loss.detach() if tensor_losses else critic_loss.item()}

            if update_actors:
                actor_actions = actions.copy()
                actor_actions[index] = nets.actor(observations[agent])
                actor_input = torch.cat([*observations.values(), *actor_actions], dim=1)
                nets.critics.requires_grad_(False)
                try:
                    actor_loss = -nets.critics[0](actor_input).mean()
                    nets.actor_optimizer.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nets.actor_optimizer.step()
                finally:
                    nets.critics.requires_grad_(True)
                losses[agent]["actor_loss"] = actor_loss.detach() if tensor_losses else actor_loss.item()

        if update_actors:
            self._update_targets()
        return losses

    @torch.no_grad()
    def _update_targets(self):
        for nets in self.agents.values():
            for target, online in ((nets.target_actor, nets.actor), (nets.target_critics, nets.critics)):
                for target_parameter, parameter in zip(target.parameters(), online.parameters()):
                    target_parameter.lerp_(parameter, self.tau)

    def save(self, path):
        """Save actor, critic, optimizer, target, and exploration states."""
        torch.save(self.state_dict(), path)

    def state_dict(self):
        return {
            "algorithm": type(self).__name__,
            "agent_ids": self.agent_ids,
            "update_count": self.update_count,
            "rng": self.rng.get_state(),
            "agents": {
                agent: {key: obj.state_dict() for key, obj in vars(nets).items()}
                for agent, nets in self.agents.items()
            },
        }

    def load(self, path):
        """Restore a checkpoint into a matching environment and architecture."""
        return self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def load_state_dict(self, state):
        if state["algorithm"] != type(self).__name__ or state["agent_ids"] != self.agent_ids:
            raise ValueError("checkpoint algorithm or agents do not match")
        for agent, nets in self.agents.items():
            for key, obj in vars(nets).items():
                obj.load_state_dict(state["agents"][agent][key])
        self.update_count = state["update_count"]
        self.rng.set_state(state["rng"])
        return self
