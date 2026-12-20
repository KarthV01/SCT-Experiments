"""Continuous two-dimensional particle scenarios described by Li et al."""

from dataclasses import dataclass

import numpy as np


PREDATORS = ("predator_0", "predator_1", "predator_2")
PREY = "prey"
AGENTS = (*PREDATORS, PREY)
HORIZON = 25
SCENARIOS = ("simple_tag", "simple_world")


@dataclass(frozen=True)
class VectorSpace:
    shape: tuple
    dtype: type = np.float32


class ActionSpace:
    shape = (2,)
    dtype = np.float32
    low = np.full(2, -1, dtype=dtype)
    high = np.full(2, 1, dtype=dtype)

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def sample(self):
        return self.rng.uniform(self.low, self.high).astype(self.dtype)

    def contains(self, action):
        action = np.asarray(action)
        return action.shape == self.shape and np.all((action >= self.low) & (action <= self.high))


class Particles:
    """Four-agent MPE-style physics with paper-specified reward and landmark roles."""

    possible_agents = AGENTS

    def __init__(self, scenario, *, research=False):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown particle scenario {scenario!r}")
        self.world = scenario == "simple_world"
        self.research = research
        self.obstacle_count = 1 if self.world else 2
        self.food_count = 2 if self.world else 0
        self._sizes = np.array([0.075, 0.075, 0.075, 0.05, *([0.2] * self.obstacle_count)])
        self._other = np.array([[j for j in range(4) if i != j] for i in range(4)])
        self._left, self._right = np.triu_indices(len(self._sizes), 1)
        self._force = np.array([3, 3, 3, 4])[:, None]
        self._speed = np.array([1, 1, 1, 1.3])[:, None]
        self._spaces = {agent: ActionSpace() for agent in AGENTS}

    def action_space(self, agent):
        return self._spaces[agent]

    def observation_space(self, agent):
        size = 10 + 2 * (self.obstacle_count + self.food_count) + 2 * (agent != PREY)
        return VectorSpace((size,))

    def reset(self, *, seed):
        rng = np.random.default_rng(seed)
        self.position = rng.uniform(-1, 1, (4, 2))
        self.velocity = np.zeros_like(self.position)
        self.obstacles = rng.uniform(-0.9, 0.9, (self.obstacle_count, 2))
        self.food = rng.uniform(-0.9, 0.9, (self.food_count, 2))
        self.elapsed = 0
        return self._observations(), {}

    def _observations(self):
        relative_agents = (self.position[self._other] - self.position[:, None]).reshape(4, -1)
        landmarks = np.concatenate((self.obstacles, self.food))
        relative_landmarks = (landmarks - self.position[:, None]).reshape(4, -1)
        local = np.concatenate((self.velocity, self.position, relative_landmarks, relative_agents), axis=1)
        return {
            agent: (local[i] if agent == PREY else np.concatenate((local[i], self.velocity[-1]))).astype(np.float32)
            for i, agent in enumerate(AGENTS)
        }

    def step(self, actions, *, freeze_prey=False):
        if self.elapsed >= HORIZON:
            raise RuntimeError("Reset before starting a new episode.")
        control = np.asarray([actions[agent] for agent in AGENTS], dtype=np.float64)
        if control.shape != (4, 2) or not np.isfinite(control).all() or np.abs(control).max() > 1:
            raise ValueError("Supply one finite two-vector in [-1, 1] per agent.")
        positions = np.concatenate((self.position, self.obstacles))
        delta = positions[self._left] - positions[self._right]
        distance = np.linalg.norm(delta, axis=-1)
        penetration = 0.001 * np.logaddexp(0, (self._sizes[self._left] + self._sizes[self._right] - distance) / 0.001)
        contact = 100 * delta * (penetration / np.maximum(distance, 1e-9))[:, None]
        forces = np.zeros_like(positions)
        np.add.at(forces, self._left, contact)
        np.add.at(forces, self._right, -contact)
        self.velocity *= 0.75
        self.velocity += 0.1 * (self._force * control + forces[:4])
        self.velocity *= np.minimum(1, self._speed / np.maximum(np.linalg.norm(self.velocity, axis=1, keepdims=True), 1e-9))
        if freeze_prey:
            self.velocity[-1] = 0
        self.position += 0.1 * self.velocity

        distances = np.linalg.norm(self.position[:3] - self.position[-1], axis=1)
        collisions = distances < self._sizes[:3] + self._sizes[3]
        predator_rewards = np.where(collisions, 10.0, -distances)
        food_hits = np.count_nonzero(np.linalg.norm(self.food - self.position[-1], axis=1) < 0.08)
        if self.research:
            prey_reward = -10.0 * collisions.sum() + 2.0 * food_hits + 0.1 * distances.sum()
        else:
            edge = np.abs(self.position[-1])
            penalty = np.where(edge < 0.9, 0, np.where(edge < 1, 10 * (edge - 0.9), np.minimum(np.exp(np.minimum(2 * edge - 2, 5)), 10)))
            prey_reward = -10.0 * collisions.sum() - penalty.sum() + 2.0 * food_hits
        rewards = dict(zip(AGENTS, (*predator_rewards, prey_reward)))
        self.elapsed += 1
        return self._observations(), rewards, False, self.elapsed == HORIZON, {}

    def close(self):
        pass
