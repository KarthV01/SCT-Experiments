"""Behavior cloning, continuous MA-BCQ, and conservative actor rectification."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .maddpg import _network


class BehaviorCloning(nn.Module):
    def __init__(self, width, context, hidden):
        super().__init__()
        self.context = context
        self.network = nn.Sequential(
            nn.Linear(width * context, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 6),
        )

    def forward(self, observations):
        missing = self.context - observations.shape[1]
        history = F.pad(observations, (0, 0, missing, 0))
        return self.network(history.flatten(1)).tanh()


class _Mixer(nn.Module):
    """Monotonic state-dependent QMixer used independently for both critics."""

    def __init__(self, width, hidden):
        super().__init__()
        self.first = nn.Linear(width, 3 * hidden)
        self.bias = nn.Linear(width, hidden)
        self.second = nn.Linear(width, hidden)
        self.value = _network(width, 1, hidden)

    def forward(self, state, values):
        weights = self.first(state).abs().unflatten(-1, (3, -1))
        hidden = F.elu((values[..., None] * weights).sum(dim=-2) + self.bias(state))
        return (hidden * self.second(state).abs()).sum(dim=-1, keepdim=True) + self.value(state)


class MABCQ(nn.Module):
    """Per-predator conditional VAEs, action perturbations, and mixed twin Qs."""

    def __init__(self, dims, hidden):
        super().__init__()
        self.dims = dims
        self.encoders = nn.ModuleList(_network(width + 2, 8, hidden) for width in dims)
        self.decoders = nn.ModuleList(_network(width + 4, 2, hidden) for width in dims)
        self.actors = nn.ModuleList(_network(width + 2, 2, hidden) for width in dims)
        self.critics = nn.ModuleList(nn.ModuleList(_network(width + 2, 1, hidden) for width in dims) for _ in range(2))
        self.mixers = nn.ModuleList(_Mixer(sum(dims), hidden) for _ in range(2))
        self.target_actors = deepcopy(self.actors).requires_grad_(False)
        self.target_critics = deepcopy(self.critics).requires_grad_(False)
        self.target_mixers = deepcopy(self.mixers).requires_grad_(False)

    def _decode(self, state, noise):
        return [decoder(torch.cat((obs, latent), dim=-1)).tanh()
                for decoder, obs, latent in zip(self.decoders, state.split(self.dims, -1), noise.unbind(-2))]

    def _perturb(self, state, actions, actors):
        return [(act + 0.05 * actor(torch.cat((obs, act), dim=-1)).tanh()).clamp(-1, 1)
                for actor, obs, act in zip(actors, state.split(self.dims, -1), actions)]

    def _q(self, state, actions, critics, mixers):
        inputs = [torch.cat((obs, act), dim=-1) for obs, act in zip(state.split(self.dims, -1), actions)]
        return torch.stack([mixer(state, torch.cat([q(x) for q, x in zip(group, inputs)], dim=-1))
                            for group, mixer in zip(critics, mixers)])

    def _candidates(self, state, count, *, target=False, generator=None):
        repeated = state[:, None].expand(-1, count, -1)
        noise = torch.randn((*repeated.shape[:2], 3, 4), device=state.device, generator=generator).clamp(-0.5, 0.5)
        actors = self.target_actors if target else self.actors
        actions = self._perturb(repeated, self._decode(repeated, noise), actors)
        critics, mixers = (self.target_critics, self.target_mixers) if target else (self.critics, self.mixers)
        q = self._q(repeated, actions, critics, mixers)
        return torch.stack(actions, dim=-2), (0.75 * q.amin(0) + 0.25 * q.amax(0)).squeeze(-1)

    def forward(self, state, generator=None):
        actions, q = self._candidates(state, 100, generator=generator)
        return actions[torch.arange(len(state), device=state.device), q.argmax(dim=-1)].flatten(1)

    def loss(self, state, actions, reward, next_state, done):
        encoded = [encoder(torch.cat((obs, action), dim=-1))
                   for encoder, obs, action in zip(self.encoders, state.split(self.dims, -1), actions.unbind(-2))]
        mean, log_std = torch.stack(encoded, dim=-2).chunk(2, dim=-1)
        log_std = log_std.clamp(-4, 4)
        recon = torch.stack(self._decode(state, mean + log_std.exp() * torch.randn_like(mean)), dim=-2)
        kl = (-log_std + 0.5 * (2 * log_std).exp() + 0.5 * mean.square() - 0.5).mean()
        with torch.no_grad():
            _, target_q = self._candidates(next_state, 10, target=True)
            target = reward + 0.99 * target_q.amax(1, keepdim=True).masked_fill(done, 0)
            sampled = self._decode(state, torch.randn_like(mean).clamp(-0.5, 0.5))
        estimates = self._q(state, actions.unbind(-2), self.critics, self.mixers)
        critic_loss = F.mse_loss(estimates, target.expand_as(estimates))
        self.critics.requires_grad_(False)
        self.mixers.requires_grad_(False)
        policy_loss = -self._q(state, self._perturb(state, sampled, self.actors), self.critics, self.mixers)[0].mean()
        self.critics.requires_grad_(True)
        self.mixers.requires_grad_(True)
        return F.mse_loss(recon, actions) + 0.5 * kl + critic_loss + policy_loss

    @torch.no_grad()
    def update_targets(self):
        for target, source in ((self.target_actors, self.actors), (self.target_critics, self.critics), (self.target_mixers, self.mixers)):
            for old, new in zip(target.parameters(), source.parameters()):
                old.lerp_(new, 0.005)


class OMAR(nn.Module):
    """Local actors and conservative twin critics with per-agent CEM rectification."""

    def __init__(self, dims, hidden, rectification):
        super().__init__()
        self.dims = dims
        self.rectification = rectification
        self.actors = nn.ModuleList(_network(width, 2, hidden) for width in dims)
        self.critics = nn.ModuleList(nn.ModuleList(_network(width + 2, 1, hidden) for _ in range(2)) for width in dims)
        self.target_actors = deepcopy(self.actors).requires_grad_(False)
        self.target_critics = deepcopy(self.critics).requires_grad_(False)

    def forward(self, observations):
        return torch.cat([actor(obs).tanh() for actor, obs in zip(self.actors, observations.split(self.dims, -1))], dim=-1)

    @staticmethod
    def _q(critics, obs, action):
        inputs = torch.cat((obs.expand(*action.shape[:-1], -1), action), dim=-1)
        return torch.stack([critic(inputs).squeeze(-1) for critic in critics])

    @torch.no_grad()
    def _rectify(self, critics, obs, policy_action):
        mean, std = torch.zeros_like(policy_action[:, None]), torch.full_like(policy_action[:, None], 2)
        best = policy_action[:, None]
        for _ in range(3):
            draws = torch.randn(len(obs), 10, 2, device=obs.device)
            candidates = torch.cat(((mean + std * draws).clamp(-1, 1), best), dim=1)
            indices = self._q(critics, obs[:, None], candidates).amin(0).topk(5, dim=1).indices
            elite = candidates.gather(1, indices[..., None].expand(-1, -1, 2))
            mean = elite.mean(dim=1, keepdim=True)
            std = elite.std(dim=1, keepdim=True, correction=0).clamp_min(0.05)
            best = elite[:, :1]
        return best[:, 0]

    def loss(self, state, actions, reward, next_state, done):
        losses = []
        for obs, new_obs, logged, actor, target_actor, critics, target_critics in zip(
            state.split(self.dims, -1), next_state.split(self.dims, -1), actions.unbind(-2),
            self.actors, self.target_actors, self.critics, self.target_critics,
        ):
            policy_action = actor(obs).tanh()
            with torch.no_grad():
                noise = (0.2 * torch.randn_like(logged)).clamp(-0.5, 0.5)
                next_act = (target_actor(new_obs).tanh() + noise).clamp(-1, 1)
                next_q = self._q(target_critics, new_obs, next_act).amin(0)
                target = reward[:, 0] + 0.99 * next_q.masked_fill(done[:, 0], 0)
                rectified = self._rectify(critics, obs, policy_action)
            q = self._q(critics, obs, logged)
            uniform = 2 * torch.rand(len(obs), 10, 2, device=obs.device) - 1
            random_q = self._q(critics, obs[:, None], uniform)
            actor_q = self._q(critics, obs, policy_action.detach())
            conservative = torch.cat((random_q, actor_q[..., None]), dim=-1).logsumexp(-1) - q
            critic_loss = F.mse_loss(q, target.expand_as(q)) + conservative.mean()
            critics.requires_grad_(False)
            policy_q = self._q(critics, obs, policy_action)[0].mean()
            policy_loss = self.rectification * F.mse_loss(policy_action, rectified) - (1 - self.rectification) * policy_q
            critics.requires_grad_(True)
            losses.append(critic_loss + policy_loss)
        return torch.stack(losses).mean()

    @torch.no_grad()
    def update_targets(self):
        for target, source in ((self.target_actors, self.actors), (self.target_critics, self.critics)):
            for old, new in zip(target.parameters(), source.parameters()):
                old.lerp_(new, 0.005)
