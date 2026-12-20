"""Multi-predator SCT with the local streams and joint belief from Figure 4."""

import torch
from torch import nn
from torch.nn import functional as F

from .madt import MADT
from .sct import cached_encoder


class ParticleSCT(MADT):
    def __init__(self, observation_dims, action_dims, opponent_action_dim, *, hidden_dim=128, **kwargs):
        super().__init__(observation_dims, action_dims, hidden_dim=hidden_dim, dropout=0.0, **kwargs)
        self.position_embeddings = nn.Embedding(3 * self.context_length, hidden_dim)
        self.belief_embedding = nn.Linear(opponent_action_dim, hidden_dim)
        self.belief_head = nn.Linear(len(action_dims) * hidden_dim, opponent_action_dim)

    def embed_observations(self, observations):
        return torch.cat([embedding(obs) + identity for obs, embedding, identity in zip(
            observations, self.observation_embeddings, self.agent_embeddings.weight,
        )])

    def _embed_actions(self, actions):
        return torch.cat([embedding(action) + identity for action, embedding, identity in zip(
            actions, self.action_embeddings, self.agent_embeddings.weight,
        )])

    def _embed_belief(self, belief):
        embedding = self.belief_embedding(belief)
        return torch.cat([embedding + identity for identity in self.agent_embeddings.weight])

    def _belief(self, hidden, batch):
        return self.belief_head(torch.cat(hidden.split(batch), dim=-1)).tanh()

    def _hidden(self, sequence):
        positions = torch.arange(sequence.shape[1], device=sequence.device)
        mask = positions[None] > positions[:, None]
        return self.transformer(sequence + self.position_embeddings(positions), mask=mask)

    @torch.no_grad()
    def _generate(self, embedded, batch):
        length = embedded.shape[1]
        append = cached_encoder(self.transformer, self.position_embeddings.weight, embedded, length)
        actions, beliefs = [], []
        for index, observation in enumerate(embedded.unbind(1)):
            position = 3 * index
            belief = self._belief(append(observation, position), batch)
            action = self._action_predictions(append(self._embed_belief(belief), position + 1).split(batch))
            actions.append(torch.cat(action, dim=-1))
            beliefs.append(belief)
            if index + 1 < length:
                append(self._embed_actions(action), position + 2)
        return torch.stack(actions, dim=1), torch.stack(beliefs, dim=1)

    def forward(self, observations):
        batch, length = observations[0].shape[:2]
        if not 1 <= length <= self.context_length:
            raise ValueError("Input length must be within the configured context length")
        embedded = self.embed_observations(observations)
        actions, beliefs = self._generate(embedded, batch)
        tokens = torch.stack((embedded, self._embed_belief(beliefs), self._embed_actions(
            actions.split(self.action_dims, dim=-1),
        )), dim=2).flatten(1, 2)
        hidden = self._hidden(tokens)
        belief = self._belief(hidden[:, ::3], batch)
        action = torch.cat(self._action_predictions(hidden[:, 1::3].split(batch)), dim=-1)
        return action, belief

    def compute_loss(self, predictions, targets):
        actions, beliefs = predictions
        target_actions, target_beliefs = targets
        return F.mse_loss(actions, target_actions) + F.mse_loss(beliefs, target_beliefs)

    def predict_step(self, tokens, observations):
        """Append local token streams for a batched frozen rollout."""
        batch = observations[0].shape[0]
        tokens.append(self.embed_observations(observations))
        belief = self._belief(self._hidden(torch.stack(tokens, dim=1))[:, -1], batch)
        tokens.append(self._embed_belief(belief))
        hidden = self._hidden(torch.stack(tokens, dim=1))[:, -1]
        actions = self._action_predictions(hidden.split(batch))
        tokens.append(self._embed_actions(actions))
        return torch.cat(actions, dim=-1), belief
