"""Self-Confirming Transformer (Li et al., https://arxiv.org/abs/2310.04579v2).

Each step's tokens are local observation, predicted opponent action, and
generated ego action. The two heads read the observation and belief slots,
respectively. Generated tokens are detached to implement the first-order
gradient approximation in Section 4.
"""

from collections import deque

import torch
from torch import nn
from torch.nn import functional as F


def cached_encoder(transformer, positions, embedded, length):
    """Append causal tokens with a per-layer attention cache for one rollout."""
    cache = []
    for layer in transformer.layers:
        heads = layer.self_attn.num_heads
        shape = (embedded.shape[0], heads, 3 * length, embedded.shape[-1] // heads)
        cache.append((embedded.new_empty(shape), embedded.new_empty(shape)))

    def append(token, position):
        hidden = token + positions[position]
        for layer, (keys, values) in zip(transformer.layers, cache):
            attn = layer.self_attn
            qkv = F.linear(layer.norm1(hidden), attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = qkv.unflatten(-1, (3, attn.num_heads, -1)).unbind(dim=1)
            keys[:, :, position] = k
            values[:, :, position] = v
            context = F.scaled_dot_product_attention(
                q.unsqueeze(-2), keys[:, :, :position + 1], values[:, :, :position + 1],
            ).flatten(1)
            hidden = hidden + attn.out_proj(context)
            hidden = hidden + layer.linear2(layer.activation(layer.linear1(layer.norm2(hidden))))
        return transformer.norm(hidden)

    return append


class SCT(nn.Module):
    """Train on local observations and supervised ego/opponent actions.

    Observations have shape (batch, time, observation_dim). Discrete actions
    use integer class indices. Continuous actions are vectors in [-1, 1].
    Multiple continuous opponents can be represented by one concatenated
    action vector. Create one model per ego agent or share weights across
    agents with matching observation and action dimensions.
    """

    def __init__(
        self, observation_dim, action_dim, opponent_action_dim, *,
        discrete=False, opponent_discrete=None, context_length=20,
        hidden_dim=128, layers=3, heads=1,
    ):
        super().__init__()
        if min(observation_dim, action_dim, opponent_action_dim, context_length) < 1:
            raise ValueError("Observation, action, and context sizes must be positive")
        self.context_length = context_length
        self.action_dim = action_dim
        self.opponent_action_dim = opponent_action_dim
        self.discrete = discrete
        self.opponent_discrete = discrete if opponent_discrete is None else opponent_discrete
        self.observation_embedding = nn.Linear(observation_dim, hidden_dim)
        self.belief_embedding = nn.Linear(opponent_action_dim, hidden_dim)
        self.action_embedding = nn.Linear(action_dim, hidden_dim)
        self.positions = nn.Embedding(3 * context_length, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim, heads, dim_feedforward=4 * hidden_dim, dropout=0.0,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(hidden_dim), enable_nested_tensor=False,
        )
        self.belief_head = nn.Linear(hidden_dim, opponent_action_dim)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def _last_hidden(self, tokens):
        sequence = torch.stack(tokens, dim=1)
        positions = torch.arange(sequence.shape[1], device=sequence.device)
        mask = positions[None, :] > positions[:, None]
        return self.transformer(sequence + self.positions(positions), mask=mask)[:, -1]

    @staticmethod
    def _token(prediction, discrete):
        prediction = prediction.detach()
        if discrete:
            return F.one_hot(prediction.argmax(dim=-1), prediction.shape[-1]).to(prediction)
        return prediction

    def _predict(self, tokens, observation):
        tokens.append(observation)
        belief = self.belief_head(self._last_hidden(tokens))
        if not self.opponent_discrete:
            belief = belief.tanh()
        tokens.append(self.belief_embedding(self._token(belief, self.opponent_discrete)))
        action = self.action_head(self._last_hidden(tokens))
        if not self.discrete:
            action = action.tanh()
        tokens.append(self.action_embedding(self._token(action, self.discrete)))
        return action, belief

    def forward(self, observations):
        if observations.ndim != 3 or not 1 <= observations.shape[1] <= self.context_length:
            raise ValueError("Expected (batch, time, observation_dim) within context length")
        embedded = self.observation_embedding(observations)
        actions, beliefs = self._generate_tokens(embedded)
        # The generated values are fixed targets for the first-order gradient.
        # Re-encode every position in one causal pass so backward retains one graph.
        tokens = torch.stack((embedded, self.belief_embedding(beliefs), self.action_embedding(actions)), dim=2)
        tokens = tokens.flatten(1, 2)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.transformer(tokens + self.positions(positions), mask=positions[None] > positions[:, None])
        belief = self.belief_head(hidden[:, ::3])
        action = self.action_head(hidden[:, 1::3])
        return action if self.discrete else action.tanh(), belief if self.opponent_discrete else belief.tanh()

    @torch.no_grad()
    def _generate_tokens(self, embedded):
        """Cache earlier causal keys and values while generating detached tokens."""
        length = embedded.shape[1]
        append = cached_encoder(self.transformer, self.positions.weight, embedded, length)
        actions = []
        beliefs = []

        for time, observation in enumerate(embedded.unbind(1)):
            position = 3 * time
            belief = self.belief_head(append(observation, position))
            beliefs.append(self._token(belief if self.opponent_discrete else belief.tanh(), self.opponent_discrete))
            action = self.action_head(append(self.belief_embedding(beliefs[-1]), position + 1))
            actions.append(self._token(action if self.discrete else action.tanh(), self.discrete))
            if time + 1 < length:
                append(self.action_embedding(actions[-1]), position + 2)

        return torch.stack(actions, dim=1), torch.stack(beliefs, dim=1)

    def compute_loss(self, predictions, targets):
        """Sum the ego imitation and opponent belief-consistency losses."""
        actions, beliefs = predictions
        ego_targets, opponent_targets = targets
        return self._loss(actions, ego_targets, self.discrete) + self._loss(
            beliefs, opponent_targets, self.opponent_discrete,
        )

    @staticmethod
    def _loss(prediction, target, discrete):
        if discrete:
            return F.cross_entropy(prediction.flatten(0, 1), target.flatten())
        if prediction.shape != target.shape:
            raise ValueError("Continuous targets must match the prediction shape")
        return F.mse_loss(prediction, target)

    def prepare_batch(self, batch, *, agent, opponents):
        """Convert rollout windows to inputs and labels for train_offline.

        Pass one opponent for categorical labels, or an ordered sequence of
        opponents to concatenate continuous action vectors.
        """
        opponents = tuple(opponents)
        if not opponents or (self.opponent_discrete and len(opponents) != 1):
            raise ValueError("Supply opponents and use exactly one for categorical labels")
        parameter = self.observation_embedding.weight
        device, dtype = parameter.device, parameter.dtype

        def vector(value):
            return torch.as_tensor(value, dtype=dtype, device=device).flatten()

        def stack(extract):
            return torch.stack([
                torch.stack([extract(step) for step in window]) for window in batch
            ])

        def labels(value, discrete):
            if discrete:
                return torch.as_tensor(value, dtype=torch.long, device=device).reshape(())
            return vector(value)

        observations = stack(lambda step: vector(step["observations"][agent]))
        actions = stack(lambda step: labels(step["actions"][agent], self.discrete))
        if self.opponent_discrete:
            beliefs = stack(lambda step: labels(step["actions"][opponents[0]], True))
        else:
            beliefs = stack(lambda step: torch.cat([
                vector(step["actions"][opponent]) for opponent in opponents
            ]))
        return observations, (actions, beliefs)


class SCTPolicy:
    """Stateful inference for one agent. Call reset at the episode boundary."""

    def __init__(self, model):
        self.model = model
        self.history = deque(maxlen=model.context_length - 1)
        self.last_belief = None

    def reset(self):
        self.history.clear()
        self.last_belief = None

    @torch.no_grad()
    def act(self, observation):
        self.model.eval()
        parameter = self.model.observation_embedding.weight
        observation = torch.as_tensor(
            observation, device=parameter.device, dtype=parameter.dtype,
        ).reshape(1, -1)
        tokens = [token for step in self.history for token in step]
        action, belief = self.model._predict(tokens, self.model.observation_embedding(observation))
        self.history.append(tuple(tokens[-3:]))
        action, belief = action[0], belief[0]
        self.last_belief = (
            belief.argmax().item() if self.model.opponent_discrete else belief.cpu().numpy()
        )
        return action.argmax().item() if self.model.discrete else action.cpu().numpy()

    __call__ = act
