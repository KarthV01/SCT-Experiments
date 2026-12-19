"""Offline Multi-Agent Decision Transformer for discrete and continuous actions.

Reference: https://arxiv.org/abs/2112.02845
This implementation uses PyTorch and the experiment's observation/action
sequences with a shared causal backbone and agent-specific input/output maps.
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class MADT(nn.Module):
    """Predict each agent's action from its observation and action history.

    Dimensions are specified in agent order. Inputs contain "observations"
    and "actions", each a tuple of tensors with batch and time axes first.
    Discrete actions are integer indices of shape (batch, time). Continuous
    actions have shape (batch, time, action_dim) and are normalized to [-1, 1].
    The output tuple contains discrete logits or normalized continuous actions.
    """

    def __init__(
        self, observation_dims, action_dims, *, discrete=False, context_length=20,
        hidden_dim=128, layers=3, heads=1, dropout=0.1,
    ):
        super().__init__()
        self.observation_dims = tuple(observation_dims)
        self.action_dims = tuple(action_dims)
        self.context_length = context_length
        self.discrete = discrete
        if not self.observation_dims or len(self.observation_dims) != len(self.action_dims):
            raise ValueError("Specify observation and action dimensions for the same agents")
        if min(*self.observation_dims, *self.action_dims, context_length, layers) < 1:
            raise ValueError("Dimensions, context length, and layers must be positive")
        self.observation_embeddings = nn.ModuleList(
            nn.Linear(size, hidden_dim) for size in self.observation_dims
        )
        action_embedding = nn.Embedding if discrete else nn.Linear
        self.action_embeddings = nn.ModuleList(
            action_embedding(size, hidden_dim) for size in self.action_dims
        )
        self.agent_embeddings = nn.Embedding(len(self.action_dims), hidden_dim)
        self.position_embeddings = nn.Embedding(2 * context_length, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim, heads, dim_feedforward=4 * hidden_dim, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=layers, norm=nn.LayerNorm(hidden_dim),
            enable_nested_tensor=False,
        )
        self.action_heads = nn.ModuleList(
            nn.Linear(hidden_dim, size) for size in self.action_dims
        )

    def _encode(self, inputs):
        observations = inputs["observations"]
        actions = inputs["actions"]
        if len(observations) != len(self.action_dims) or len(actions) != len(self.action_dims):
            raise ValueError("Inputs must contain observations and actions for each agent")
        batch_size, steps = observations[0].shape[:2]
        if not 1 <= steps <= self.context_length:
            raise ValueError("Input length must be within the configured context length")
        positions = torch.arange(2 * steps, device=observations[0].device)
        streams = []
        for agent, (observe, act) in enumerate(zip(self.observation_embeddings, self.action_embeddings)):
            observation_tokens = observe(observations[agent])
            action_tokens = act(actions[agent])
            tokens = torch.stack((observation_tokens, action_tokens), dim=2)
            tokens = tokens.reshape(batch_size, 2 * steps, -1)
            streams.append(tokens + self.position_embeddings(positions) + self.agent_embeddings.weight[agent])

        # Separate streams share weights and cannot attend to one another.
        # The observation at position 2*t cannot see its own action at 2*t+1.
        mask = positions.unsqueeze(0) > positions.unsqueeze(1)
        encoded = self.transformer(torch.cat(streams, dim=0), mask=mask)
        return tuple(agent[:, ::2] for agent in encoded.split(batch_size))

    def _action_predictions(self, hidden):
        predictions = tuple(head(states) for head, states in zip(self.action_heads, hidden))
        if self.discrete:
            return predictions
        return tuple(prediction.tanh() for prediction in predictions)

    def forward(self, inputs):
        return self._action_predictions(self._encode(inputs))

    def _agent_actions(self, actions, agents):
        dtype = torch.long if self.discrete else next(self.parameters()).dtype
        return tuple(
            torch.as_tensor(
                [[step[key] for step in window] for window in actions],
                dtype=dtype, device=self.agent_embeddings.weight.device,
            )
            for key in agents
        )

    def prepare_batch(self, windows, *, agent_keys=None):
        """Prepare full trajectory windows for training.offline.train_offline.

        Agent keys identify controlled agents in observation and action mappings.
        For sequence-valued transitions they default to successive indices.
        Vector observations must already be encoded as numerical features.
        """
        keys = tuple(range(len(self.action_dims))) if agent_keys is None else tuple(agent_keys)
        if len(keys) != len(self.action_dims):
            raise ValueError("Provide one key per controlled agent")
        parameter = self.agent_embeddings.weight
        observations = tuple(
            torch.as_tensor(
                [[step["observations"][key] for step in window] for window in windows],
                dtype=parameter.dtype, device=parameter.device,
            )
            for key in keys
        )
        actions = self._agent_actions([[step["actions"] for step in window] for window in windows], keys)
        return {"observations": observations, "actions": actions}, actions

    def _prediction_loss(self, prediction, target):
        if self.discrete:
            return F.cross_entropy(prediction.flatten(0, 1), target.flatten())
        return F.mse_loss(prediction, target)

    def compute_loss(self, predictions, targets):
        """Compute the mean supervised loss across the controlled agents."""
        return torch.stack([
            self._prediction_loss(prediction, target)
            for prediction, target in zip(predictions, targets)
        ]).mean()

    @torch.no_grad()
    def act(self, observation_history, action_history, *, agent_keys=None):
        """Predict from an episode history with one more observation than action.

        Pass histories in chronological order and call eval() for deterministic
        inference. Returns a tuple of Python action indices or action vectors.
        """
        if len(observation_history) != len(action_history) + 1:
            raise ValueError("Provide one more observation than action in the history")
        observations = observation_history[-self.context_length:]
        actions = action_history[len(observation_history) - len(observations):]
        keys = tuple(range(len(self.action_dims))) if agent_keys is None else tuple(agent_keys)
        placeholder = {
            key: 0 if self.discrete else [0.0] * size
            for key, size in zip(keys, self.action_dims)
        }
        padded_actions = [*actions, placeholder]
        inputs, _ = MADT.prepare_batch(
            self, [[
                {"observations": observation, "actions": action}
                for observation, action in zip(observations, padded_actions)
            ]], agent_keys=keys,
        )
        predictions = self._action_predictions(self._encode(inputs))
        if self.discrete:
            return tuple(int(prediction[0, -1].argmax()) for prediction in predictions)
        return tuple(prediction[0, -1].tolist() for prediction in predictions)

    def save(self, path):
        """Save weights for a model with the same constructor arguments."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path):
        """Restore weights into this model and enter evaluation mode."""
        device = self.agent_embeddings.weight.device
        self.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return self.eval()
