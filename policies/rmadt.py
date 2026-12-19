"""Belief-regularized MADT from the Self-Confirming Transformer ablation.

Reference: https://openreview.net/pdf/3719ab70dd9aa0fd172347f547058493530f138b.pdf
"""

import math

import torch
from torch import nn

from .madt import MADT


class RMADT(MADT):
    """Learn an auxiliary opponent action prediction from controlled agents.

    The auxiliary head receives the concatenated observation representations.
    The controlled agents' action heads use those representations directly and
    do not take the opponent prediction as an input.
    """

    def __init__(
        self, observation_dims, action_dims, opponent_action_dim, *, hidden_dim=128,
        belief_weight=1.0, **kwargs,
    ):
        super().__init__(observation_dims, action_dims, hidden_dim=hidden_dim, **kwargs)
        if opponent_action_dim < 1:
            raise ValueError("opponent_action_dim must be positive")
        if not math.isfinite(belief_weight) or belief_weight < 0:
            raise ValueError("belief_weight must be finite and nonnegative")
        self.belief_weight = belief_weight
        self.belief_head = nn.Linear(len(self.action_dims) * hidden_dim, opponent_action_dim)

    def forward(self, inputs):
        hidden = self._encode(inputs)
        belief = self.belief_head(torch.cat(hidden, dim=-1))
        if not self.discrete:
            belief = belief.tanh()
        return self._action_predictions(hidden), belief

    def prepare_batch(self, windows, *, agent_keys=None, opponent_key=-1):
        """Prepare supervised actions and opponent action labels.

        Supply opponent_key for mapping-valued transitions. For sequences the
        opponent defaults to the final agent.
        """
        inputs, actions = super().prepare_batch(windows, agent_keys=agent_keys)
        (opponent,) = self._agent_actions(
            [[step["actions"] for step in window] for window in windows],
            (opponent_key,),
        )
        return inputs, (actions, opponent)

    def compute_loss(self, predictions, targets):
        actions, belief = predictions
        target_actions, opponent = targets
        return (
            super().compute_loss(actions, target_actions)
            + self.belief_weight * self._prediction_loss(belief, opponent)
        )
