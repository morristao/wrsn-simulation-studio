"""Unified policy-value network with a shared, cacheable WRSN encoder.

This is an opt-in Generation-0 research model.  It does not replace the
released independent ``ProposalPolicy`` and ``ValueCritic`` checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model as M


@dataclass(frozen=True)
class UnifiedStateCache:
    """Shared representation retained at an MCTS leaf."""

    sensor_embeddings: torch.Tensor
    state_embedding: torch.Tensor


class UnifiedPolicyValueNetwork(nn.Module):
    """One shared sensor encoder with candidate-policy and state-value heads."""

    def __init__(self, width: int = 64, heads: int = 4, zero_policy: bool = False):
        super().__init__()
        self.encoder = M._Encoder(width, heads)
        self.candidate = nn.Linear(M.CAND_DIM, width)
        self.candidate_sensor = nn.Linear(M.CAND_SENSOR_DIM, width)
        self.null_recipient = nn.Parameter(torch.zeros(width))
        self.policy_head = nn.Sequential(
            nn.Linear(width * 4, width), nn.ReLU(), nn.Linear(width, 1)
        )
        self.value_head = nn.Sequential(
            nn.Linear(width * 2, width), nn.ReLU(), nn.Linear(width, 1)
        )
        if zero_policy:
            nn.init.zeros_(self.policy_head[-1].weight)
            nn.init.zeros_(self.policy_head[-1].bias)

    def encode(self, state_features: dict[str, torch.Tensor]) -> UnifiedStateCache:
        sensors, state = self.encoder(state_features)
        return UnifiedStateCache(sensors, state)

    def value_from_cache(self, cache: UnifiedStateCache) -> torch.Tensor:
        pooled = torch.cat((cache.sensor_embeddings.mean(0), cache.state_embedding), 0)
        return torch.sigmoid(self.value_head(pooled)).squeeze(-1)

    def policy_logits_from_cache(
        self,
        cache: UnifiedStateCache,
        candidate_features: dict[str, torch.Tensor],
        chunk: int = 256,
    ) -> torch.Tensor:
        output = []
        count = candidate_features["candidate"].shape[0]
        for start in range(0, count, chunk):
            section = slice(start, min(start + chunk, count))
            relation = (
                cache.sensor_embeddings[None]
                + self.candidate_sensor(candidate_features["candidate_sensor"][section])
            )
            mask = candidate_features["candidate_sensor_mask"][section]
            global_cross = relation.max(1).values
            local_max = relation.masked_fill(~mask[:, :, None], -1e9).max(1).values
            supported = mask.any(1)
            local = torch.where(
                supported[:, None], local_max, self.null_recipient.expand_as(local_max)
            )
            candidate = self.candidate(candidate_features["candidate"][section])
            output.append(self.policy_head(torch.cat((
                candidate,
                global_cross,
                local,
                cache.state_embedding.expand(candidate.shape[0], -1),
            ), 1)).squeeze(-1))
        return torch.cat(output, 0)

    def forward(
        self,
        state_features: dict[str, torch.Tensor],
        candidate_features: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor | UnifiedStateCache | None]:
        cache = self.encode(state_features)
        logits = None
        if candidate_features is not None:
            logits = self.policy_logits_from_cache(cache, candidate_features)
        return {"policy_logits": logits, "value": self.value_from_cache(cache), "cache": cache}

    def initialize_policy_branch(self, teacher: M.ProposalPolicy) -> None:
        """Exactly copy the old policy function into the unified policy branch.

        The value head remains independently initialized because the old critic
        head is coupled to a different encoder.  Its function must be distilled.
        """
        self.encoder.load_state_dict(teacher.enc.state_dict())
        self.candidate.load_state_dict(teacher.cand.state_dict())
        self.candidate_sensor.load_state_dict(teacher.cs.state_dict())
        self.null_recipient.data.copy_(teacher.null.data)
        self.policy_head.load_state_dict(teacher.head.state_dict())


def teacher_distillation_losses(
    student_policy_logits: torch.Tensor,
    student_value: torch.Tensor,
    teacher_policy_logits: torch.Tensor,
    teacher_value: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Policy KL plus value MSE for two-teacher functional distillation."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    teacher_distribution = torch.softmax(teacher_policy_logits / temperature, 0)
    student_log_distribution = torch.log_softmax(student_policy_logits / temperature, 0)
    policy = F.kl_div(
        student_log_distribution, teacher_distribution, reduction="sum"
    ) * (temperature ** 2)
    value = F.mse_loss(student_value, teacher_value)
    return {"policy_kl": policy, "value_mse": value}


__all__ = [
    "UnifiedPolicyValueNetwork",
    "UnifiedStateCache",
    "teacher_distillation_losses",
]
