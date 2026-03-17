"""
Selector package for the Propose-Select generative augmentation framework.

Modules:
  model  : CandidateQualitySelector (Cross-Attention, replaces Mamba).
  losses : Multi-objective training losses (L_rank, L_sem, L_div, L_perm).
"""

from semantic_aug.selector.model import (
    MambaSelectorConfig,
    MemoryConditionedMambaSelector,
    ExplicitQualityFeatures,
    CandidateEncoder,
    ContextEncoder,
    ContextCrossAttention,
    SetInteractionLayer,
    QualityScoreHead,
)

from semantic_aug.selector.losses import (
    SelectorLossConfig,
    SelectorLoss,
    compute_teacher_scores,
)

__all__ = [
    # model
    "MambaSelectorConfig",
    "MemoryConditionedMambaSelector",
    "ExplicitQualityFeatures",
    "CandidateEncoder",
    "ContextEncoder",
    "ContextCrossAttention",
    "SetInteractionLayer",
    "QualityScoreHead",
    # losses
    "SelectorLossConfig",
    "SelectorLoss",
    "compute_teacher_scores",
]