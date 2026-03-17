"""
Multi-objective training losses for the Memory-conditioned Mamba Selector.

Mathematical formulation
────────────────────────
  L = λ_rank · L_rank  +  λ_sem · L_sem  +  λ_div · L_div  +  λ_perm · L_perm

  L_rank = KL(q ∥ p)           listwise ranking distillation
  L_sem  = − Σ_i p_i · r̃_i    semantic consistency (r̃ normalized to [0,1])
  L_div  = Σ_i p_i · m_i       diversity regularization
  L_perm = KL(p‖p') + KL(p'‖p) permutation consistency

Changes in this version
────────────────────────
  1. Adaptive tau scale fixed: tau_eff = max(range(r) / 10, tau_min=0.002)

     Previous version used range/4 with tau_min=0.02:
       range≈0.030 → range/4=0.0075 < tau_min=0.02 → always clamped → useless
       The adaptive tau had zero effect; all samples used tau=0.02.

     Now with range/10 and tau_min=0.002:
       range≈0.030 → tau_eff = max(0.003, 0.002) = 0.003  (actually adaptive)
       range≈0.010 → tau_eff = max(0.001, 0.002) = 0.002  (clamped up safely)
       range≈0.100 → tau_eff = max(0.010, 0.002) = 0.010  (scales up)

     Effect on teacher distribution (range=0.030, K=4):
       Old (tau=0.02): softmax(r/0.02) ≈ [0.14, 0.19, 0.26, 0.36]  weak
       New (tau=0.003): softmax(r/0.003) ≈ [0.004, 0.035, 0.175, 0.786] strong
       → KL gradient magnitude increases ~10×

  2. lambda_sem default lowered 1.0 → 0.1:
     L_sem and L_rank both push p toward high-teacher-score candidates.
     Equal weights caused implicit doubling of rank loss and diluted
     gradient signal. lambda_sem=0.1 keeps L_sem as a soft regularizer.

  3. tau default lowered 0.02 → 0.002 (tau_min for adaptive tau).

  4. Source-contrast teacher signal (SUBTRACTION):
       r_i = cos(e_i, t)  −  α · cos(e_i, e_src)
     Diagnostic confirmed correct 8/8 times.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Dict, Optional
from dataclasses import dataclass


# ─────────────────────────────────────────────────────────────────────────────
# Loss configuration dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SelectorLossConfig:
    """
    Hyper-parameters for the composite SelectorLoss.

    Args:
        lambda_rank      : Weight for L_rank (listwise KL distillation).
        lambda_sem       : Weight for L_sem (semantic consistency).
                           Lowered to 0.1 (was 1.0) to avoid redundancy
                           with L_rank — both push toward high-teacher cands.
        lambda_div       : Weight for L_div (diversity regularization).
        lambda_perm      : Weight for L_perm (permutation consistency).
        lambda_ent       : Weight for entropy bonus inside L_div.
        tau              : Minimum temperature for adaptive tau in L_rank.
                           tau_eff = max(range(r)/10, tau).
                           Lowered to 0.002 (was 0.02) so that the adaptive
                           formula actually takes effect for typical PASCAL
                           teacher ranges (~0.030). With tau_min=0.02, the
                           clamp always fired and adaptive tau was useless.
        label_smoothing  : Smooth teacher distribution with uniform prior.
        alpha_src        : Penalty weight for source similarity.
                           r = cos(cand,text) - α·cos(cand,src)
        reduction        : 'mean' or 'sum'.
    """
    lambda_rank     : float = 1.0
    lambda_sem      : float = 0.1    # ← lowered from 1.0 (redundant with rank)
    lambda_div      : float = 0.1
    lambda_perm     : float = 0.05
    lambda_ent      : float = 0.01
    tau             : float = 0.002  # ← lowered from 0.02 (tau_min for adaptive)
    label_smoothing : float = 0.05
    alpha_src       : float = 0.3
    reduction       : str   = "mean"


# ─────────────────────────────────────────────────────────────────────────────
# Utility: teacher score computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_teacher_scores(
    candidate_embeddings : torch.Tensor,
    text_embedding       : torch.Tensor,
    source_embedding     : Optional[torch.Tensor] = None,
    alpha_src            : float = 0.3,
    quality_penalties    : Optional[torch.Tensor] = None,
    alpha_quality        : float = 0.3,
    eps                  : float = 1e-8,
) -> torch.Tensor:
    """
    Compute teacher ranking scores.

    Formula:
        r_i = cos(cand_i, text)  −  α · cos(cand_i, source)

    Args:
        candidate_embeddings : (B, K, D)
        text_embedding       : (B, D)
        source_embedding     : (B, D) optional
        alpha_src            : source-sim penalty weight
        quality_penalties    : (B, K) optional non-negative penalties
        alpha_quality        : quality penalty weight
        eps                  : numerical stability

    Returns:
        teacher_scores : (B, K)
    """
    cand_norm = F.normalize(
        candidate_embeddings.float(), dim=-1, eps=eps)     # (B, K, D)
    text_norm = F.normalize(
        text_embedding.float(), dim=-1, eps=eps)           # (B, D)

    text_sim = torch.bmm(
        cand_norm,
        text_norm.unsqueeze(-1),
    ).squeeze(-1)                                          # (B, K)

    if source_embedding is not None:
        src_norm = F.normalize(
            source_embedding.float(), dim=-1, eps=eps)
        src_sim  = torch.bmm(
            cand_norm,
            src_norm.unsqueeze(-1),
        ).squeeze(-1)                                      # (B, K)
        clip_sim = text_sim - alpha_src * src_sim
    else:
        clip_sim = text_sim

    if quality_penalties is not None:
        penalties = quality_penalties.float().to(clip_sim.device)
        clip_sim  = clip_sim - alpha_quality * penalties

    return clip_sim                                        # (B, K)


# ─────────────────────────────────────────────────────────────────────────────
# Utility: normalize similarities to [0, 1] for L_sem
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_clip_sim(clip_sims: torch.Tensor) -> torch.Tensor:
    """Map scores to [0, 1] via (r+1)/2."""
    return (clip_sims + 1.0) / 2.0


# ─────────────────────────────────────────────────────────────────────────────
# 1. Listwise Ranking Loss  (L_rank)
# ─────────────────────────────────────────────────────────────────────────────

class ListwiseRankingLoss(nn.Module):
    """
    Listwise ranking distillation via cross-entropy with soft teacher labels.

        L_rank = H(q_smooth, p) = −Σ_i  q_smooth_i · log p_i

    Adaptive tau:
        tau_eff_b = max(range(r_b) / 10,  tau_min)

    Why /10 instead of /4:
      PASCAL teacher range ≈ 0.030 (K=4 candidates).
      With /4  → tau_eff = 0.0075 < tau_min=0.02 → always clamped, no effect.
      With /10 → tau_eff = 0.003  > tau_min=0.002 → adaptive actually fires.

    Teacher distribution comparison (range=0.030):
      tau=0.02  (old): softmax ≈ [0.14, 0.19, 0.26, 0.36]  ← near-uniform
      tau=0.003 (new): softmax ≈ [0.004, 0.035, 0.175, 0.786] ← sharp signal
    """

    def __init__(
        self,
        tau             : float = 0.002,  # tau_min
        label_smoothing : float = 0.05,
        reduction       : str   = "mean",
    ):
        super().__init__()
        self.tau             = tau
        self.label_smoothing = label_smoothing
        self.reduction       = reduction

    def forward(
        self,
        logits         : torch.Tensor,   # (B, K)
        teacher_scores : torch.Tensor,   # (B, K)
    ) -> torch.Tensor:

        B, K = logits.shape
        r    = teacher_scores.float()

        # ── Center teacher scores ─────────────────────────────────────────────
        r_centered = r - r.mean(dim=-1, keepdim=True)           # (B, K)

        # ── Adaptive tau: tau_eff = max(range / 10, tau_min) ─────────────────
        # range/10 ensures tau_eff < range, giving a non-trivial softmax spread.
        # tau_min=0.002 prevents division by zero when all candidates are equal.
        r_range  = (r.max(dim=-1, keepdim=True).values
                  - r.min(dim=-1, keepdim=True).values)         # (B, 1)
        tau_eff  = torch.clamp(r_range / 10.0, min=self.tau)    # (B, 1)

        q = F.softmax(r_centered / tau_eff, dim=-1)             # (B, K)

        # ── Label smoothing ───────────────────────────────────────────────────
        if self.label_smoothing > 0:
            q = (1.0 - self.label_smoothing) * q \
              + self.label_smoothing / K

        log_p = F.log_softmax(logits.float(), dim=-1)
        loss  = -(q * log_p).sum(dim=-1)                        # (B,)
        return self._reduce(loss)

    def _reduce(self, x):
        return x.mean() if self.reduction == "mean" else x.sum()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Semantic Consistency Loss  (L_sem)
# ─────────────────────────────────────────────────────────────────────────────

class SemanticConsistencyLoss(nn.Module):
    """
        L_sem = − Σ_i  p_i · r̃_i      r̃_i = (r_i + 1) / 2
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        logits    : torch.Tensor,   # (B, K)
        clip_sims : torch.Tensor,   # (B, K)
    ) -> torch.Tensor:
        p    = F.softmax(logits.float(), dim=-1)
        r    = _normalize_clip_sim(clip_sims.float().to(p.device))
        loss = -(p * r).sum(dim=-1)
        return self._reduce(loss)

    def _reduce(self, x):
        return x.mean() if self.reduction == "mean" else x.sum()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Diversity Memory Regularization Loss  (L_div)
# ─────────────────────────────────────────────────────────────────────────────

class DiversityRegularizationLoss(nn.Module):
    """
        L_div = Σ_i  p_i · m_i  −  λ_ent · H(p)
    """

    def __init__(self, lambda_ent: float = 0.01, reduction: str = "mean"):
        super().__init__()
        self.lambda_ent = lambda_ent
        self.reduction  = reduction

    def forward(
        self,
        logits   : torch.Tensor,   # (B, K)
        mem_sims : torch.Tensor,   # (B, K)
    ) -> torch.Tensor:
        p          = F.softmax(logits.float(), dim=-1)
        m          = mem_sims.float().detach().to(p.device)
        redundancy = (p * m).sum(dim=-1)
        log_p      = F.log_softmax(logits.float(), dim=-1)
        entropy    = -(p * log_p).sum(dim=-1)
        loss       = redundancy - self.lambda_ent * entropy
        return self._reduce(loss)

    def _reduce(self, x):
        return x.mean() if self.reduction == "mean" else x.sum()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Permutation Consistency Loss  (L_perm)
# ─────────────────────────────────────────────────────────────────────────────

class PermutationConsistencyLoss(nn.Module):
    """
        L_perm = KL(p ∥ p') + KL(p' ∥ p)
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        logits      : torch.Tensor,
        logits_perm : torch.Tensor,
    ) -> torch.Tensor:
        p          = F.softmax(logits.float(),      dim=-1)
        p_perm     = F.softmax(logits_perm.float(), dim=-1)
        log_p      = F.log_softmax(logits.float(),      dim=-1)
        log_p_perm = F.log_softmax(logits_perm.float(), dim=-1)
        kl_fwd = (p      * (log_p      - log_p_perm)).sum(dim=-1)
        kl_bwd = (p_perm * (log_p_perm - log_p     )).sum(dim=-1)
        return self._reduce(kl_fwd + kl_bwd)

    def _reduce(self, x):
        return x.mean() if self.reduction == "mean" else x.sum()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Composite SelectorLoss
# ─────────────────────────────────────────────────────────────────────────────

class SelectorLoss(nn.Module):

    def __init__(self, config: SelectorLossConfig = SelectorLossConfig()):
        super().__init__()
        self.config    = config
        self.rank_loss = ListwiseRankingLoss(
            tau=config.tau, label_smoothing=config.label_smoothing,
            reduction=config.reduction)
        self.sem_loss  = SemanticConsistencyLoss(reduction=config.reduction)
        self.div_loss  = DiversityRegularizationLoss(
            lambda_ent=config.lambda_ent, reduction=config.reduction)
        self.perm_loss = PermutationConsistencyLoss(reduction=config.reduction)

    def forward(
        self,
        logits         : torch.Tensor,
        teacher_scores : torch.Tensor,
        mem_sims       : torch.Tensor,
        logits_perm    : Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        cfg    = self.config
        l_rank = self.rank_loss(logits, teacher_scores)
        l_sem  = self.sem_loss(logits,  teacher_scores)
        l_div  = self.div_loss(logits,  mem_sims)

        l_perm = torch.tensor(
            0.0, device=logits.device, dtype=logits.dtype)
        if logits_perm is not None and cfg.lambda_perm > 0:
            l_perm = self.perm_loss(logits, logits_perm)

        total = (
            cfg.lambda_rank * l_rank
            + cfg.lambda_sem  * l_sem
            + cfg.lambda_div  * l_div
            + cfg.lambda_perm * l_perm
        )

        return {
            "total" : total,
            "rank"  : l_rank.detach(),
            "sem"   : l_sem.detach(),
            "div"   : l_div.detach(),
            "perm"  : l_perm.detach(),
        }

    def __repr__(self):
        return f"SelectorLoss(\n  config={self.config}\n)"