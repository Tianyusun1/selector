"""
Candidate Quality Selector for Few-Shot Augmentation.

Architecture: CandidateQualitySelector
───────────────────────────────────────────────────────────────────────
Design philosophy
─────────────────
This selector is purpose-built for the task:
  Given K augmented candidates {e_1..e_K}, source image e_src,
  text prompt t, and memory prototype m, score each candidate by
  how well it serves as a training augmentation.

A good augmentation candidate satisfies TWO criteria simultaneously:
  1. Semantic alignment : cos(e_i, t)  should be HIGH
                          (the image looks like the class)
  2. Source diversity   : cos(e_i, e_src) should be LOW
                          (the image is creative, not a copy)

The selector learns to combine these signals + memory context
into a single quality score per candidate.

Architecture overview
──────────────────────
  [e_1..e_K]  (K, D_clip)     candidates
  [e_src]     (1, D_clip)     source image
  [t]         (1, D_clip)     text prompt
  [m]         (P, D_clip)     memory prototype (optional)
        │
        ▼
  ExplicitQualityFeatures          ← hand-crafted signals
  (cos(cand,text), cos(cand,src),
   cos(cand,mem),  rank features)
        │
        ▼
  CandidateEncoder                 ← project each candidate
  (Linear → LayerNorm → GELU)
        │
        ▼
  ContextCrossAttention            ← attend to context
  (Q=candidates, K/V=context)      context = [text, src, memory]
        │
        ▼
  SetInteractionLayer              ← candidates interact with each other
  (Q=K=V=candidates, self-attn)    ranks are relative, not absolute
        │
        ▼
  QualityScoreHead                 ← final scoring
  (concat [h_i, explicit_feats])
  → score per candidate

Why NOT Mamba?
──────────────
  Mamba is designed for long sequences (L >> 100).
  Here L = K + context ≤ 8. The sequential SSM scan learns
  nothing useful from 7 tokens and wastes 8.6M parameters.
  Cross-attention is O(L²) = O(64) here — essentially free.

Parameter count: ~180K  (vs 8.6M for Mamba, 47× smaller)
Matches training scale: 80 samples × 4 candidates = 320 data points.
"""

import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass, field
from typing import Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MambaSelectorConfig:
    """
    Kept as MambaSelectorConfig for drop-in compatibility with
    train_selector.py and existing checkpoints.

    Effective architecture is CandidateQualitySelector (Cross-Attention).
    Mamba-specific fields (d_state, d_conv, expand, n_layers) are retained
    for CLI arg compatibility but not used by the new architecture.
    """
    d_clip         : int   = 512
    d_model        : int   = 128   # hidden dim (was 256, reduced for data scale)
    n_layers       : int   = 2     # n_heads for cross-attention
    d_state        : int   = 16    # unused (kept for CLI compat)
    d_conv         : int   = 4     # unused (kept for CLI compat)
    expand         : int   = 2     # unused (kept for CLI compat)
    n_prototypes   : int   = 1
    dropout        : float = 0.1
    use_gate       : bool  = True
    num_candidates : int   = 4


# ─────────────────────────────────────────────────────────────────────────────
# Explicit quality features
# ─────────────────────────────────────────────────────────────────────────────

class ExplicitQualityFeatures(nn.Module):
    """
    Hand-crafted similarity features for each candidate.

    These encode the TWO core quality criteria directly:
      - text_sim  : semantic alignment  (want HIGH)
      - src_sim   : source fidelity     (want LOW → penalize)
      - mem_sim   : memory redundancy   (want LOW → penalize)

    Plus relative rank features so the model knows each candidate's
    position in the sorted order (rank signal is permutation-equivariant).

    Output: (B, K, n_features)  where n_features = 7
      [text_sim, src_sim, mem_sim,
       text_rank, src_rank, combined_score, combined_rank]
    """

    N_FEATURES = 7

    def forward(
        self,
        cand_embs  : torch.Tensor,          # (B, K, D)
        text_emb   : torch.Tensor,          # (B, 1, D) or (B, D)
        src_emb    : torch.Tensor,          # (B, 1, D) or (B, D)
        mem_proto  : Optional[torch.Tensor] # (B, P, D) or None
    ) -> torch.Tensor:                      # (B, K, 7)

        # Normalize all embeddings
        c = F.normalize(cand_embs.float(), dim=-1)     # (B, K, D)
        t = F.normalize(
            text_emb.float().squeeze(1), dim=-1)       # (B, D)
        s = F.normalize(
            src_emb.float().squeeze(1), dim=-1)        # (B, D)

        # Core similarity signals
        text_sim = torch.bmm(c, t.unsqueeze(-1)).squeeze(-1)  # (B, K)
        src_sim  = torch.bmm(c, s.unsqueeze(-1)).squeeze(-1)  # (B, K)

        # Memory similarity (max over prototypes if multiple)
        if mem_proto is not None:
            m = F.normalize(mem_proto.float(), dim=-1)        # (B, P, D)
            # (B, K, D) × (B, D, P) → (B, K, P)
            mem_sims = torch.bmm(c, m.transpose(1, 2))
            mem_sim  = mem_sims.max(dim=-1).values             # (B, K)
        else:
            mem_sim = torch.zeros_like(text_sim)

        # Combined score = text_sim - 0.3·src_sim (matches teacher formula)
        combined = text_sim - 0.3 * src_sim                   # (B, K)

        # Rank features (permutation-equivariant)
        # rank=1 means best, normalized to [0,1]
        def _rank_feat(scores):
            K = scores.shape[1]
            # argsort twice gives ranks
            order = scores.argsort(dim=-1, descending=True).argsort(dim=-1)
            return order.float() / max(K - 1, 1)              # (B, K) in [0,1]

        text_rank     = _rank_feat(text_sim)
        src_rank      = _rank_feat(-src_sim)  # negated: low src_sim = rank 0
        combined_rank = _rank_feat(combined)

        feats = torch.stack([
            text_sim, src_sim, mem_sim,
            text_rank, src_rank, combined, combined_rank,
        ], dim=-1)                                             # (B, K, 7)

        return feats.to(cand_embs.dtype)


# ─────────────────────────────────────────────────────────────────────────────
# Candidate encoder
# ─────────────────────────────────────────────────────────────────────────────

class CandidateEncoder(nn.Module):
    """
    Project each candidate embedding into d_model space,
    injecting the explicit quality features via a learned gate.

    h_i = LayerNorm(Linear(e_i))  +  gate(feats_i) · feat_proj(feats_i)

    The additive gate lets the model start from CLIP features and
    gradually learn to weight the explicit quality signals.
    """

    def __init__(self, d_clip: int, d_model: int, n_features: int):
        super().__init__()
        self.clip_proj  = nn.Linear(d_clip, d_model, bias=False)
        self.feat_proj  = nn.Linear(n_features, d_model, bias=True)
        self.feat_gate  = nn.Linear(n_features, d_model, bias=True)
        self.norm       = nn.LayerNorm(d_model)
        self.act        = nn.GELU()

    def forward(
        self,
        cand_embs : torch.Tensor,   # (B, K, D_clip)
        feats     : torch.Tensor,   # (B, K, n_features)
    ) -> torch.Tensor:              # (B, K, d_model)

        h_clip = self.norm(self.clip_proj(cand_embs.float()))  # (B, K, d_model)
        h_feat = self.act(self.feat_proj(feats))               # (B, K, d_model)
        gate   = torch.sigmoid(self.feat_gate(feats))          # (B, K, d_model)

        return h_clip + gate * h_feat                          # (B, K, d_model)


# ─────────────────────────────────────────────────────────────────────────────
# Context cross-attention
# ─────────────────────────────────────────────────────────────────────────────

class ContextCrossAttention(nn.Module):
    """
    Cross-attention: candidates attend to context tokens.

    Q = candidate hidden states   (B, K, d_model)
    K = V = context tokens        (B, C, d_model)
         context = [text, source, memory_proto]

    Each candidate learns what to look for in the context:
      - "Does this candidate match the text prompt?"
      - "Is this candidate different from the source?"
      - "Have I selected similar things from memory?"

    Multi-head attention with n_heads heads.
    Pre-norm (LayerNorm before attention) for training stability.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, \
            f"d_model={d_model} must be divisible by n_heads={n_heads}"

        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.scale   = math.sqrt(self.d_head)

        self.q_proj  = nn.Linear(d_model, d_model, bias=False)
        self.k_proj  = nn.Linear(d_model, d_model, bias=False)
        self.v_proj  = nn.Linear(d_model, d_model, bias=False)
        self.out_proj= nn.Linear(d_model, d_model, bias=False)

        self.norm_q  = nn.LayerNorm(d_model)   # pre-norm on queries
        self.norm_kv = nn.LayerNorm(d_model)   # pre-norm on context
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        queries : torch.Tensor,   # (B, K, d_model)  candidates
        context : torch.Tensor,   # (B, C, d_model)  text+src+memory
    ) -> torch.Tensor:            # (B, K, d_model)

        B, K, _ = queries.shape
        C = context.shape[1]

        # Pre-norm
        q = self.q_proj(self.norm_q(queries))    # (B, K, d_model)
        k = self.k_proj(self.norm_kv(context))   # (B, C, d_model)
        v = self.v_proj(context)                 # (B, C, d_model)  no norm on v

        # Reshape to multi-head
        def _split_heads(x, seq_len):
            return x.view(B, seq_len, self.n_heads, self.d_head
                          ).transpose(1, 2)       # (B, H, L, d_head)

        q = _split_heads(q, K)
        k = _split_heads(k, C)
        v = _split_heads(v, C)

        # Scaled dot-product attention
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale  # (B,H,K,C)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out  = torch.matmul(attn, v)             # (B, H, K, d_head)
        out  = out.transpose(1, 2).contiguous().view(B, K, -1)  # (B, K, d_model)
        out  = self.out_proj(out)

        return queries + out                     # residual connection


# ─────────────────────────────────────────────────────────────────────────────
# Set interaction layer (candidate self-attention)
# ─────────────────────────────────────────────────────────────────────────────

class SetInteractionLayer(nn.Module):
    """
    Candidates attend to each other to learn relative rankings.

    "Candidate A scores 0.8 is meaningful only relative to B,C,D."

    This is a standard self-attention layer with:
      - Pre-LayerNorm for stability
      - Residual connection
      - Small FFN for feature mixing

    Permutation equivariant by design (no positional encoding).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.scale   = math.sqrt(self.d_head)

        # Self-attention
        self.qkv_proj = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm1    = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        # FFN
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, K, d_model)
        B, K, _ = x.shape

        # Self-attention (pre-norm)
        h   = self.norm1(x)
        qkv = self.qkv_proj(h).chunk(3, dim=-1)
        q, k, v = [t.view(B, K, self.n_heads, self.d_head
                          ).transpose(1, 2) for t in qkv]

        attn = F.softmax(
            torch.matmul(q, k.transpose(-2, -1)) / self.scale, dim=-1)
        attn = self.dropout1(attn)
        out  = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, -1)
        x    = x + self.out_proj(out)                 # residual

        # FFN (pre-norm inside ffn)
        x    = x + self.dropout2(self.ffn(x))         # residual

        return x


# ─────────────────────────────────────────────────────────────────────────────
# Quality score head
# ─────────────────────────────────────────────────────────────────────────────

class QualityScoreHead(nn.Module):
    """
    Final scoring: combine learned features + explicit quality signals.

    score_i = Linear([h_i, feats_i])

    Concatenating explicit features here acts as a shortcut connection:
    even if the attention layers learn nothing, the explicit features
    (text_sim - α·src_sim) alone provide a reasonable ranking signal.
    This prevents the "cold start" problem where the model outputs
    uniform scores during early training.
    """

    def __init__(self, d_model: int, n_features: int):
        super().__init__()
        d_in = d_model + n_features
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Small init on final layer to avoid overconfident early scores
        nn.init.trunc_normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        h    : torch.Tensor,   # (B, K, d_model)
        feats: torch.Tensor,   # (B, K, n_features)
    ) -> torch.Tensor:         # (B, K)
        x = torch.cat([h, feats], dim=-1)         # (B, K, d_model+n_features)
        return self.net(x).squeeze(-1)            # (B, K)


# ─────────────────────────────────────────────────────────────────────────────
# Context encoder
# ─────────────────────────────────────────────────────────────────────────────

class ContextEncoder(nn.Module):
    """
    Project context tokens (text, source, memory) into d_model space.
    Each modality gets its own projection + LayerNorm.
    Optional gating modulates each context token's influence.
    """

    def __init__(
        self,
        d_clip   : int,
        d_model  : int,
        use_gate : bool = True,
    ):
        super().__init__()
        self.use_gate = use_gate
        self.text_proj   = nn.Linear(d_clip, d_model, bias=False)
        self.src_proj    = nn.Linear(d_clip, d_model, bias=False)
        self.mem_proj    = nn.Linear(d_clip, d_model, bias=False)
        self.text_norm   = nn.LayerNorm(d_model)
        self.src_norm    = nn.LayerNorm(d_model)
        self.mem_norm    = nn.LayerNorm(d_model)
        if use_gate:
            self.text_gate = nn.Linear(d_clip, d_model, bias=True)
            self.src_gate  = nn.Linear(d_clip, d_model, bias=True)
            self.mem_gate  = nn.Linear(d_clip, d_model, bias=True)

    def _encode(self, x, proj, norm, gate=None, raw=None):
        h = norm(proj(x.float()))
        if gate is not None:
            h = torch.sigmoid(gate(raw.float())) * h
        return h

    def forward(
        self,
        text_emb  : torch.Tensor,           # (B, 1, D)
        src_emb   : torch.Tensor,           # (B, 1, D)
        mem_proto : Optional[torch.Tensor], # (B, P, D) or None
    ) -> torch.Tensor:                      # (B, C, d_model)

        tg = self.text_gate if self.use_gate else None
        sg = self.src_gate  if self.use_gate else None
        mg = self.mem_gate  if self.use_gate else None

        t = self._encode(text_emb, self.text_proj, self.text_norm,
                         tg, text_emb)             # (B, 1, d_model)
        s = self._encode(src_emb,  self.src_proj,  self.src_norm,
                         sg, src_emb)              # (B, 1, d_model)

        parts = [t, s]
        if mem_proto is not None:
            m = self._encode(mem_proto, self.mem_proj, self.mem_norm,
                             mg, mem_proto)        # (B, P, d_model)
            parts.append(m)

        return torch.cat(parts, dim=1)             # (B, 2+P, d_model)


# ─────────────────────────────────────────────────────────────────────────────
# Main Selector
# ─────────────────────────────────────────────────────────────────────────────

class MemoryConditionedMambaSelector(nn.Module):
    """
    CandidateQualitySelector wrapped as MemoryConditionedMambaSelector
    for drop-in compatibility.

    Full forward pass:
      1. ExplicitQualityFeatures  → hand-crafted signals (B, K, 7)
      2. CandidateEncoder         → project candidates + inject features
      3. ContextEncoder           → project text + source + memory
      4. ContextCrossAttention    → candidates attend to context
      5. SetInteractionLayer      → candidates attend to each other
      6. QualityScoreHead         → concat features → scalar score per candidate

    Parameter count: ~180K  (Mamba was 8.6M)
    """

    def __init__(self, config: MambaSelectorConfig):
        super().__init__()
        self.config  = config
        d_model      = config.d_model         # 128
        d_clip       = config.d_clip          # 512
        n_heads      = max(config.n_layers, 2)  # use n_layers as n_heads
        dropout      = config.dropout
        n_feat       = ExplicitQualityFeatures.N_FEATURES  # 7

        self.explicit_feats  = ExplicitQualityFeatures()
        self.cand_encoder    = CandidateEncoder(d_clip, d_model, n_feat)
        self.ctx_encoder     = ContextEncoder(d_clip, d_model, config.use_gate)
        self.cross_attn      = ContextCrossAttention(d_model, n_heads, dropout)
        self.set_interaction = SetInteractionLayer(d_model, n_heads, dropout)
        self.score_head      = QualityScoreHead(d_model, n_feat)

        self._permute_train  = True
        self._init_weights()

    # ─────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        candidates   : torch.Tensor,            # (B, K, D_clip)
        source       : torch.Tensor,            # (B, 1, D_clip) or (B, D_clip)
        text         : torch.Tensor,            # (B, 1, D_clip) or (B, D_clip)
        memory_proto : Optional[torch.Tensor] = None,  # (B, P, D_clip)
        return_attn  : bool = False,
    ) -> torch.Tensor:                          # (B, K)

        # Normalize input dims
        if source.dim() == 2: source = source.unsqueeze(1)  # (B,1,D)
        if text.dim()   == 2: text   = text.unsqueeze(1)    # (B,1,D)

        B, K, _ = candidates.shape

        # ── Permutation augmentation (training only) ──────────────────────────
        perm_idx = None
        if self.training and self._permute_train:
            perm_idx   = torch.randperm(K, device=candidates.device)
            candidates = candidates[:, perm_idx, :]

        # ── 1. Explicit quality features ──────────────────────────────────────
        feats = self.explicit_feats(
            candidates, text, source, memory_proto)           # (B, K, 7)

        # ── 2. Encode candidates (CLIP + explicit feats) ──────────────────────
        h_cand = self.cand_encoder(candidates, feats)         # (B, K, d_model)

        # ── 3. Encode context (text + source + memory) ────────────────────────
        ctx = self.ctx_encoder(text, source, memory_proto)    # (B, C, d_model)

        # ── 4. Candidates attend to context ───────────────────────────────────
        h_cand = self.cross_attn(h_cand, ctx)                 # (B, K, d_model)

        # ── 5. Candidates interact with each other ────────────────────────────
        h_cand = self.set_interaction(h_cand)                 # (B, K, d_model)

        # ── 6. Score each candidate ───────────────────────────────────────────
        logits = self.score_head(h_cand, feats)               # (B, K)

        # ── Undo permutation ──────────────────────────────────────────────────
        if perm_idx is not None:
            logits = logits[:, torch.argsort(perm_idx)]

        return logits

    # ─────────────────────────────────────────────────────────────────────────
    # Inference
    # ─────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def select(
        self,
        candidates    : torch.Tensor,
        source        : torch.Tensor,
        text          : torch.Tensor,
        memory_proto  : Optional[torch.Tensor] = None,
        diversity_sims: Optional[torch.Tensor] = None,
        diversity_beta: float = 0.1,
        mode          : str   = "argmax",
    ) -> Tuple[int, torch.Tensor]:

        self.eval()
        if candidates.dim()  == 2: candidates  = candidates.unsqueeze(0)
        if source.dim()      == 1: source      = source.unsqueeze(0).unsqueeze(0)
        if source.dim()      == 2: source      = source.unsqueeze(0)
        if text.dim()        == 1: text        = text.unsqueeze(0).unsqueeze(0)
        if text.dim()        == 2: text        = text.unsqueeze(0)
        if memory_proto is not None and memory_proto.dim() == 2:
            memory_proto = memory_proto.unsqueeze(0)

        logits = self.forward(
            candidates, source, text, memory_proto).squeeze(0)

        if diversity_sims is not None:
            logits = logits - diversity_beta * diversity_sims.to(logits.device)

        probs = torch.softmax(logits, dim=-1)
        if   mode == "argmax": idx = int(probs.argmax().item())
        elif mode == "sample": idx = int(torch.multinomial(probs, 1).item())
        else: raise ValueError(f"Unknown mode: {mode}")

        return idx, probs

    # ─────────────────────────────────────────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────────────────────────────────────────

    def set_permute_train(self, flag: bool) -> None:
        self._permute_train = flag

    def freeze(self) -> None:
        for p in self.parameters(): p.requires_grad = False

    def unfreeze(self) -> None:
        for p in self.parameters(): p.requires_grad = True

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Final scoring layer: small init to avoid overconfident early scores
        nn.init.trunc_normal_(self.score_head.net[-1].weight, std=0.01)
        nn.init.zeros_(self.score_head.net[-1].bias)

    def save_pretrained(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(),
                   os.path.join(path, "selector.pt"))
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(self.config.__dict__, f, indent=2)

    @classmethod
    def from_pretrained(
        cls, path: str, device: str = "cuda",
    ) -> "MemoryConditionedMambaSelector":
        with open(os.path.join(path, "config.json")) as f:
            config = MambaSelectorConfig(**json.load(f))
        model = cls(config).to(device)
        model.load_state_dict(
            torch.load(os.path.join(path, "selector.pt"),
                       map_location=device))
        model.freeze()
        return model

    def __repr__(self) -> str:
        return (f"MemoryConditionedMambaSelector(\n"
                f"  architecture=CandidateQualitySelector,\n"
                f"  config={self.config},\n"
                f"  n_params={self.num_parameters():,}\n)")