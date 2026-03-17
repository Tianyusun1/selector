"""
Diversity Memory Bank for Class-conditional Coverage Constraint.

This module implements the DiversityMemory class, which maintains a 
per-class embedding bank to encourage coverage and suppress redundancy 
in generative data augmentation.

Key design choices:
  - Multiple similarity metrics (max / mean / topk-mean)
  - Multiple update strategies (FIFO / momentum / reservoir sampling)
  - Prototype extraction for Mamba Selector conditioning
  - Diversity statistics tracking for paper reporting
  - Full serialization support for offline training workflow
"""

import torch
import torch.nn.functional as F
import numpy as np

from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple, Union
from copy import deepcopy
import os
import json
import math


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def _l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize a tensor along the last dimension."""
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def _cosine_similarity_matrix(
        a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise cosine similarity between two sets of vectors.

    Args:
        a: (N, D)
        b: (M, D)
    Returns:
        sim: (N, M)  each entry = cos(a[i], b[j])
    """
    a = _l2_normalize(a)
    b = _l2_normalize(b)
    return torch.mm(a, b.t())


# ─────────────────────────────────────────────────────────────────────────────
# Similarity 策略枚举
# ─────────────────────────────────────────────────────────────────────────────

class SimilarityMode:
    """
    Defines how to aggregate per-class memory similarities.

    MAX      : maximum cosine similarity to any stored embedding
               → captures nearest-neighbor redundancy
    MEAN     : mean cosine similarity across all stored embeddings
               → captures average redundancy w.r.t. the distribution
    TOPK_MEAN: mean over top-K most similar embeddings
               → a soft compromise between MAX and MEAN
    """
    MAX      = "max"
    MEAN     = "mean"
    TOPK_MEAN = "topk_mean"


# ─────────────────────────────────────────────────────────────────────────────
# Update 策略枚举
# ─────────────────────────────────────────────────────────────────────────────

class UpdateMode:
    """
    Defines how the memory bank is updated when full.

    FIFO        : First-In-First-Out; evict the oldest embedding.
                  Simple and deterministic; suitable for offline training.
    MOMENTUM    : Exponential moving average update of a fixed-size bank.
                  Maintains a "smooth" prototype bank; inspired by MoCo.
    RESERVOIR   : Reservoir sampling; each new embedding has probability
                  bank_size / (total_seen) of replacing a random slot.
                  Guarantees an unbiased uniform sample from all seen data.
    """
    FIFO      = "fifo"
    MOMENTUM  = "momentum"
    RESERVOIR = "reservoir"


# ─────────────────────────────────────────────────────────────────────────────
# Core: DiversityMemory
# ─────────────────────────────────────────────────────────────────────────────

class DiversityMemory:
    """
    Per-class embedding memory bank for diversity-aware augmentation selection.

    This module is the implementation of the Class-conditional Diversity Memory
    (CDM) proposed in our paper. It maintains a fixed-capacity bank of 
    embedding vectors for each class seen during augmentation generation.
    The bank is used to:

      (1) Compute a diversity score/penalty for each augmentation candidate
          during selector inference (penalizing redundancy).
      (2) Provide a class prototype for conditioning the Mamba Selector.
      (3) Track diversity statistics (coverage, intra-class spread) for
          quantitative evaluation in the paper.

    Args:
        embedding_dim  : Dimensionality of the stored embeddings (e.g., 768
                         for CLIP ViT-L/14 or 512 for CLIP ViT-B/32).
        bank_size      : Maximum number of embeddings stored per class.
        similarity_mode: How to compute similarity to the bank.
                         One of SimilarityMode.{MAX, MEAN, TOPK_MEAN}.
        update_mode    : How to update the bank when full.
                         One of UpdateMode.{FIFO, MOMENTUM, RESERVOIR}.
        topk           : Used only when similarity_mode == TOPK_MEAN.
        momentum       : Used only when update_mode == MOMENTUM; controls
                         the EMA decay rate (higher → slower update).
        device         : Torch device for embedding tensors.

    Example:
        >>> memory = DiversityMemory(embedding_dim=512, bank_size=100)
        >>> memory.push("dog", some_embedding)
        >>> score = memory.similarity("dog", candidate_embedding)
    """

    def __init__(
        self,
        embedding_dim   : int   = 512,
        bank_size       : int   = 100,
        similarity_mode : str   = SimilarityMode.MAX,
        update_mode     : str   = UpdateMode.FIFO,
        topk            : int   = 5,
        momentum        : float = 0.99,
        device          : str   = "cuda",
    ):
        self.embedding_dim   = embedding_dim
        self.bank_size       = bank_size
        self.similarity_mode = similarity_mode
        self.update_mode     = update_mode
        self.topk            = topk
        self.momentum        = momentum
        self.device          = device

        # ── Primary storage ──────────────────────────────────────────────────
        # For FIFO / RESERVOIR: dict[class_name] -> deque of (bank_size, D) tensors
        # (We store individual normalized embeddings for flexible aggregation.)
        self._bank: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=bank_size))

        # For MOMENTUM: dict[class_name] -> (bank_size, D) tensor (fixed slots)
        self._momentum_bank : Dict[str, torch.Tensor] = {}
        self._momentum_ptr  : Dict[str, int]          = {}

        # ── Reservoir state (total seen per class) ────────────────────────────
        self._total_seen: Dict[str, int] = defaultdict(int)

        # ── Prototype cache (mean embedding per class, lazy-updated) ─────────
        self._prototype_cache : Dict[str, torch.Tensor] = {}
        self._prototype_dirty : Dict[str, bool]         = defaultdict(lambda: True)

        # ── Diversity statistics ───────────────────────────────────────────────
        # Accumulated for paper reporting
        self._stats: Dict[str, dict] = defaultdict(lambda: {
            "num_pushed"          : 0,
            "mean_sim_at_push"    : 0.0,   # avg sim-to-bank at push time
            "running_spread"      : 0.0,   # running avg pairwise distance
        })

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def push(
        self,
        class_name : str,
        embedding  : torch.Tensor,
        weight     : float = 1.0,
    ) -> None:
        """
        Add an embedding to the memory bank for the given class.

        The update behavior depends on self.update_mode:
          - FIFO      : append; deque automatically evicts oldest if full.
          - MOMENTUM  : EMA update of the nearest slot in the fixed bank.
          - RESERVOIR : replace a random slot with probability bank_size/n.

        Args:
            class_name : String key (e.g., metadata["name"]).
            embedding  : 1-D or 2-D tensor of shape (D,) or (1, D).
            weight     : Optional scalar weight (used in MOMENTUM mode to
                         modulate the EMA step size; default 1.0).
        """
        emb = self._prepare_embedding(embedding)  # → (1, D), normalized

        # ── Update statistics before modifying bank ───────────────────────────
        sim_at_push = self._similarity_to_bank(class_name, emb).item() \
            if self._bank_size(class_name) > 0 else 0.0

        n = self._stats[class_name]["num_pushed"]
        self._stats[class_name]["mean_sim_at_push"] = (
            self._stats[class_name]["mean_sim_at_push"] * n + sim_at_push
        ) / (n + 1)
        self._stats[class_name]["num_pushed"] += 1

        # ── Dispatch to update strategy ───────────────────────────────────────
        if self.update_mode == UpdateMode.FIFO:
            self._push_fifo(class_name, emb)

        elif self.update_mode == UpdateMode.MOMENTUM:
            self._push_momentum(class_name, emb, weight)

        elif self.update_mode == UpdateMode.RESERVOIR:
            self._push_reservoir(class_name, emb)

        else:
            raise ValueError(f"Unknown update_mode: {self.update_mode}")

        # Invalidate prototype cache for this class
        self._prototype_dirty[class_name] = True

        # Update running spread (avg pairwise distance within bank)
        self._update_running_spread(class_name)

    def similarity(
        self,
        class_name  : str,
        embedding   : torch.Tensor,
        mode        : Optional[str] = None,
    ) -> torch.Tensor:
        """
        Compute a scalar similarity score between a candidate embedding
        and the memory bank for the given class.

        Returns 0.0 if the bank is empty (no penalty for the first sample).

        Args:
            class_name : String class key.
            embedding  : Tensor of shape (D,) or (1, D).
            mode       : Override self.similarity_mode for this call.

        Returns:
            Scalar tensor on self.device representing the similarity
            (higher = more redundant = should be penalized more).
        """
        if self._bank_size(class_name) == 0:
            return torch.tensor(0.0, device=self.device)

        emb  = self._prepare_embedding(embedding)
        mode = mode or self.similarity_mode
        return self._similarity_to_bank(class_name, emb, mode=mode)

    def batch_similarity(
        self,
        class_name  : str,
        embeddings  : torch.Tensor,
        mode        : Optional[str] = None,
    ) -> torch.Tensor:
        """
        Compute similarity scores for a batch of K candidate embeddings.

        This is the primary entry point used by the Mamba Selector during
        both training (for L_div) and inference (for diversity re-ranking).

        Args:
            class_name : String class key.
            embeddings : Tensor of shape (K, D).
            mode       : Override similarity mode.

        Returns:
            Tensor of shape (K,) with per-candidate similarity scores.
        """
        if self._bank_size(class_name) == 0:
            return torch.zeros(
                embeddings.shape[0], device=self.device)

        mode = mode or self.similarity_mode
        embs = _l2_normalize(
            embeddings.to(self.device).float())    # (K, D)

        bank = self._get_bank_tensor(class_name)   # (B, D)

        # (K, B) pairwise cosine
        sim_matrix = torch.mm(embs, bank.t())

        if mode == SimilarityMode.MAX:
            return sim_matrix.max(dim=1).values   # (K,)

        elif mode == SimilarityMode.MEAN:
            return sim_matrix.mean(dim=1)          # (K,)

        elif mode == SimilarityMode.TOPK_MEAN:
            k = min(self.topk, bank.shape[0])
            topk_vals = sim_matrix.topk(
                k, dim=1).values                   # (K, k)
            return topk_vals.mean(dim=1)           # (K,)

        else:
            raise ValueError(f"Unknown similarity_mode: {mode}")

    def get_prototype(
        self,
        class_name : str,
        num_clusters: int = 1,
    ) -> Optional[torch.Tensor]:
        """
        Return a prototype (or multi-prototype) representation for a class.

        Used to condition the Mamba Selector on the current memory state
        without exposing the full bank (reduces input size).

        Args:
            class_name   : String class key.
            num_clusters : Number of prototypes to return.
                           1  → return the mean embedding (single prototype).
                           >1 → run k-means on the bank and return centroids.

        Returns:
            Tensor of shape (num_clusters, D), or None if bank is empty.
        """
        if self._bank_size(class_name) == 0:
            return None

        if num_clusters == 1:
            return self._get_single_prototype(class_name)

        else:
            return self._get_kmeans_prototypes(class_name, num_clusters)

    def get_diversity_score(
        self,
        class_name : str,
        embedding  : torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute a diversity score in [0, 1] for a candidate embedding.

        diversity_score = 1 - similarity_score
        Higher is better (more diverse / farther from existing samples).

        Useful for logging, visualization, or as an alternative formulation
        of the diversity loss.
        """
        return 1.0 - self.similarity(class_name, embedding)

    def coverage(self, class_name: str) -> float:
        """
        Estimate the coverage of the memory bank for a class.

        Coverage is defined as the mean pairwise distance between stored
        embeddings (higher = more spread out = better coverage).

        Returns:
            Float in [0, 1], or 0.0 if bank has fewer than 2 entries.
        """
        if self._bank_size(class_name) < 2:
            return 0.0

        bank = self._get_bank_tensor(class_name)  # (B, D)
        sim  = _cosine_similarity_matrix(bank, bank)

        # Mean of off-diagonal elements
        B     = bank.shape[0]
        mask  = ~torch.eye(B, dtype=torch.bool, device=self.device)
        mean_sim = sim[mask].mean().item()

        return float(1.0 - mean_sim)  # distance = 1 - similarity

    def get_stats(self, class_name: Optional[str] = None) -> dict:
        """
        Return diversity statistics for one class or all classes.

        These statistics are logged during training and used for
        quantitative evaluation in the paper (Table / Appendix).

        Returned keys per class:
          - num_pushed        : total number of pushes
          - mean_sim_at_push  : average similarity to bank at push time
                                (lower → we successfully avoid redundancy)
          - running_spread    : average pairwise distance within bank
                                (higher → better coverage)
          - current_bank_size : current number of stored embeddings
          - coverage          : coverage score (see self.coverage())
        """
        if class_name is not None:
            return self._get_class_stats(class_name)

        return {
            name: self._get_class_stats(name)
            for name in self._stats.keys()
        }

    def reset(self, class_name: Optional[str] = None) -> None:
        """
        Clear the memory bank (for one class or all classes).
        Useful between different seeds/experiments.
        """
        if class_name is not None:
            self._bank[class_name].clear()
            self._momentum_bank.pop(class_name, None)
            self._momentum_ptr.pop(class_name, None)
            self._prototype_cache.pop(class_name, None)
            self._prototype_dirty[class_name] = True
            self._total_seen[class_name] = 0
            self._stats[class_name] = {
                "num_pushed"       : 0,
                "mean_sim_at_push" : 0.0,
                "running_spread"   : 0.0,
            }
        else:
            self._bank.clear()
            self._momentum_bank.clear()
            self._momentum_ptr.clear()
            self._prototype_cache.clear()
            self._prototype_dirty.clear()
            self._total_seen.clear()
            self._stats.clear()

    def save(self, path: str) -> None:
        """
        Serialize the memory bank to disk.
        Saved as a .pt file containing all banks and statistics.

        Args:
            path : File path (e.g., "memory_pascal_seed0.pt").
        """
        os.makedirs(os.path.dirname(path), exist_ok=True) \
            if os.path.dirname(path) else None

        payload = {
            "embedding_dim"   : self.embedding_dim,
            "bank_size"       : self.bank_size,
            "similarity_mode" : self.similarity_mode,
            "update_mode"     : self.update_mode,
            "topk"            : self.topk,
            "momentum"        : self.momentum,
            # Convert deques to lists of tensors for serialization
            "bank"            : {
                k: list(v) for k, v in self._bank.items()},
            "momentum_bank"   : self._momentum_bank,
            "momentum_ptr"    : self._momentum_ptr,
            "total_seen"      : dict(self._total_seen),
            "stats"           : dict(self._stats),
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: str = "cuda") -> "DiversityMemory":
        """
        Deserialize a DiversityMemory instance from disk.

        Args:
            path   : File path produced by self.save().
            device : Device to load tensors onto.

        Returns:
            A fully restored DiversityMemory instance.
        """
        payload = torch.load(path, map_location=device)

        obj = cls(
            embedding_dim   = payload["embedding_dim"],
            bank_size       = payload["bank_size"],
            similarity_mode = payload["similarity_mode"],
            update_mode     = payload["update_mode"],
            topk            = payload["topk"],
            momentum        = payload["momentum"],
            device          = device,
        )

        # Restore bank
        for k, v in payload["bank"].items():
            obj._bank[k] = deque(
                [t.to(device) for t in v],
                maxlen=payload["bank_size"])

        obj._momentum_bank = {
            k: v.to(device) 
            for k, v in payload["momentum_bank"].items()}
        obj._momentum_ptr  = payload["momentum_ptr"]
        obj._total_seen    = defaultdict(int, payload["total_seen"])
        obj._stats         = defaultdict(
            lambda: {"num_pushed": 0,
                     "mean_sim_at_push": 0.0,
                     "running_spread": 0.0},
            payload["stats"])

        # Rebuild prototype cache lazily
        for k in obj._bank:
            obj._prototype_dirty[k] = True

        return obj

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _prepare_embedding(
            self, embedding: torch.Tensor) -> torch.Tensor:
        """Normalize and move to device; output shape (1, D)."""
        emb = embedding.to(self.device).float()
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)               # (1, D)
        return _l2_normalize(emb)

    def _bank_size(self, class_name: str) -> int:
        if self.update_mode == UpdateMode.MOMENTUM:
            return self._momentum_bank[class_name].shape[0] \
                if class_name in self._momentum_bank else 0
        return len(self._bank[class_name])

    def _get_bank_tensor(self, class_name: str) -> torch.Tensor:
        """Return all stored embeddings as (B, D) tensor."""
        if self.update_mode == UpdateMode.MOMENTUM:
            return self._momentum_bank[class_name]
        # FIFO / RESERVOIR: stored as individual (1, D) tensors in deque
        return torch.cat(
            list(self._bank[class_name]), dim=0)  # (B, D)

    def _similarity_to_bank(
        self,
        class_name : str,
        emb        : torch.Tensor,    # (1, D)
        mode       : Optional[str] = None,
    ) -> torch.Tensor:
        """Internal scalar similarity computation."""
        mode = mode or self.similarity_mode
        bank = self._get_bank_tensor(class_name)   # (B, D)
        sim  = torch.mm(emb, bank.t()).squeeze(0)  # (B,)

        if mode == SimilarityMode.MAX:
            return sim.max()
        elif mode == SimilarityMode.MEAN:
            return sim.mean()
        elif mode == SimilarityMode.TOPK_MEAN:
            k = min(self.topk, sim.shape[0])
            return sim.topk(k).values.mean()
        else:
            raise ValueError(f"Unknown similarity_mode: {mode}")

    # ── Update strategy implementations ──────────────────────────────────────

    def _push_fifo(
            self, class_name: str, emb: torch.Tensor) -> None:
        """FIFO push: deque handles eviction automatically via maxlen."""
        self._bank[class_name].append(emb)         # (1, D)

    def _push_momentum(
        self,
        class_name : str,
        emb        : torch.Tensor,
        weight     : float = 1.0,
    ) -> None:
        """
        Momentum (EMA) update.

        On first push: initialize a (bank_size, D) matrix with the
        embedding broadcast to all slots (cold start).
        On subsequent pushes: update the slot nearest to the new embedding
        using exponential moving average.
        """
        emb_squeezed = emb.squeeze(0)  # (D,)

        if class_name not in self._momentum_bank:
            # Cold start: fill all slots with this embedding
            self._momentum_bank[class_name] = emb_squeezed.unsqueeze(
                0).expand(self.bank_size, -1).clone()
            self._momentum_ptr[class_name]  = 0
            return

        bank = self._momentum_bank[class_name]  # (B, D)

        # Find the nearest slot
        sims = torch.mv(bank, emb_squeezed)     # (B,)
        ptr  = sims.argmax().item()

        # EMA update of that slot
        m = self.momentum * (1.0 - weight * (1.0 - self.momentum))
        bank[ptr] = _l2_normalize(
            (m * bank[ptr] + (1.0 - m) * emb_squeezed).unsqueeze(0)
        ).squeeze(0)

        self._momentum_ptr[class_name] = (ptr + 1) % self.bank_size

    def _push_reservoir(
            self, class_name: str, emb: torch.Tensor) -> None:
        """
        Reservoir sampling update.

        Maintains an unbiased uniform sample over all embeddings seen so far.
        - If bank not full: always append.
        - If bank full: replace a random slot with probability bank_size / n.
        """
        n = self._total_seen[class_name]
        self._total_seen[class_name] += 1

        current = len(self._bank[class_name])

        if current < self.bank_size:
            self._bank[class_name].append(emb)
        else:
            # Replace with probability bank_size / (n+1)
            prob = self.bank_size / (n + 1)
            if np.random.random() < prob:
                # Convert deque to list, replace random index, restore
                bank_list   = list(self._bank[class_name])
                replace_idx = np.random.randint(0, self.bank_size)
                bank_list[replace_idx] = emb
                self._bank[class_name] = deque(
                    bank_list, maxlen=self.bank_size)

    # ── Prototype computation ─────────────────────────────────────────────────

    def _get_single_prototype(
            self, class_name: str) -> torch.Tensor:
        """Return mean-normalized prototype, shape (1, D)."""
        if not self._prototype_dirty[class_name] and \
                class_name in self._prototype_cache:
            return self._prototype_cache[class_name]

        bank  = self._get_bank_tensor(class_name)  # (B, D)
        proto = _l2_normalize(bank.mean(dim=0, keepdim=True))  # (1, D)

        self._prototype_cache[class_name] = proto
        self._prototype_dirty[class_name] = False

        return proto

    def _get_kmeans_prototypes(
        self,
        class_name   : str,
        num_clusters : int,
    ) -> torch.Tensor:
        """
        Return k-means centroids as multi-prototype representation.
        Shape: (num_clusters, D).

        Uses a lightweight CPU k-means (Lloyd's algorithm) with at most
        50 iterations. Falls back to single prototype if bank is too small.
        """
        bank = self._get_bank_tensor(class_name).cpu()  # (B, D)
        B    = bank.shape[0]

        if B <= num_clusters:
            # Pad with repeats if too few samples
            pad    = num_clusters - B
            bank   = torch.cat([bank, bank[:pad]], dim=0)
            B      = bank.shape[0]

        # Random init centroids
        idx       = torch.randperm(B)[:num_clusters]
        centroids = bank[idx].clone()  # (K, D)

        for _ in range(50):
            # Assignment
            sim    = torch.mm(
                _l2_normalize(bank),
                _l2_normalize(centroids).t())       # (B, K)
            labels = sim.argmax(dim=1)              # (B,)

            # Update
            new_centroids = torch.zeros_like(centroids)
            for k in range(num_clusters):
                mask = labels == k
                if mask.sum() > 0:
                    new_centroids[k] = bank[mask].mean(dim=0)
                else:
                    new_centroids[k] = centroids[k]

            new_centroids = _l2_normalize(new_centroids)

            if (new_centroids - centroids).norm() < 1e-4:
                break
            centroids = new_centroids

        return centroids.to(self.device)  # (num_clusters, D)

    # ── Statistics ────────────────────────────────────────────────────────────

    def _update_running_spread(self, class_name: str) -> None:
        """
        Update the running estimate of average pairwise distance in the bank.
        Uses an exponential moving average for efficiency (avoids O(B^2) each step).
        """
        if self._bank_size(class_name) < 2:
            return

        # Sample a small subset for efficiency (max 20 pairs)
        bank = self._get_bank_tensor(class_name)
        B    = bank.shape[0]
        idx  = torch.randperm(B)[:min(B, 20)]
        sub  = bank[idx]

        sim    = _cosine_similarity_matrix(sub, sub)
        mask   = ~torch.eye(
            sub.shape[0], dtype=torch.bool, device=self.device)
        spread = (1.0 - sim[mask]).mean().item()

        prev   = self._stats[class_name]["running_spread"]
        alpha  = 0.1  # EMA factor
        self._stats[class_name]["running_spread"] = \
            (1 - alpha) * prev + alpha * spread

    def _get_class_stats(self, class_name: str) -> dict:
        s = dict(self._stats[class_name])
        s["current_bank_size"] = self._bank_size(class_name)
        s["coverage"]          = self.coverage(class_name)
        return s

    # ─────────────────────────────────────────────────────────────────────────
    # Dunder helpers
    # ─────────────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        classes = list(self._stats.keys())
        return (
            f"DiversityMemory("
            f"embedding_dim={self.embedding_dim}, "
            f"bank_size={self.bank_size}, "
            f"similarity_mode='{self.similarity_mode}', "
            f"update_mode='{self.update_mode}', "
            f"classes={classes})"
        )

    def __len__(self) -> int:
        """Total number of embeddings stored across all classes."""
        return sum(self._bank_size(c) for c in self._bank)

    def __contains__(self, class_name: str) -> bool:
        return self._bank_size(class_name) > 0