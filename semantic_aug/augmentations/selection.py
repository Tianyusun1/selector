"""
CandidateSelectionAugmentation: Propose-Select wrapper for generative
data augmentation.
"""

import os
import torch
import torch.nn.functional as F
import numpy as np

from PIL import Image
from typing import Optional, Tuple, Dict, Any, List

from semantic_aug.generative_augmentation import GenerativeAugmentation
from semantic_aug.augmentations.memory import (
    DiversityMemory, SimilarityMode, UpdateMode)
from semantic_aug.selector.model import (
    MemoryConditionedMambaSelector,
    MambaSelectorConfig,
)
from semantic_aug.selector.losses import compute_teacher_scores


# ─────────────────────────────────────────────────────────────────────────────
# CLIP model name → output dimension mapping
# ─────────────────────────────────────────────────────────────────────────────

_CLIP_DIMS = {
    "ViT-B/32" : 512,
    "ViT-B/16" : 512,
    "ViT-L/14" : 768,
}

# Default local path — override via clip_local_path argument
DEFAULT_CLIP_LOCAL_PATH = "/home/public/clip-vit"


# ─────────────────────────────────────────────────────────────────────────────
# CLIP encoder wrapper (frozen, shared across instances)
# Uses transformers.CLIPModel loaded from a local directory.
# ─────────────────────────────────────────────────────────────────────────────

class FrozenCLIPEncoder:
    """
    Lightweight wrapper around a frozen HuggingFace CLIPModel loaded
    entirely from a local directory (no internet required).

    Uses transformers.CLIPModel + CLIPProcessor.
    Singleton per (model_name, device) pair.

    Args:
        model_name  : Short CLIP variant name for dimension lookup,
                      one of "ViT-B/32", "ViT-B/16", "ViT-L/14".
        device      : Torch device string, e.g. "cuda" or "cpu".
        local_path  : Path to the local HuggingFace model directory.
                      Must contain config.json, pytorch_model.bin (or
                      model.safetensors), preprocessor_config.json, etc.
                      Defaults to DEFAULT_CLIP_LOCAL_PATH.
    """

    _instances: Dict[str, "FrozenCLIPEncoder"] = {}

    def __new__(
        cls,
        model_name : str = "ViT-B/32",
        device     : str = "cuda",
        local_path : Optional[str] = None,
    ) -> "FrozenCLIPEncoder":
        key = f"{model_name}_{device}"
        if key not in cls._instances:
            instance = super().__new__(cls)
            instance._initialized = False
            cls._instances[key] = instance
        return cls._instances[key]

    def __init__(
        self,
        model_name : str = "ViT-B/32",
        device     : str = "cuda",
        local_path : Optional[str] = None,
    ):
        if self._initialized:
            return

        from transformers import CLIPModel, CLIPProcessor

        # Resolve local path
        load_from = local_path if local_path is not None \
            else DEFAULT_CLIP_LOCAL_PATH

        # Validate the local directory exists and looks correct
        if not os.path.isdir(load_from):
            raise FileNotFoundError(
                f"[FrozenCLIPEncoder] Local CLIP path not found: "
                f"'{load_from}'. "
                f"Please download the model and place it there, or "
                f"pass clip_local_path= to FrozenCLIPEncoder."
            )
        required = ["config.json", "preprocessor_config.json"]
        missing  = [f for f in required
                    if not os.path.isfile(
                        os.path.join(load_from, f))]
        if missing:
            raise FileNotFoundError(
                f"[FrozenCLIPEncoder] Missing files in '{load_from}': "
                f"{missing}. "
                f"Make sure you downloaded the full model directory."
            )

        print(f"[FrozenCLIPEncoder] Loading {model_name} "
              f"from local path '{load_from}' ...")

        # Load processor and model strictly from local files
        self.processor = CLIPProcessor.from_pretrained(
            load_from,
            local_files_only = True,
        )
        self.model = CLIPModel.from_pretrained(
            load_from,
            local_files_only = True,
            torch_dtype      = torch.float32,
        ).to(device)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.device     = device
        self.model_name = model_name

        # Try to read d_clip from model config, fall back to table
        try:
            self.d_clip = self.model.config.projection_dim
        except Exception:
            self.d_clip = _CLIP_DIMS.get(model_name, 512)

        print(f"[FrozenCLIPEncoder] Ready. "
              f"d_clip={self.d_clip}, device={device}")

        self._initialized = True

    # ── Image encoding ────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        Encode a single PIL image → normalized CLIP embedding (D,).
        """
        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = self.processor(
            images         = image,
            return_tensors = "pt",
        )
        pixel_values = inputs["pixel_values"].to(self.device)
        emb = self.model.get_image_features(
            pixel_values=pixel_values)                    # (1, D)
        return F.normalize(
            emb.float(), dim=-1).squeeze(0)               # (D,)

    @torch.no_grad()
    def encode_images(
        self,
        images: List[Image.Image],
    ) -> torch.Tensor:
        """
        Encode a list of PIL images → normalized CLIP embeddings (K, D).
        """
        images = [img.convert("RGB") if img.mode != "RGB"
                  else img for img in images]

        inputs = self.processor(
            images         = images,
            return_tensors = "pt",
            padding        = True,
        )
        pixel_values = inputs["pixel_values"].to(self.device)
        embs = self.model.get_image_features(
            pixel_values=pixel_values)                    # (K, D)
        return F.normalize(embs.float(), dim=-1)          # (K, D)

    # ── Text encoding ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode_text(self, prompt: str) -> torch.Tensor:
        """
        Encode a text string → normalized CLIP embedding (D,).
        """
        inputs = self.processor(
            text           = [prompt],
            return_tensors = "pt",
            padding        = True,
            truncation     = True,
            max_length     = 77,
        )
        input_ids      = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        emb = self.model.get_text_features(
            input_ids      = input_ids,
            attention_mask = attention_mask,
        )                                                  # (1, D)
        return F.normalize(
            emb.float(), dim=-1).squeeze(0)               # (D,)


# ─────────────────────────────────────────────────────────────────────────────
# Main wrapper: CandidateSelectionAugmentation
# ─────────────────────────────────────────────────────────────────────────────

class CandidateSelectionAugmentation(GenerativeAugmentation):
    """
    Propose-Select generative data augmentation wrapper.

    Wraps any existing GenerativeAugmentation with a learned candidate
    selection mechanism backed by a Diversity Memory bank.

    Args:
        base_aug           : Any GenerativeAugmentation instance.
        selector_ckpt      : Path to selector checkpoint directory.
                             If None, uses CLIP-top1 fallback.
        num_candidates     : Number of candidates K per call.
        memory_bank_size   : Max embeddings per class in memory.
        memory_sim_mode    : Similarity aggregation mode.
        memory_update_mode : Memory update strategy.
        diversity_beta     : Diversity penalty weight at inference.
        selection_mode     : "argmax" or "sample".
        clip_model_name    : "ViT-B/32", "ViT-B/16", or "ViT-L/14".
        clip_local_path    : Local path to HuggingFace CLIP model dir.
                             Defaults to /home/public/clip-vit.
        n_prototypes       : Memory prototype tokens for selector.
        device             : Torch device.
        prompt_template    : Must contain {name}.
    """

    def __init__(
        self,
        base_aug            : GenerativeAugmentation,
        selector_ckpt       : Optional[str]  = None,
        num_candidates      : int            = 4,
        memory_bank_size    : int            = 100,
        memory_sim_mode     : str            = SimilarityMode.MAX,
        memory_update_mode  : str            = UpdateMode.FIFO,
        diversity_beta      : float          = 0.1,
        selection_mode      : str            = "argmax",
        clip_model_name     : str            = "ViT-B/32",
        clip_local_path     : Optional[str]  = None,
        n_prototypes        : int            = 1,
        device              : str            = "cuda",
        prompt_template     : str            = "a photo of a {name}",
    ):
        super().__init__()

        self.base_aug        = base_aug
        self.num_candidates  = num_candidates
        self.diversity_beta  = diversity_beta
        self.selection_mode  = selection_mode
        self.n_prototypes    = n_prototypes
        self.device          = device
        self.prompt_template = prompt_template

        # ── CLIP encoder (frozen, singleton per model/device) ─────────────────
        self.clip = FrozenCLIPEncoder(
            model_name = clip_model_name,
            device     = device,
            local_path = clip_local_path,
        )

        # ── Diversity Memory bank ─────────────────────────────────────────────
        self.memory = DiversityMemory(
            embedding_dim   = self.clip.d_clip,
            bank_size       = memory_bank_size,
            similarity_mode = memory_sim_mode,
            update_mode     = memory_update_mode,
            device          = device,
        )

        # ── Selector (learned or rule-based fallback) ─────────────────────────
        self.selector      = None
        self.selector_ckpt = selector_ckpt
        self.use_learned   = selector_ckpt is not None

        if self.use_learned:
            self.selector = MemoryConditionedMambaSelector.from_pretrained(
                path   = selector_ckpt,
                device = device,
            )
            if self.selector.config.d_clip != self.clip.d_clip:
                raise ValueError(
                    f"Selector d_clip ({self.selector.config.d_clip}) "
                    f"!= CLIP encoder dim ({self.clip.d_clip}). "
                    f"Use matching CLIP model and selector config."
                )

    # ─────────────────────────────────────────────────────────────────────────
    # Core forward
    # ─────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        image    : Image.Image,
        label    : int,
        metadata : Dict[str, Any],
    ) -> Tuple[Image.Image, int]:

        class_name = metadata.get("name", str(label))
        prompt     = self.prompt_template.format(name=class_name)

        candidates = self._propose_candidates(image, label, metadata)
        if len(candidates) == 0:
            return image, label

        cand_embs    = self.clip.encode_images(candidates)
        src_emb      = self.clip.encode_image(image)
        text_emb     = self.clip.encode_text(prompt)
        memory_proto = self._get_memory_proto(
            class_name, self.n_prototypes)
        mem_sims     = self.memory.batch_similarity(
            class_name, cand_embs)

        if self.use_learned and self.selector is not None:
            idx, probs = self._select_learned(
                cand_embs, src_emb, text_emb,
                memory_proto, mem_sims)
        else:
            idx, probs = self._select_clip_top1(
                cand_embs, text_emb, mem_sims)

        self.memory.push(class_name, cand_embs[idx])
        return candidates[idx], label

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _propose_candidates(
        self,
        image    : Image.Image,
        label    : int,
        metadata : Dict[str, Any],
    ) -> List[Image.Image]:
        candidates = []
        for _ in range(self.num_candidates):
            try:
                # ── Re-seed per candidate ─────────────────────────────────────
                # generate_augmentations.py sets torch.manual_seed(args.seed)
                # once globally. Without re-seeding here, every diffusion call
                # draws identical noise → K candidates are identical → selector
                # always picks the same image → all num_synthetic outputs are
                # the same. Re-seeding with a fresh random integer each time
                # breaks the determinism while keeping overall reproducibility.
                seed = torch.randint(0, 2 ** 31, (1,)).item()
                torch.manual_seed(seed)
                np.random.seed(seed % (2 ** 32))

                aug_image, _ = self.base_aug(image, label, metadata)
                if aug_image is not None:
                    candidates.append(aug_image)
            except Exception:
                continue
        return candidates

    def _select_learned(
        self,
        cand_embs    : torch.Tensor,
        src_emb      : torch.Tensor,
        text_emb     : torch.Tensor,
        memory_proto : Optional[torch.Tensor],
        mem_sims     : torch.Tensor,
    ) -> Tuple[int, torch.Tensor]:
        candidates_b = cand_embs.unsqueeze(0)
        src_b        = src_emb.unsqueeze(0)
        text_b       = text_emb.unsqueeze(0)
        proto_b      = (memory_proto.unsqueeze(0)
                        if memory_proto is not None else None)
        idx, probs = self.selector.select(
            candidates     = candidates_b,
            source         = src_b,
            text           = text_b,
            memory_proto   = proto_b,
            diversity_sims = mem_sims,
            diversity_beta = self.diversity_beta,
            mode           = self.selection_mode,
        )
        return idx, probs

    def _select_clip_top1(
        self,
        cand_embs : torch.Tensor,
        text_emb  : torch.Tensor,
        mem_sims  : torch.Tensor,
    ) -> Tuple[int, torch.Tensor]:
        clip_sims = torch.mv(cand_embs, text_emb)
        scores    = clip_sims - self.diversity_beta * \
            mem_sims.to(clip_sims.device)
        probs     = torch.softmax(scores, dim=0)
        if self.selection_mode == "argmax":
            idx = int(scores.argmax().item())
        else:
            idx = int(torch.multinomial(probs, 1).item())
        return idx, probs

    def _get_memory_proto(
        self,
        class_name   : str,
        n_prototypes : int,
    ) -> Optional[torch.Tensor]:
        proto = self.memory.get_prototype(
            class_name, num_clusters=n_prototypes)
        return proto.detach() if proto is not None else None

    # ─────────────────────────────────────────────────────────────────────────
    # Memory management
    # ─────────────────────────────────────────────────────────────────────────

    def save_memory(self, path: str) -> None:
        self.memory.save(path)

    def load_memory(self, path: str) -> None:
        self.memory = DiversityMemory.load(
            path, device=self.device)

    def reset_memory(
            self, class_name: Optional[str] = None) -> None:
        self.memory.reset(class_name)

    def get_memory_stats(
            self, class_name: Optional[str] = None) -> dict:
        return self.memory.get_stats(class_name)

    def generate_augmentations(
            self, num_synthetic: int) -> None:
        if hasattr(self.base_aug, "generate_augmentations"):
            self.base_aug.generate_augmentations(num_synthetic)

    def __repr__(self) -> str:
        selector_info = (
            f"MemoryConditionedMambaSelector"
            f"(ckpt={self.selector_ckpt})"
            if self.use_learned
            else "CLIP-top1 (rule-based fallback)"
        )
        return (
            f"CandidateSelectionAugmentation(\n"
            f"  base_aug       = "
            f"{self.base_aug.__class__.__name__},\n"
            f"  num_candidates = {self.num_candidates},\n"
            f"  selector       = {selector_info},\n"
            f"  diversity_beta = {self.diversity_beta},\n"
            f"  selection_mode = '{self.selection_mode}',\n"
            f"  memory         = {self.memory}\n"
            f")"
        )