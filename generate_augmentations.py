"""
Generate synthetic augmented images using a base generative augmentation,
optionally wrapped with the Propose-Select CandidateSelectionAugmentation.

Original script extended with:
  --use-selector      : wrap base_aug with CandidateSelectionAugmentation
  --selector-ckpt     : path to trained selector checkpoint directory
  --num-candidates    : number of candidates K to generate per sample
  --diversity-beta    : inference-time diversity re-ranking weight
  --memory-bank-size  : per-class memory bank capacity
  --memory-sim-mode   : similarity aggregation mode for memory bank
  --memory-update-mode: memory update strategy
  --save-memory       : path to save final memory bank state
  --load-memory       : path to load pre-built memory bank state
  --clip-model        : CLIP variant for embedding extraction
  --n-prototypes      : number of memory prototype tokens for selector

  --pascal-dir        : root directory of PASCAL VOC2012
                        (e.g. .../VOCdevkit/VOC2012)
  --coco-dir          : root directory of COCO dataset
  --flowers-dir       : root directory of Flowers102 dataset
  --imagenet-dir      : root directory of ImageNet dataset
  --caltech-dir       : root directory of Caltech101 dataset

All original arguments and behavior are preserved exactly.
"""

from semantic_aug.datasets.coco import COCODataset
from semantic_aug.datasets.spurge import SpurgeDataset
from semantic_aug.datasets.imagenet import ImageNetDataset
from semantic_aug.datasets.pascal import PASCALDataset
from semantic_aug.augmentations.compose import ComposeParallel
from semantic_aug.augmentations.compose import ComposeSequential
from semantic_aug.augmentations.real_guidance import RealGuidance
from semantic_aug.augmentations.textual_inversion import TextualInversion

# ── New imports for Propose-Select ────────────────────────────────────────────
from semantic_aug.augmentations.selection import CandidateSelectionAugmentation
from semantic_aug.augmentations.memory import SimilarityMode, UpdateMode

from diffusers import StableDiffusionPipeline
from itertools import product
from torch import autocast
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from tqdm import tqdm
import os
import os.path as osp
import torch
import argparse
import numpy as np
import random


# ─────────────────────────────────────────────────────────────────────────────
# Registries (original + extended)
# ─────────────────────────────────────────────────────────────────────────────

DATASETS = {
    "spurge"   : SpurgeDataset,
    "coco"     : COCODataset,
    "pascal"   : PASCALDataset,
    "imagenet" : ImageNetDataset,
}

COMPOSE = {
    "parallel"   : ComposeParallel,
    "sequential" : ComposeSequential,
}

AUGMENT = {
    "real-guidance"     : RealGuidance,
    "textual-inversion" : TextualInversion,
}


# ──────────────────────���──────────────────────────────────────────────────────
# Dataset kwargs builder (mirrors train_selector.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset_kwargs(args) -> dict:
    kwargs = dict(
        split                 = "train",
        examples_per_class    = args.examples_per_class,
        seed                  = args.seed,
        generative_aug        = None,
        synthetic_probability = 0.0,
    )
    if args.dataset == "pascal" and args.pascal_dir is not None:
        pdir = args.pascal_dir
        kwargs.update({
            "train_image_set": osp.join(
                pdir, "ImageSets/Segmentation/train.txt"),
            "val_image_set"  : osp.join(
                pdir, "ImageSets/Segmentation/val.txt"),
            "image_dir"      : osp.join(pdir, "JPEGImages"),
            "label_dir"      : osp.join(pdir, "SegmentationClass"),
            "instance_dir"   : osp.join(pdir, "SegmentationObject"),
        })
    elif args.dataset == "coco" and args.coco_dir is not None:
        kwargs.update({
            "train_image_dir"     : osp.join(args.coco_dir, "train2017"),
            "val_image_dir"       : osp.join(args.coco_dir, "val2017"),
            "train_instances_file": osp.join(
                args.coco_dir, "annotations/instances_train2017.json"),
            "val_instances_file"  : osp.join(
                args.coco_dir, "annotations/instances_val2017.json"),
        })
    elif args.dataset == "flowers" and args.flowers_dir is not None:
        kwargs["image_dir"] = args.flowers_dir
    elif args.dataset == "imagenet" and args.imagenet_dir is not None:
        kwargs["train_image_dir"] = osp.join(
            args.imagenet_dir, "ILSVRC/Data/CLS-LOC/train")
        kwargs["val_image_dir"]   = osp.join(
            args.imagenet_dir, "ILSVRC/Data/CLS-LOC/val")
    elif args.dataset == "caltech" and args.caltech_dir is not None:
        kwargs["image_dir"] = osp.join(
            args.caltech_dir, "caltech101/101_ObjectCategories")
    return kwargs


# ─────────────────────────────────────────────────────────────────────────────
# Helper: convert anything → RGB PIL Image
# ─────────────────────────────────────────────────────────────────────────────

def _to_pil(img) -> Image.Image:
    """Convert Tensor / ndarray → RGB PIL Image. Pass-through for PIL."""
    if isinstance(img, Image.Image):
        return img.convert("RGB") if img.mode != "RGB" else img
    if isinstance(img, torch.Tensor):
        t = img.float()
        if t.min() < 0:        # [-1, 1] → [0, 1]
            t = t * 0.5 + 0.5
        t = t.clamp(0.0, 1.0)
        pil = to_pil_image(t)
        return pil.convert("RGB") if pil.mode != "RGB" else pil
    if isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        pil = Image.fromarray(arr)
        return pil.convert("RGB") if pil.mode != "RGB" else pil
    raise TypeError(f"[_to_pil] Unsupported type: {type(img)}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        "Generate synthetic augmented images (with optional Propose-Select)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Original arguments (unchanged) ────────────────────────────────────────
    parser.add_argument(
        "--out", type=str, default="real-guidance/",
        help="Output directory for generated images.")
    parser.add_argument(
        "--model-path", type=str,
        default="CompVis/stable-diffusion-v1-4",
        help="HuggingFace model ID or local path for diffusion model.")
    parser.add_argument(
        "--embed-path", type=str,
        default="erasure-tokens/pascal-tokens/pascal-0-8.pt",
        help="Path to textual inversion embedding file.")
    parser.add_argument(
        "--dataset", type=str, default="pascal",
        choices=list(DATASETS.keys()),
        help="Dataset to generate augmentations for.")
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed.")
    parser.add_argument(
        "--examples-per-class", type=int, default=1,
        help="Number of real examples per class (few-shot split).")
    parser.add_argument(
        "--num-synthetic", type=int, default=10,
        help="Number of synthetic images to generate per real sample.")
    parser.add_argument(
        "--prompt", type=str, default="a photo of a {name}",
        help="Prompt template; must contain {name}.")
    parser.add_argument(
        "--aug", nargs="+", type=str, default=["real-guidance"],
        choices=["real-guidance", "textual-inversion"],
        help="Base augmentation type(s).")
    parser.add_argument(
        "--guidance-scale", nargs="+", type=float, default=[7.5],
        help="Classifier-free guidance scale(s).")
    parser.add_argument(
        "--strength", nargs="+", type=float, default=[0.5],
        help="img2img strength value(s).")
    parser.add_argument(
        "--mask", nargs="+", type=int, default=[0], choices=[0, 1],
        help="Whether to use mask-based inpainting (0/1).")
    parser.add_argument(
        "--inverted", nargs="+", type=int, default=[0], choices=[0, 1],
        help="Whether to invert the mask (0/1).")
    parser.add_argument(
        "--probs", nargs="+", type=float, default=None,
        help="Mixing probabilities for ComposeParallel.")
    parser.add_argument(
        "--compose", type=str, default="parallel",
        choices=["parallel", "sequential"],
        help="How to compose multiple augmentations.")
    parser.add_argument(
        "--class-name", type=str, default=None,
        help="If set, only generate for this class name.")
    parser.add_argument(
        "--erasure-ckpt-path", type=str, default=None,
        help="Path to concept erasure checkpoint.")

    # ── Dataset path arguments ─────────────────────────────────────────────────
    parser.add_argument(
        "--pascal-dir", type=str, default=None,
        help="Root of PASCAL VOC2012 (e.g. .../VOCdevkit/VOC2012).")
    parser.add_argument(
        "--coco-dir", type=str, default=None,
        help="Root of COCO dataset.")
    parser.add_argument(
        "--flowers-dir", type=str, default=None,
        help="Root of Flowers102 dataset.")
    parser.add_argument(
        "--imagenet-dir", type=str, default=None,
        help="Root of ImageNet dataset.")
    parser.add_argument(
        "--caltech-dir", type=str, default=None,
        help="Root of Caltech101 dataset.")

    # ── New arguments: Propose-Select ─────────────────────────────────────────
    parser.add_argument(
        "--use-selector", action="store_true",
        help=(
            "Wrap base augmentation with CandidateSelectionAugmentation. "
            "Enables the Propose-Select pipeline with Mamba selector and "
            "Diversity Memory bank."
        ),
    )
    parser.add_argument(
        "--selector-ckpt", type=str, default=None,
        help=(
            "Path to selector checkpoint directory produced by "
            "train_selector.py (e.g., selector_ckpt/pascal_4shot_seed0/best). "
            "If --use-selector is set but --selector-ckpt is None, "
            "falls back to CLIP-top1 rule-based selection."
        ),
    )
    parser.add_argument(
        "--num-candidates", type=int, default=4,
        help=(
            "Number of candidate augmentations to generate per sample (K). "
            "Only used when --use-selector is set."
        ),
    )
    parser.add_argument(
        "--diversity-beta", type=float, default=0.1,
        help=(
            "Weight of inference-time diversity re-ranking penalty: "
            "score_i <- score_i - beta * sim(e_i, memory). "
            "Set 0.0 to disable inference re-ranking (use training loss only)."
        ),
    )
    parser.add_argument(
        "--memory-bank-size", type=int, default=100,
        help="Max embeddings stored per class in Diversity Memory bank.")
    parser.add_argument(
        "--memory-sim-mode", type=str, default=SimilarityMode.MAX,
        choices=[SimilarityMode.MAX,
                 SimilarityMode.MEAN,
                 SimilarityMode.TOPK_MEAN],
        help="Similarity aggregation mode for memory bank.")
    parser.add_argument(
        "--memory-update-mode", type=str, default=UpdateMode.FIFO,
        choices=[UpdateMode.FIFO,
                 UpdateMode.MOMENTUM,
                 UpdateMode.RESERVOIR],
        help="Memory bank update strategy.")
    parser.add_argument(
        "--save-memory", type=str, default=None,
        help=(
            "If set, save the final memory bank state to this path "
            "after generation completes (e.g., memory_pascal_seed0.pt)."
        ),
    )
    parser.add_argument(
        "--load-memory", type=str, default=None,
        help=(
            "If set, load a pre-built memory bank state from this path "
            "before generation starts (useful for resuming)."
        ),
    )
    parser.add_argument(
        "--clip-model", type=str, default="ViT-B/32",
        choices=["ViT-B/32", "ViT-B/16", "ViT-L/14"],
        help="CLIP model variant for embedding extraction in selector.")
    parser.add_argument(
        "--n-prototypes", type=int, default=1,
        help="Number of memory prototype tokens fed to selector.")
    parser.add_argument(
        "--selection-mode", type=str, default="argmax",
        choices=["argmax", "sample"],
        help=(
            "How to select from candidate scores. "
            "'argmax' is deterministic (recommended for generation). "
            "'sample' adds stochasticity."
        ),
    )

    args = parser.parse_args()

    # ── Reproducibility ────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    os.makedirs(args.out, exist_ok=True)

    # ── Device ─────────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Build base augmentation (original logic, unchanged) ────────────────────
    base_aug = COMPOSE[args.compose]([

        AUGMENT[aug](
            embed_path         = args.embed_path,
            model_path         = args.model_path,
            prompt             = args.prompt,
            strength           = strength,
            guidance_scale     = guidance_scale,
            mask               = mask,
            inverted           = inverted,
            erasure_ckpt_path  = args.erasure_ckpt_path,
        )

        for (aug, guidance_scale,
             strength, mask, inverted) in product(
            args.aug,
            args.guidance_scale,
            args.strength,
            args.mask,
            args.inverted,
        )

    ], probs=args.probs)

    # ── Wrap with CandidateSelectionAugmentation (new) ─────────────────────────
    if args.use_selector:
        print(
            f"[generate_augmentations] Wrapping base_aug with "
            f"CandidateSelectionAugmentation "
            f"(K={args.num_candidates}, "
            f"selector_ckpt={args.selector_ckpt or 'CLIP-top1 fallback'}, "
            f"diversity_beta={args.diversity_beta})"
        )

        aug = CandidateSelectionAugmentation(
            base_aug            = base_aug,
            selector_ckpt       = args.selector_ckpt,
            num_candidates      = args.num_candidates,
            memory_bank_size    = args.memory_bank_size,
            memory_sim_mode     = args.memory_sim_mode,
            memory_update_mode  = args.memory_update_mode,
            diversity_beta      = args.diversity_beta,
            selection_mode      = args.selection_mode,
            clip_model_name     = args.clip_model,
            n_prototypes        = args.n_prototypes,
            device              = device,
            prompt_template     = args.prompt,
        )

        if args.load_memory is not None:
            print(f"[generate_augmentations] Loading memory bank "
                  f"from {args.load_memory}")
            aug.load_memory(args.load_memory)

    else:
        aug = base_aug

    # ── Load dataset ───────────────────────────────────────────────────────────
    train_dataset = DATASETS[args.dataset](**build_dataset_kwargs(args))

    # ── Generation loop ────────────────────────────────────────────────────────
    for idx in tqdm(
        range(len(train_dataset)),
        desc = "Generating augmentations",
    ):
        sample = train_dataset[idx]
        if len(sample) == 3:
            image, label, metadata = sample
        else:
            image, label  = sample
            metadata      = {
                "name": train_dataset.class_names[label]}

        # ── Ensure input image is PIL before passing to augmentation ──────────
        # Dataset transform outputs Tensor(3,H,W) normalized to [-1,1].
        # RealGuidance / TextualInversion expect PIL.Image as input.
        image = _to_pil(image)                                   # ← added

        # Skip if filtering by class name
        if args.class_name is not None and \
                metadata.get("name") != args.class_name:
            continue

        # Generate num_synthetic augmented images per real sample
        for i in range(args.num_synthetic):
            aug_image, aug_label = aug(image, label, metadata)

            if aug_image is None:
                continue

            # ── Ensure output is PIL before saving ────────────────────────────
            aug_image = _to_pil(aug_image)                       # ← added

            # Build output path
            class_name   = metadata.get("name", str(label))
            out_dir      = os.path.join(args.out, class_name)
            os.makedirs(out_dir, exist_ok=True)
            out_path     = os.path.join(
                out_dir, f"{idx:06d}_{i:04d}.png")

            aug_image.save(out_path)

    # ── Post-generation: save memory bank and print stats ─────────────────────
    if args.use_selector:
        stats = aug.get_memory_stats()
        if stats:
            coverages = [s["coverage"] for s in stats.values()]
            spreads   = [s["running_spread"] for s in stats.values()]
            print(
                f"\n[generate_augmentations] Memory stats "
                f"({len(stats)} classes):\n"
                f"  mean coverage      = {np.mean(coverages):.4f}\n"
                f"  mean spread        = {np.mean(spreads):.4f}\n"
                f"  total pushed       = "
                f"{sum(s['num_pushed'] for s in stats.values())}"
            )

        if args.save_memory is not None:
            aug.save_memory(args.save_memory)
            print(f"[generate_augmentations] Memory bank saved "
                  f"→ {args.save_memory}")

    print(f"\n[generate_augmentations] Done. "
          f"Images saved to: {args.out}")