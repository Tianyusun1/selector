"""
Offline training script for the Memory-conditioned Mamba Selector.

Changes in this version
────────────────────────
  1. Source-contrast teacher signal (SUBTRACTION, not addition):
       r_i = cos(cand_i, text)  −  α · cos(cand_i, source)

     Diagnostic confirmed: subtraction selects creative (low-src_sim)
     candidates 7/8 times; addition only 2/8 times.

  2. clip_sim metric fixed: now reports true cos(selected, text),
     not teacher_score (which includes the src penalty and is near zero).

  3. Gradient accumulation (--accum-steps, default=4).

  4. lr default → 3e-4, tau default → 0.02, --alpha-src default 0.3.

  5. permuted_forward: removed @torch.no_grad() so L_perm gradients
     flow correctly through both p and p'.
     L_perm = KL(p‖p') + KL(p'‖p) requires gradients on both sides.
     With @torch.no_grad(), p' was treated as a constant, giving wrong
     gradient direction for KL(p‖p').

Workflow
────────
  1. Load few-shot dataset.
  2. For each sample:
       a. Generate K candidate augmentations.
       b. Encode candidates, source image, text prompt with frozen CLIP.
       c. Compute teacher scores: cos(cand,text) - α·cos(cand,src).
       d. Compute memory similarity scores.
       e. Forward K candidates → logits.
       f. (Optional) Forward permuted candidates → logits_perm for L_perm.
       g. Accumulate loss / accum_steps; optimizer step every accum_steps.
       h. Update memory bank with selected embedding.
  3. Repeat for num_epochs epochs.
  4. Save checkpoint and memory bank.

Usage example
─────────────
  python train_selector.py \\
    --dataset            pascal \\
    --pascal-dir         /home/610-sty/money/da-fusion-main/data/VOCdevkit/VOC2012 \\
    --base-aug           real-guidance \\
    --examples-per-class 4 \\
    --num-candidates     4 \\
    --num-epochs         30 \\
    --d-model            128 \\
    --n-layers           2 \\
    --lr                 3e-4 \\
    --tau                0.02 \\
    --alpha-src          0.3 \\
    --accum-steps        4 \\
    --output-dir         selector_ckpt/pascal_4shot_seed0 \\
    --seed               0
"""

import os
import os.path as osp
import csv
import json
import random
import argparse
import numpy as np
from tqdm import tqdm
from typing import Optional, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import to_pil_image

from semantic_aug.augmentations.memory import (
    DiversityMemory, SimilarityMode, UpdateMode)
from semantic_aug.selector.model import (
    MemoryConditionedMambaSelector, MambaSelectorConfig)
from semantic_aug.selector.losses import (
    SelectorLoss, SelectorLossConfig, compute_teacher_scores)
from semantic_aug.augmentations.selection import (
    CandidateSelectionAugmentation, FrozenCLIPEncoder)

from semantic_aug.datasets.coco import COCODataset
from semantic_aug.datasets.spurge import SpurgeDataset
from semantic_aug.datasets.pascal import PASCALDataset
from semantic_aug.datasets.flowers102 import Flowers102Dataset
from semantic_aug.datasets.imagenet import ImageNetDataset
from semantic_aug.datasets.caltech101 import CalTech101Dataset

DATASETS = {
    "spurge"   : SpurgeDataset,
    "pascal"   : PASCALDataset,
    "coco"     : COCODataset,
    "flowers"  : Flowers102Dataset,
    "imagenet" : ImageNetDataset,
    "caltech"  : CalTech101Dataset,
}

from semantic_aug.augmentations.real_guidance import RealGuidance
from semantic_aug.augmentations.compose import ComposeParallel, ComposeSequential

try:
    from semantic_aug.augmentations.textual_inversion import TextualInversion
    _TI_AVAILABLE = True
except SyntaxError:
    TextualInversion = None
    _TI_AVAILABLE = False

BASE_AUGMENTATIONS = {
    "real-guidance": RealGuidance,
    **( {"textual-inversion": TextualInversion} if _TI_AVAILABLE else {} ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def tensor_to_pil(image):
    from PIL import Image as PILImage
    if isinstance(image, PILImage.Image):
        return image
    if isinstance(image, torch.Tensor):
        img = image.float()
        if img.min() < 0:
            img = img * 0.5 + 0.5
        img = img.clamp(0.0, 1.0)
        pil = to_pil_image(img)
        return pil.convert("RGB") if pil.mode != "RGB" else pil
    import numpy as np
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        from PIL import Image as PILImage
        return PILImage.fromarray(arr)
    raise TypeError(f"[tensor_to_pil] Unsupported type: {type(image)}")


def build_dataset_kwargs(args) -> Dict:
    kwargs = dict(
        split="train", examples_per_class=args.examples_per_class,
        seed=args.seed, generative_aug=None, synthetic_probability=0.0,
    )
    if args.dataset == "pascal" and args.pascal_dir is not None:
        pdir = args.pascal_dir
        kwargs.update({
            "train_image_set": osp.join(pdir, "ImageSets/Segmentation/train.txt"),
            "val_image_set"  : osp.join(pdir, "ImageSets/Segmentation/val.txt"),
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
    elif args.dataset == "flowers" and args.flowers_dir:
        kwargs["image_dir"] = args.flowers_dir
    elif args.dataset == "imagenet" and args.imagenet_dir:
        kwargs["train_image_dir"] = osp.join(
            args.imagenet_dir, "ILSVRC/Data/CLS-LOC/train")
        kwargs["val_image_dir"]   = osp.join(
            args.imagenet_dir, "ILSVRC/Data/CLS-LOC/val")
    elif args.dataset == "caltech" and args.caltech_dir:
        kwargs["image_dir"] = osp.join(
            args.caltech_dir, "caltech101/101_ObjectCategories")
    return kwargs


def build_candidate_batch(
    image, label, metadata, base_aug, clip_encoder,
    K, device, prompt_template, alpha_src,
) -> Optional[Dict]:
    """
    Generate K candidates and encode them.

    Teacher score formula (SUBTRACTION):
        r_i = cos(cand_i, text)  −  α · cos(cand_i, source)

    High cos(cand, source) = too similar to source = bad augmentation.
    We penalize this to prefer creative, diverse augmentations.

    Also returns raw text_sim for monitoring (clip_sim metric).

    Returns None if all generation attempts fail.
    """
    pil_image  = tensor_to_pil(image)
    class_name = metadata.get("name", str(label))
    prompt     = prompt_template.format(name=class_name)

    candidates = []
    for i in range(K):
        try:
            aug_img, _ = base_aug(pil_image, label, metadata)
            if aug_img is not None:
                candidates.append(aug_img)
        except Exception as e:
            if i == 0 and not candidates:
                print(f"  [warn] aug failed (class={class_name}): {e}")

    if not candidates:
        return None
    while len(candidates) < K:
        candidates.append(candidates[-1])

    with torch.no_grad():
        cand_embs = clip_encoder.encode_images(candidates)  # (K, D)
        src_emb   = clip_encoder.encode_image(pil_image)    # (D,)
        text_emb  = clip_encoder.encode_text(prompt)        # (D,)

        # ── Raw text similarity (for clip_sim metric) ─────────────────────────
        # Separate from teacher_scores so the metric is interpretable.
        # Expected range: ~0.20-0.35 (CLIP cosine sim for correct class)
        text_sim = torch.mv(
            F.normalize(cand_embs.float(), dim=-1),
            F.normalize(text_emb.float(), dim=-1),
        )                                                    # (K,)

    # ── Subtraction teacher: penalize candidates too similar to source ────────
    # r_i = cos(cand, text) - α·cos(cand, src)
    # compute_teacher_scores in losses.py implements this correctly.
    teacher_scores = compute_teacher_scores(
        candidate_embeddings = cand_embs.unsqueeze(0),   # (1, K, D)
        text_embedding       = text_emb.unsqueeze(0),    # (1, D)
        source_embedding     = src_emb.unsqueeze(0),     # (1, D)
        alpha_src            = alpha_src,
    ).squeeze(0)                                         # (K,)

    return {
        "cand_embs"     : cand_embs,
        "src_emb"       : src_emb,
        "text_emb"      : text_emb,
        "teacher_scores": teacher_scores,
        "text_sim"      : text_sim,
        "class_name"    : class_name,
        "candidates"    : candidates,
    }


def permuted_forward(selector, cand_embs, src_emb, text_emb, proto, K):
    """
    Forward pass with permuted candidate order for L_perm.

    @torch.no_grad() is intentionally ABSENT.

    L_perm = KL(p‖p') + KL(p'‖p) requires gradients through BOTH
    p (logits) and p' (logits_perm).

    With @torch.no_grad(): p' has no gradient → KL(p‖p') treats p' as
    a constant → wrong gradient direction → L_perm trains incorrectly.

    Without @torch.no_grad(): both p and p' contribute gradients →
    the model is correctly penalized for order-sensitive predictions.
    """
    perm      = torch.randperm(K, device=cand_embs.device)
    cand_perm = cand_embs[:, perm, :]
    selector.set_permute_train(False)
    logits_perm = selector(cand_perm, src_emb, text_emb, proto)
    selector.set_permute_train(True)
    return logits_perm[:, torch.argsort(perm)]


class SelectorTrainingLogger:
    FIELDS = ["epoch", "step", "loss_total", "loss_rank", "loss_sem",
              "loss_div", "loss_perm", "mean_clip_sim", "mean_div_score"]

    def __init__(self, log_path):
        os.makedirs(osp.dirname(log_path) or ".", exist_ok=True)
        self._file   = open(log_path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader(); self._file.flush()
        self._buffer: List[Dict] = []

    def log_step(self, epoch, step, metrics):
        row = {"epoch": epoch, "step": step}
        row.update({k: f"{v:.6f}" for k, v in metrics.items()})
        self._writer.writerow(row); self._buffer.append(row)

    def flush(self): self._file.flush()

    def epoch_summary(self, epoch):
        if not self._buffer: return {}
        keys = [f for f in self.FIELDS if f not in ("epoch", "step")]
        return {k: np.mean([float(r[k]) for r in self._buffer
                            if str(r["epoch"]) == str(epoch)]) for k in keys}

    def close(self): self._file.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_selector(args) -> None:
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"[train_selector] device = {device}")

    with open(osp.join(args.output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # ── Dataset ───────────────────────────────────────────────────────────────
    if args.dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{args.dataset}'.")
    train_dataset = DATASETS[args.dataset](**build_dataset_kwargs(args))
    print(f"[train_selector] dataset={args.dataset}  "
          f"n_samples={len(train_dataset)}  "
          f"n_classes={train_dataset.num_classes}  "
          f"examples_per_class={args.examples_per_class}")

    # ── CLIP ──────────────────────────────────────────────────────────────────
    clip_encoder = FrozenCLIPEncoder(args.clip_model, device=device)
    d_clip = clip_encoder.d_clip
    print(f"[train_selector] CLIP={args.clip_model}  d_clip={d_clip}")

    # ── Base aug ──────────────────────────────────────────────────────────────
    if args.base_aug not in BASE_AUGMENTATIONS:
        raise ValueError(f"Unknown base_aug '{args.base_aug}'.")
    base_aug = BASE_AUGMENTATIONS[args.base_aug](
        model_path=args.model_path, prompt=args.prompt_template,
        strength=args.strength, guidance_scale=args.guidance_scale,
    )
    print(f"[train_selector] base_aug={args.base_aug}  "
          f"model_path={args.model_path}")

    # ── Memory ───────────────────────────────────��────────────────────────────
    memory = DiversityMemory(
        embedding_dim=d_clip, bank_size=args.memory_bank_size,
        similarity_mode=args.memory_sim_mode,
        update_mode=args.memory_update_mode, device=device,
    )

    # ── Selector ──────────────────────────────────────────────────────────────
    selector = MemoryConditionedMambaSelector(MambaSelectorConfig(
        d_clip=d_clip, d_model=args.d_model, n_layers=args.n_layers,
        d_state=args.d_state, d_conv=args.d_conv, expand=args.expand,
        n_prototypes=args.n_prototypes, dropout=args.dropout,
        use_gate=not args.no_gate, num_candidates=args.num_candidates,
    )).to(device)
    print(f"[train_selector] selector params: {selector.num_parameters():,}")

    # ── Loss ──────────────────────────────────────────────────────────────────
    loss_config = SelectorLossConfig(
        lambda_rank=args.lambda_rank, lambda_sem=args.lambda_sem,
        lambda_div=args.lambda_div,   lambda_perm=args.lambda_perm,
        lambda_ent=args.lambda_ent,   tau=args.tau,
        label_smoothing=args.label_smoothing,
        alpha_src=args.alpha_src,     reduction="mean",
    )
    criterion = SelectorLoss(loss_config)
    print(f"[train_selector] loss: {loss_config}")

    # ── Optimizer & scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        selector.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps  = max(
        args.num_epochs * len(train_dataset) // args.accum_steps, 1)
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps,
        pct_start=warmup_steps / total_steps, anneal_strategy="cos",
    )

    logger      = SelectorTrainingLogger(
        osp.join(args.output_dir, "training_log.csv"))
    best_loss   = float("inf")
    global_step = 0

    for epoch in range(1, args.num_epochs + 1):
        selector.train()
        indices = list(range(len(train_dataset)))
        random.shuffle(indices)
        epoch_losses: List[float] = []

        pbar = tqdm(indices, desc=f"Epoch {epoch}/{args.num_epochs}",
                    ncols=100, leave=False)

        accum_loss    = torch.tensor(0.0, device=device)
        accum_count   = 0
        accum_metrics : List[Dict] = []
        optimizer.zero_grad()

        for step_i, idx in enumerate(pbar):

            sample = train_dataset[idx]
            if len(sample) == 3:
                image, label, metadata = sample
            else:
                image, label = sample
                metadata = {"name": train_dataset.class_names[label]}

            batch = build_candidate_batch(
                image=image, label=label, metadata=metadata,
                base_aug=base_aug, clip_encoder=clip_encoder,
                K=args.num_candidates, device=device,
                prompt_template=args.prompt_template,
                alpha_src=args.alpha_src,
            )
            if batch is None:
                continue

            cand_embs      = batch["cand_embs"]
            src_emb        = batch["src_emb"]
            text_emb       = batch["text_emb"]
            teacher_scores = batch["teacher_scores"]
            text_sim       = batch["text_sim"]
            class_name     = batch["class_name"]
            K              = cand_embs.shape[0]

            mem_sims = memory.batch_similarity(
                class_name, cand_embs).detach()
            proto = memory.get_prototype(
                class_name, num_clusters=args.n_prototypes)
            if proto is not None:
                proto = proto.detach().unsqueeze(0)

            cand_b = cand_embs.unsqueeze(0)
            src_b  = src_emb.unsqueeze(0)
            text_b = text_emb.unsqueeze(0)

            logits      = selector(cand_b, src_b, text_b, proto)
            logits_perm = None
            if args.lambda_perm > 0:
                logits_perm = permuted_forward(
                    selector, cand_b, src_b, text_b, proto, K)

            loss_dict = criterion(
                logits=logits,
                teacher_scores=teacher_scores.unsqueeze(0),
                mem_sims=mem_sims.unsqueeze(0),
                logits_perm=logits_perm,
            )

            scaled_loss = loss_dict["total"] / args.accum_steps
            scaled_loss.backward()
            accum_loss  = accum_loss + loss_dict["total"].detach()
            accum_count += 1

            # Memory update
            with torch.no_grad():
                best_idx     = logits.squeeze(0).argmax().item()
                selected_emb = cand_embs[best_idx].detach()
                memory.push(class_name, selected_emb)

            accum_metrics.append({
                "loss_total"    : loss_dict["total"].item(),
                "loss_rank"     : loss_dict["rank"].item(),
                "loss_sem"      : loss_dict["sem"].item(),
                "loss_div"      : loss_dict["div"].item(),
                "loss_perm"     : loss_dict["perm"].item(),
                "mean_clip_sim" : text_sim[best_idx].item(),
                "mean_div_score": 1.0 - mem_sims[best_idx].item(),
            })

            is_last = (step_i == len(indices) - 1)
            if accum_count >= args.accum_steps or is_last:
                nn.utils.clip_grad_norm_(
                    selector.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                avg_loss    = (accum_loss / accum_count).item()
                avg_metrics = {k: float(np.mean([m[k] for m in accum_metrics]))
                               for k in accum_metrics[0]}
                epoch_losses.append(avg_loss)
                logger.log_step(epoch, global_step, avg_metrics)

                pbar.set_postfix({
                    "L"    : f"{avg_loss:.4f}",
                    "rank" : f"{avg_metrics['loss_rank']:.4f}",
                    "lr"   : f"{scheduler.get_last_lr()[0]:.2e}",
                })

                accum_loss    = torch.tensor(0.0, device=device)
                accum_count   = 0
                accum_metrics = []
                global_step  += 1

        # ── Epoch summary ─────────────────────────────────────────────────────
        logger.flush()
        summary         = logger.epoch_summary(epoch)
        mean_epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

        print(
            f"[Epoch {epoch:3d}] "
            f"loss={mean_epoch_loss:.4f}  "
            f"rank={summary.get('loss_rank', 0):.4f}  "
            f"sem={summary.get('loss_sem', 0):.4f}  "
            f"div={summary.get('loss_div', 0):.4f}  "
            f"perm={summary.get('loss_perm', 0):.4f}  "
            f"clip_sim={summary.get('mean_clip_sim', 0):.4f}  "
            f"div_score={summary.get('mean_div_score', 0):.4f}"
        )

        if epoch % args.memory_log_interval == 0:
            all_stats = memory.get_stats()
            if all_stats:
                mean_cov = float(np.mean(
                    [s["coverage"] for s in all_stats.values()]))
                print(f"  [Memory] classes={len(all_stats)}  "
                      f"mean_coverage={mean_cov:.4f}")

        if mean_epoch_loss < best_loss:
            best_loss = mean_epoch_loss
            selector.save_pretrained(osp.join(args.output_dir, "best"))
            print(f"  [Checkpoint] best → "
                  f"{osp.join(args.output_dir, 'best')} "
                  f"(loss={best_loss:.4f})")

        if epoch % args.save_interval == 0:
            selector.save_pretrained(
                osp.join(args.output_dir, f"epoch_{epoch:04d}"))

    # ── Final saves ───────────────────────────────────────────────────────────
    selector.save_pretrained(osp.join(args.output_dir, "final"))
    print(f"[train_selector] final → {osp.join(args.output_dir, 'final')}")

    memory.save(osp.join(args.output_dir, "memory_final.pt"))
    with open(osp.join(args.output_dir, "memory_stats.json"), "w") as f:
        json.dump(memory.get_stats(), f, indent=2)

    logger.close()
    print("[train_selector] Training complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ──────────────��──────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Dataset
    p.add_argument("--dataset",            type=str, default="pascal",
                   choices=list(DATASETS.keys()))
    p.add_argument("--examples-per-class", type=int, default=4)
    p.add_argument("--seed",               type=int, default=0)

    # Dataset paths
    p.add_argument("--pascal-dir",   type=str, default=None)
    p.add_argument("--coco-dir",     type=str, default=None)
    p.add_argument("--flowers-dir",  type=str, default=None)
    p.add_argument("--imagenet-dir", type=str, default=None)
    p.add_argument("--caltech-dir",  type=str, default=None)

    # Base aug
    p.add_argument("--base-aug",        type=str,   default="real-guidance",
                   choices=list(BASE_AUGMENTATIONS.keys()))
    p.add_argument("--model-path",      type=str,
                   default="/home/public/stable-diffusion-v1-5")
    p.add_argument("--strength",        type=float, default=0.5)
    p.add_argument("--guidance-scale",  type=float, default=7.5)
    p.add_argument("--prompt-template", type=str,
                   default="a photo of a {name}")
    p.add_argument("--num-candidates",  type=int,   default=4)
    p.add_argument("--clip-model",      type=str,   default="ViT-B/32",
                   choices=["ViT-B/32", "ViT-B/16", "ViT-L/14"])

    # Architecture
    p.add_argument("--d-model",      type=int,   default=128)
    p.add_argument("--n-layers",     type=int,   default=2)
    p.add_argument("--d-state",      type=int,   default=16)
    p.add_argument("--d-conv",       type=int,   default=4)
    p.add_argument("--expand",       type=int,   default=2)
    p.add_argument("--n-prototypes", type=int,   default=1)
    p.add_argument("--dropout",      type=float, default=0.1)
    p.add_argument("--no-gate",      action="store_true")

    # Loss
    p.add_argument("--lambda-rank",     type=float, default=1.0)
    p.add_argument("--lambda-sem",      type=float, default=0.1)
    p.add_argument("--lambda-div",      type=float, default=0.1)
    p.add_argument("--lambda-perm",     type=float, default=0.05)
    p.add_argument("--lambda-ent",      type=float, default=0.01)
    p.add_argument("--tau",             type=float, default=0.002)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--alpha-src",       type=float, default=0.3,
                   help=(
                       "Source-contrast penalty weight in teacher score. "
                       "r = cos(cand,text) - α·cos(cand,src). "
                       "Penalizes candidates too similar to source image. "
                       "Set 0 to use text-only teacher (original behaviour)."))

    # Memory
    p.add_argument("--memory-bank-size",    type=int, default=100)
    p.add_argument("--memory-sim-mode",     type=str,
                   default=SimilarityMode.MAX,
                   choices=[SimilarityMode.MAX, SimilarityMode.MEAN,
                             SimilarityMode.TOPK_MEAN])
    p.add_argument("--memory-update-mode",  type=str,
                   default=UpdateMode.FIFO,
                   choices=[UpdateMode.FIFO, UpdateMode.MOMENTUM,
                             UpdateMode.RESERVOIR])
    p.add_argument("--memory-log-interval", type=int, default=2)

    # Training
    p.add_argument("--num-epochs",   type=int,   default=10)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int,   default=50)
    p.add_argument("--grad-clip",    type=float, default=1.0)
    p.add_argument("--accum-steps",  type=int,   default=4)

    # Output
    p.add_argument("--output-dir",    type=str, default="selector_ckpt/default")
    p.add_argument("--save-interval", type=int, default=5)
    p.add_argument("--device",        type=str, default="cuda")

    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    train_selector(args)