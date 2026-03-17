from semantic_aug.datasets.coco import COCODataset
from semantic_aug.datasets.spurge import SpurgeDataset
from semantic_aug.datasets.imagenet import ImageNetDataset
from semantic_aug.datasets.pascal import PASCALDataset
from semantic_aug.datasets.caltech101 import CalTech101Dataset
from semantic_aug.datasets.flowers102 import Flowers102Dataset
from semantic_aug.augmentations.compose import ComposeParallel
from semantic_aug.augmentations.compose import ComposeSequential
from semantic_aug.augmentations.real_guidance import RealGuidance
from semantic_aug.augmentations.textual_inversion import TextualInversion
from semantic_aug.augmentations.textual_inversion_upstream \
    import TextualInversion as MultiTokenTextualInversion

# ── New imports for Propose-Select ────────────────────────────────────────────
from semantic_aug.augmentations.selection import CandidateSelectionAugmentation
from semantic_aug.augmentations.memory import SimilarityMode, UpdateMode

from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from transformers import AutoImageProcessor, DeiTModel
from itertools import product
from tqdm import trange
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as distributed

import argparse
import pandas as pd
import numpy as np
import random
import os
import os.path as osp

try:
    from cutmix.cutmix import CutMix
    IS_CUTMIX_INSTALLED = True
except:
    IS_CUTMIX_INSTALLED = False


DEFAULT_MODEL_PATH = "CompVis/stable-diffusion-v1-4"
DEFAULT_PROMPT = "a photo of a {name}"

DEFAULT_SYNTHETIC_DIR = "/projects/rsalakhugroup/\
btrabucc/aug/{dataset}-{aug}-{seed}-{examples_per_class}"

DEFAULT_EMBED_PATH = \
    "{dataset}-tokens/{dataset}-{seed}-{examples_per_class}.pt"

DATASETS = {
    "spurge"   : SpurgeDataset,
    "coco"     : COCODataset,
    "pascal"   : PASCALDataset,
    "imagenet" : ImageNetDataset,
    "caltech"  : CalTech101Dataset,
    "flowers"  : Flowers102Dataset,
}

COMPOSERS = {
    "parallel"   : ComposeParallel,
    "sequential" : ComposeSequential,
}

AUGMENTATIONS = {
    "real-guidance"        : RealGuidance,
    "textual-inversion"    : TextualInversion,
    "multi-token-inversion": MultiTokenTextualInversion,
}


# ─────────────────────────────────────────────────────────────────────────────
# Dataset kwargs builder
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset_kwargs(
    dataset       : str,
    pascal_dir    : Optional[str] = None,
    coco_dir      : Optional[str] = None,
    flowers_dir   : Optional[str] = None,
    imagenet_dir  : Optional[str] = None,
    caltech_dir   : Optional[str] = None,
) -> dict:
    kwargs = {}
    if dataset == "pascal" and pascal_dir is not None:
        kwargs.update({
            "train_image_set": osp.join(
                pascal_dir, "ImageSets/Segmentation/train.txt"),
            "val_image_set"  : osp.join(
                pascal_dir, "ImageSets/Segmentation/val.txt"),
            "image_dir"      : osp.join(pascal_dir, "JPEGImages"),
            "label_dir"      : osp.join(pascal_dir, "SegmentationClass"),
            "instance_dir"   : osp.join(pascal_dir, "SegmentationObject"),
        })
    elif dataset == "coco" and coco_dir is not None:
        kwargs.update({
            "train_image_dir"     : osp.join(coco_dir, "train2017"),
            "val_image_dir"       : osp.join(coco_dir, "val2017"),
            "train_instances_file": osp.join(
                coco_dir, "annotations/instances_train2017.json"),
            "val_instances_file"  : osp.join(
                coco_dir, "annotations/instances_val2017.json"),
        })
    elif dataset == "flowers" and flowers_dir is not None:
        kwargs["image_dir"] = flowers_dir
    elif dataset == "imagenet" and imagenet_dir is not None:
        kwargs["train_image_dir"] = osp.join(
            imagenet_dir, "ILSVRC/Data/CLS-LOC/train")
        kwargs["val_image_dir"]   = osp.join(
            imagenet_dir, "ILSVRC/Data/CLS-LOC/val")
    elif dataset == "caltech" and caltech_dir is not None:
        kwargs["image_dir"] = osp.join(
            caltech_dir, "caltech101/101_ObjectCategories")
    return kwargs


# ─────────────────────────────────────────────────────────────────────────────
# Classification model
# ─────────────────────────────────────────────────────────────────────────────

class ClassificationModel(nn.Module):

    def __init__(self, num_classes: int, backbone: str = "resnet50"):
        super().__init__()
        self.backbone = backbone

        if backbone == "resnet50":
            self.base_model = resnet50(
                weights=ResNet50_Weights.DEFAULT)
            self.out = nn.Linear(2048, num_classes)

        elif backbone == "deit":
            self.processor  = AutoImageProcessor.from_pretrained(
                "facebook/deit-base-distilled-patch16-224")
            self.base_model = DeiTModel.from_pretrained(
                "facebook/deit-base-distilled-patch16-224")
            self.out = nn.Linear(768, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone == "resnet50":
            with torch.no_grad():
                x = self.base_model.conv1(x)
                x = self.base_model.bn1(x)
                x = self.base_model.relu(x)
                x = self.base_model.maxpool(x)
                x = self.base_model.layer1(x)
                x = self.base_model.layer2(x)
                x = self.base_model.layer3(x)
                x = self.base_model.layer4(x)
                x = self.base_model.avgpool(x)
                x = torch.flatten(x, 1)

        elif self.backbone == "deit":
            with torch.no_grad():
                x = self.base_model(x)[0][:, 0, :]

        return self.out(x)


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation builder helper
# ─────────────────────────────────────────────────────────────────────────────

def build_augmentation(
    aug                  : Optional[List[str]],
    strength             : Optional[List[float]],
    guidance_scale       : Optional[List[float]],
    mask                 : Optional[List[bool]],
    inverted             : Optional[List[bool]],
    probs                : Optional[List[float]],
    compose              : str,
    embed_path           : str,
    model_path           : str,
    prompt               : str,
    tokens_per_class     : int,
    erasure_ckpt_path    : Optional[str],
    use_selector         : bool            = False,
    selector_ckpt        : Optional[str]   = None,
    num_candidates       : int             = 4,
    diversity_beta       : float           = 0.1,
    memory_bank_size     : int             = 100,
    memory_sim_mode      : str             = SimilarityMode.MAX,
    memory_update_mode   : str             = UpdateMode.FIFO,
    selection_mode       : str             = "argmax",
    clip_model_name      : str             = "ViT-B/32",
    n_prototypes         : int             = 1,
    load_memory_path     : Optional[str]   = None,
    device               : str             = "cuda",
):
    """
    Returns None if aug is None.
    When num_synthetic=0 (pre-generated mode), the augmentation object
    is still built so that load_synthetic_examples_from_dir() works,
    but the diffusion pipeline is NOT called during training.
    """
    if aug is None:
        return None

    base_aug = COMPOSERS[compose]([
        AUGMENTATIONS[a](
            embed_path        = embed_path,
            model_path        = model_path,
            prompt            = prompt,
            strength          = s,
            guidance_scale    = g,
            mask              = m,
            inverted          = inv,
            erasure_ckpt_path = erasure_ckpt_path,
            tokens_per_class  = tokens_per_class,
        )
        for (a, g, s, m, inv) in zip(
            aug, guidance_scale, strength, mask, inverted)
    ], probs=probs)

    if not use_selector:
        return base_aug

    print(
        f"[train_classifier] Wrapping aug with "
        f"CandidateSelectionAugmentation "
        f"(K={num_candidates}, "
        f"selector_ckpt={selector_ckpt or 'CLIP-top1 fallback'}, "
        f"diversity_beta={diversity_beta})"
    )

    selection_aug = CandidateSelectionAugmentation(
        base_aug           = base_aug,
        selector_ckpt      = selector_ckpt,
        num_candidates     = num_candidates,
        memory_bank_size   = memory_bank_size,
        memory_sim_mode    = memory_sim_mode,
        memory_update_mode = memory_update_mode,
        diversity_beta     = diversity_beta,
        selection_mode     = selection_mode,
        clip_model_name    = clip_model_name,
        n_prototypes       = n_prototypes,
        device             = device,
        prompt_template    = prompt,
    )

    if load_memory_path is not None:
        print(f"[train_classifier] Loading memory bank "
              f"from {load_memory_path}")
        selection_aug.load_memory(load_memory_path)

    return selection_aug


# ───────────────────────────���─────────────────────────────────────────────────
# Main experiment function
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(
    examples_per_class   : int   = 0,
    seed                 : int   = 0,
    dataset              : str   = "spurge",
    num_synthetic        : int   = 100,
    iterations_per_epoch : int   = 200,
    num_epochs           : int   = 50,
    batch_size           : int   = 32,
    aug                  : List[str]   = None,
    strength             : List[float] = None,
    guidance_scale       : List[float] = None,
    mask                 : List[bool]  = None,
    inverted             : List[bool]  = None,
    probs                : List[float] = None,
    compose              : str   = "parallel",
    synthetic_probability: float = 0.5,
    synthetic_dir        : str   = DEFAULT_SYNTHETIC_DIR,
    embed_path           : str   = DEFAULT_EMBED_PATH,
    model_path           : str   = DEFAULT_MODEL_PATH,
    prompt               : str   = DEFAULT_PROMPT,
    tokens_per_class     : int   = 4,
    use_randaugment      : bool  = False,
    use_cutmix           : bool  = False,
    erasure_ckpt_path    : str   = None,
    image_size           : int   = 256,
    classifier_backbone  : str   = "resnet50",
    # ── Dataset path arguments ─────────────────────────────────────────────────
    pascal_dir           : Optional[str] = None,
    coco_dir             : Optional[str] = None,
    flowers_dir          : Optional[str] = None,
    imagenet_dir         : Optional[str] = None,
    caltech_dir          : Optional[str] = None,
    # ── Propose-Select arguments ───────────────────────────────────────────────
    use_selector         : bool          = False,
    selector_ckpt        : Optional[str] = None,
    num_candidates       : int           = 4,
    diversity_beta       : float         = 0.1,
    memory_bank_size     : int           = 100,
    memory_sim_mode      : str           = SimilarityMode.MAX,
    memory_update_mode   : str           = UpdateMode.FIFO,
    selection_mode       : str           = "argmax",
    clip_model_name      : str           = "ViT-B/32",
    n_prototypes         : int           = 1,
    load_memory_path     : Optional[str] = None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Build augmentation ────────────────────────────────────────────────────
    augmentation = build_augmentation(
        aug                = aug,
        strength           = strength,
        guidance_scale     = guidance_scale,
        mask               = mask,
        inverted           = inverted,
        probs              = probs,
        compose            = compose,
        embed_path         = embed_path,
        model_path         = model_path,
        prompt             = prompt,
        tokens_per_class   = tokens_per_class,
        erasure_ckpt_path  = erasure_ckpt_path,
        use_selector       = use_selector,
        selector_ckpt      = selector_ckpt,
        num_candidates     = num_candidates,
        diversity_beta     = diversity_beta,
        memory_bank_size   = memory_bank_size,
        memory_sim_mode    = memory_sim_mode,
        memory_update_mode = memory_update_mode,
        selection_mode     = selection_mode,
        clip_model_name    = clip_model_name,
        n_prototypes       = n_prototypes,
        load_memory_path   = load_memory_path,
        device             = device,
    )

    # ── Dataset path kwargs ───────────────────────────────────────────────────
    ds_kwargs = build_dataset_kwargs(
        dataset      = dataset,
        pascal_dir   = pascal_dir,
        coco_dir     = coco_dir,
        flowers_dir  = flowers_dir,
        imagenet_dir = imagenet_dir,
        caltech_dir  = caltech_dir,
    )

    # ── Train dataset ─────────────────────────────────────────────────────────
    train_dataset = DATASETS[dataset](
        split                 = "train",
        examples_per_class    = examples_per_class,
        synthetic_probability = synthetic_probability,
        synthetic_dir         = synthetic_dir,
        use_randaugment       = use_randaugment,
        generative_aug        = augmentation,
        seed                  = seed,
        image_size            = (image_size, image_size),
        **ds_kwargs,
    )

    # ── Load or generate synthetic examples ───────────────────────────────────
    # num_synthetic > 0 : generate on-the-fly (original behavior)
    # num_synthetic == 0: load pre-generated images from synthetic_dir  ← NEW
    if num_synthetic > 0 and augmentation is not None:
        train_dataset.generate_augmentations(num_synthetic)
    elif num_synthetic == 0 \
            and augmentation is not None \
            and synthetic_dir is not None \
            and osp.isdir(synthetic_dir):
        train_dataset.load_synthetic_examples_from_dir()  # ← NEW

    # ── CutMix ────────────────────────────────────────────────────────────────
    cutmix_dataset = None
    if use_cutmix and IS_CUTMIX_INSTALLED:
        cutmix_dataset = CutMix(
            train_dataset, beta=1.0, prob=0.5,
            num_mix=2, num_class=train_dataset.num_classes)

    train_sampler = torch.utils.data.RandomSampler(
        cutmix_dataset if cutmix_dataset is not None else train_dataset,
        replacement=True,
        num_samples=batch_size * iterations_per_epoch,
    )

    train_dataloader = DataLoader(
        cutmix_dataset if cutmix_dataset is not None else train_dataset,
        batch_size  = batch_size,
        sampler     = train_sampler,
        num_workers = 4,
    )

    # ── Val dataset ───────────────────────────────────────────────────────────
    val_dataset = DATASETS[dataset](
        split      = "val",
        seed       = seed,
        image_size = (image_size, image_size),
        **ds_kwargs,
    )

    val_sampler = torch.utils.data.RandomSampler(
        val_dataset, replacement=True,
        num_samples=batch_size * iterations_per_epoch,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size  = batch_size,
        sampler     = val_sampler,
        num_workers = 4,
    )

    # ── Model + optimizer ─────────────────────────────────────────────────────
    model = ClassificationModel(
        train_dataset.num_classes,
        backbone=classifier_backbone,
    ).cuda()

    optim = torch.optim.Adam(model.parameters(), lr=0.0001)

    records = []

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in trange(num_epochs, desc="Training Classifier"):

        model.train()

        epoch_loss = torch.zeros(
            train_dataset.num_classes,
            dtype=torch.float32, device="cuda")
        epoch_accuracy = torch.zeros(
            train_dataset.num_classes,
            dtype=torch.float32, device="cuda")
        epoch_size = torch.zeros(
            train_dataset.num_classes,
            dtype=torch.float32, device="cuda")

        for image, label in train_dataloader:
            image, label = image.cuda(), label.cuda()

            logits     = model(image)
            prediction = logits.argmax(dim=1)

            loss = F.cross_entropy(
                logits, label, reduction="none")
            if len(label.shape) > 1:
                label = label.argmax(dim=1)

            accuracy = (prediction == label).float()

            optim.zero_grad()
            loss.mean().backward()
            optim.step()

            with torch.no_grad():
                epoch_size.scatter_add_(
                    0, label, torch.ones_like(loss))
                epoch_loss.scatter_add_(0, label, loss)
                epoch_accuracy.scatter_add_(0, label, accuracy)

        training_loss     = (epoch_loss / epoch_size.clamp(
            min=1)).cpu().numpy()
        training_accuracy = (epoch_accuracy / epoch_size.clamp(
            min=1)).cpu().numpy()

        model.eval()

        epoch_loss     = torch.zeros(
            train_dataset.num_classes,
            dtype=torch.float32, device="cuda")
        epoch_accuracy = torch.zeros(
            train_dataset.num_classes,
            dtype=torch.float32, device="cuda")
        epoch_size     = torch.zeros(
            train_dataset.num_classes,
            dtype=torch.float32, device="cuda")

        for image, label in val_dataloader:
            image, label = image.cuda(), label.cuda()

            logits     = model(image)
            prediction = logits.argmax(dim=1)

            loss     = F.cross_entropy(
                logits, label, reduction="none")
            accuracy = (prediction == label).float()

            with torch.no_grad():
                epoch_size.scatter_add_(
                    0, label, torch.ones_like(loss))
                epoch_loss.scatter_add_(0, label, loss)
                epoch_accuracy.scatter_add_(0, label, accuracy)

        validation_loss     = (epoch_loss / epoch_size.clamp(
            min=1)).cpu().numpy()
        validation_accuracy = (epoch_accuracy / epoch_size.clamp(
            min=1)).cpu().numpy()

        records.append(dict(
            seed=seed,
            examples_per_class=examples_per_class,
            epoch=epoch,
            value=training_loss.mean(),
            metric="Loss",
            split="Training",
        ))
        records.append(dict(
            seed=seed,
            examples_per_class=examples_per_class,
            epoch=epoch,
            value=training_accuracy.mean(),
            metric="Accuracy",
            split="Training",
        ))
        records.append(dict(
            seed=seed,
            examples_per_class=examples_per_class,
            epoch=epoch,
            value=validation_loss.mean(),
            metric="Loss",
            split="Validation",
        ))
        records.append(dict(
            seed=seed,
            examples_per_class=examples_per_class,
            epoch=epoch,
            value=validation_accuracy.mean(),
            metric="Accuracy",
            split="Validation",
        ))

    return records


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        "Few-Shot Baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Original arguments ────────────────────────────────────────────────────
    parser.add_argument("--logdir", type=str, default="few_shot_combined")
    parser.add_argument("--model-path", type=str,
                        default="CompVis/stable-diffusion-v1-4")
    parser.add_argument("--prompt", type=str,
                        default="a photo of a {name}")
    parser.add_argument("--synthetic-probability", type=float, default=0.5)
    parser.add_argument("--synthetic-dir", type=str,
                        default=DEFAULT_SYNTHETIC_DIR)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--classifier-backbone", type=str,
                        default="resnet50", choices=["resnet50", "deit"])
    parser.add_argument("--iterations-per-epoch", type=int, default=200)
    parser.add_argument("--num-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-synthetic", type=int, default=15)
    parser.add_argument("--num-trials", type=int, default=8)
    parser.add_argument("--examples-per-class", nargs="+", type=int,
                        default=[1, 2, 4, 8, 16])
    parser.add_argument("--embed-path", type=str, default=DEFAULT_EMBED_PATH)
    parser.add_argument("--dataset", type=str, default="pascal",
                        choices=["spurge", "imagenet", "coco",
                                 "pascal", "flowers", "caltech"])
    parser.add_argument("--aug", nargs="+", type=str, default=None,
                        choices=["real-guidance", "textual-inversion",
                                 "multi-token-inversion"])
    parser.add_argument("--strength", nargs="+", type=float, default=None)
    parser.add_argument("--guidance-scale", nargs="+", type=float,
                        default=None)
    parser.add_argument("--mask", nargs="+", type=int, default=None,
                        choices=[0, 1])
    parser.add_argument("--inverted", nargs="+", type=int, default=None,
                        choices=[0, 1])
    parser.add_argument("--probs", nargs="+", type=float, default=None)
    parser.add_argument("--compose", type=str, default="parallel",
                        choices=["parallel", "sequential"])
    parser.add_argument("--erasure-ckpt-path", type=str, default=None)
    parser.add_argument("--use-randaugment", action="store_true")
    parser.add_argument("--use-cutmix", action="store_true")
    parser.add_argument("--tokens-per-class", type=int, default=4)

    # ── Dataset path arguments ─────────────────────────────────────────────────
    parser.add_argument("--pascal-dir", type=str, default=None,
                        help="Root of PASCAL VOC2012.")
    parser.add_argument("--coco-dir", type=str, default=None,
                        help="Root of COCO dataset.")
    parser.add_argument("--flowers-dir", type=str, default=None,
                        help="Root of Flowers102 dataset.")
    parser.add_argument("--imagenet-dir", type=str, default=None,
                        help="Root of ImageNet dataset.")
    parser.add_argument("--caltech-dir", type=str, default=None,
                        help="Root of Caltech101 dataset.")

    # ── Propose-Select arguments ───────────────────────────────────────────────
    parser.add_argument("--use-selector", action="store_true")
    parser.add_argument("--selector-ckpt", type=str, default=None)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--diversity-beta", type=float, default=0.1)
    parser.add_argument("--memory-bank-size", type=int, default=100)
    parser.add_argument("--memory-sim-mode", type=str,
                        default=SimilarityMode.MAX,
                        choices=[SimilarityMode.MAX,
                                 SimilarityMode.MEAN,
                                 SimilarityMode.TOPK_MEAN])
    parser.add_argument("--memory-update-mode", type=str,
                        default=UpdateMode.FIFO,
                        choices=[UpdateMode.FIFO,
                                 UpdateMode.MOMENTUM,
                                 UpdateMode.RESERVOIR])
    parser.add_argument("--selection-mode", type=str, default="argmax",
                        choices=["argmax", "sample"])
    parser.add_argument("--clip-model", type=str, default="ViT-B/32",
                        choices=["ViT-B/32", "ViT-B/16", "ViT-L/14"])
    parser.add_argument("--n-prototypes", type=int, default=1)
    parser.add_argument("--load-memory", type=str, default=None)

    args = parser.parse_args()

    # ── Distributed setup ──────────────────────���──────────────────────────────
    try:
        rank       = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    except KeyError:
        rank, world_size = 0, 1

    torch.cuda.set_device(rank % torch.cuda.device_count())
    print(f"Initialized process {rank} / {world_size}")
    os.makedirs(args.logdir, exist_ok=True)

    all_trials = []

    options = product(range(args.num_trials), args.examples_per_class)
    options = np.array(list(options))
    options = np.array_split(options, world_size)[rank]

    for seed, examples_per_class in options.tolist():

        hyperparameters = dict(
            examples_per_class    = examples_per_class,
            seed                  = seed,
            dataset               = args.dataset,
            num_epochs            = args.num_epochs,
            iterations_per_epoch  = args.iterations_per_epoch,
            batch_size            = args.batch_size,
            model_path            = args.model_path,
            synthetic_probability = args.synthetic_probability,
            num_synthetic         = args.num_synthetic,
            prompt                = args.prompt,
            tokens_per_class      = args.tokens_per_class,
            aug                   = args.aug,
            strength              = args.strength,
            guidance_scale        = args.guidance_scale,
            mask                  = args.mask,
            inverted              = args.inverted,
            probs                 = args.probs,
            compose               = args.compose,
            use_randaugment       = args.use_randaugment,
            use_cutmix            = args.use_cutmix,
            erasure_ckpt_path     = args.erasure_ckpt_path,
            image_size            = args.image_size,
            classifier_backbone   = args.classifier_backbone,
            # ── Dataset paths ─────────────────────────────────────────────────
            pascal_dir            = args.pascal_dir,
            coco_dir              = args.coco_dir,
            flowers_dir           = args.flowers_dir,
            imagenet_dir          = args.imagenet_dir,
            caltech_dir           = args.caltech_dir,
            # ── Propose-Select ────────────────────────────────────────────────
            use_selector          = args.use_selector,
            selector_ckpt         = args.selector_ckpt,
            num_candidates        = args.num_candidates,
            diversity_beta        = args.diversity_beta,
            memory_bank_size      = args.memory_bank_size,
            memory_sim_mode       = args.memory_sim_mode,
            memory_update_mode    = args.memory_update_mode,
            selection_mode        = args.selection_mode,
            clip_model_name       = args.clip_model,
            n_prototypes          = args.n_prototypes,
            load_memory_path      = args.load_memory,
        )

        synthetic_dir = args.synthetic_dir.format(**{
            k: v for k, v in hyperparameters.items()
            if k in ["dataset", "aug", "seed", "examples_per_class"]})
        embed_path = args.embed_path.format(**{
            k: v for k, v in hyperparameters.items()
            if k in ["dataset", "seed", "examples_per_class"]})

        all_trials.extend(run_experiment(
            synthetic_dir = synthetic_dir,
            embed_path    = embed_path,
            **hyperparameters,
        ))

        path = os.path.join(
            args.logdir, f"results_{seed}_{examples_per_class}.csv")
        pd.DataFrame.from_records(all_trials).to_csv(path)
        print(f"[rank {rank}] n={examples_per_class} saved to: {path}")