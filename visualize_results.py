# """
# 可视化三组实验结果
# 生成：
#   1. Val Accuracy 曲线对比图（主图）
#   2. 最佳 Val Acc 柱状图
#   3. Val Loss 曲线对比图
# """

# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# import numpy as np
# import os

# # ─────────────────────────────────────────────────────────────────────────────
# # 配置
# # ─────────────────────────────────────────────────────────────────────────────

# RESULTS = {
#     "No-aug"            : "results/no_aug/results_0_4.csv",
#     "DA-Fusion Baseline": "results/baseline_fixed/results_0_4.csv",
#     "Ours (Selector)"   : "results/selector_fixed/results_0_4.csv",
# }

# COLORS = {
#     "No-aug"            : "#888888",
#     "DA-Fusion Baseline": "#4C72B0",
#     "Ours (Selector)"   : "#DD4444",
# }

# LINESTYLES = {
#     "No-aug"            : "--",
#     "DA-Fusion Baseline": "-.",
#     "Ours (Selector)"   : "-",
# }

# OUTPUT_DIR = "figures"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # ─────────────────────────────────────────────────────────────────────────────
# # 读取数据
# # ─────────────────────────────────────────────────────────────────────────────

# def load_metric(csv_path, metric, split):
#     df = pd.read_csv(csv_path)
#     subset = df[(df["metric"] == metric) & (df["split"] == split)]
#     return subset.sort_values("epoch")["value"].values

# data = {}
# for name, path in RESULTS.items():
#     data[name] = {
#         "val_acc" : load_metric(path, "Accuracy", "Validation"),
#         "val_loss": load_metric(path, "Loss",     "Validation"),
#         "trn_acc" : load_metric(path, "Accuracy", "Training"),
#     }

# epochs = np.arange(len(next(iter(data.values()))["val_acc"]))

# # ─────────────────────────────────────────────────────────────────────────────
# # 图1：Val Accuracy 曲线
# # ─────────────────────────────────────────────────────────────────────────────

# fig, ax = plt.subplots(figsize=(8, 5))

# for name, d in data.items():
#     ax.plot(
#         epochs, d["val_acc"],
#         color     = COLORS[name],
#         linestyle = LINESTYLES[name],
#         linewidth = 2.0,
#         label     = f"{name}  (best={d['val_acc'].max():.1%})",
#         alpha     = 0.9,
#     )
#     # 标注最佳点
#     best_ep  = d["val_acc"].argmax()
#     best_val = d["val_acc"].max()
#     ax.scatter(best_ep, best_val,
#                color=COLORS[name], s=60, zorder=5)

# ax.set_xlabel("Epoch", fontsize=13)
# ax.set_ylabel("Validation Accuracy", fontsize=13)
# ax.set_title("PASCAL VOC 4-shot: Validation Accuracy", fontsize=14, fontweight="bold")
# ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
# ax.set_xlim(0, len(epochs) - 1)
# ax.set_ylim(0.60, 0.85)
# ax.legend(fontsize=11, loc="lower right")
# ax.grid(True, alpha=0.3)
# fig.tight_layout()
# fig.savefig(os.path.join(OUTPUT_DIR, "val_accuracy_curve.pdf"), dpi=300)
# fig.savefig(os.path.join(OUTPUT_DIR, "val_accuracy_curve.png"), dpi=300)
# print("Saved: val_accuracy_curve")

# # ─────────────────────────────────────────────────────────────────────────────
# # 图2：最佳 Val Acc 柱状图
# # ─────────────────────────────────────────────────────────────────────────────

# fig, ax = plt.subplots(figsize=(6, 5))

# names     = list(data.keys())
# best_accs = [data[n]["val_acc"].max() for n in names]
# colors    = [COLORS[n] for n in names]
# bars      = ax.bar(names, best_accs, color=colors,
#                    width=0.5, edgecolor="white", linewidth=1.2)

# # 数值标注
# for bar, val in zip(bars, best_accs):
#     ax.text(
#         bar.get_x() + bar.get_width() / 2,
#         val + 0.003,
#         f"{val:.1%}",
#         ha="center", va="bottom", fontsize=12, fontweight="bold",
#     )

# # 提升箭头（baseline → ours）
# baseline_val = data["DA-Fusion Baseline"]["val_acc"].max()
# ours_val     = data["Ours (Selector)"]["val_acc"].max()
# ax.annotate(
#     f"+{ours_val - baseline_val:.1%}",
#     xy=(2, ours_val), xytext=(1, ours_val + 0.01),
#     arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
#     fontsize=11, color="red", fontweight="bold",
# )

# ax.set_ylabel("Best Validation Accuracy", fontsize=13)
# ax.set_title("PASCAL VOC 4-shot: Best Accuracy", fontsize=14, fontweight="bold")
# ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
# ax.set_ylim(0.68, 0.83)
# ax.set_xticklabels(names, fontsize=10)
# ax.grid(True, axis="y", alpha=0.3)
# fig.tight_layout()
# fig.savefig(os.path.join(OUTPUT_DIR, "best_accuracy_bar.pdf"), dpi=300)
# fig.savefig(os.path.join(OUTPUT_DIR, "best_accuracy_bar.png"), dpi=300)
# print("Saved: best_accuracy_bar")

# # ─────────────────────────────────────────────────────────────────────────────
# # 图3：Val Loss 曲线
# # ─────────────────────────────────────────────────────────────────────────────

# fig, ax = plt.subplots(figsize=(8, 5))

# for name, d in data.items():
#     ax.plot(
#         epochs, d["val_loss"],
#         color     = COLORS[name],
#         linestyle = LINESTYLES[name],
#         linewidth = 2.0,
#         label     = name,
#         alpha     = 0.9,
#     )

# ax.set_xlabel("Epoch", fontsize=13)
# ax.set_ylabel("Validation Loss", fontsize=13)
# ax.set_title("PASCAL VOC 4-shot: Validation Loss", fontsize=14, fontweight="bold")
# ax.set_xlim(0, len(epochs) - 1)
# ax.legend(fontsize=11, loc="upper right")
# ax.grid(True, alpha=0.3)
# fig.tight_layout()
# fig.savefig(os.path.join(OUTPUT_DIR, "val_loss_curve.pdf"), dpi=300)
# fig.savefig(os.path.join(OUTPUT_DIR, "val_loss_curve.png"), dpi=300)
# print("Saved: val_loss_curve")

# # ─────────────────────────────────────────────────────────────────────────────
# # 图4：Training vs Validation Accuracy（三组合一，子图）
# # ─────────────────────────────────────────────────────────────────────────────

# fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

# for ax, (name, d) in zip(axes, data.items()):
#     ax.plot(epochs, d["trn_acc"],
#             color=COLORS[name], linestyle="--",
#             linewidth=1.5, alpha=0.7, label="Train")
#     ax.plot(epochs, d["val_acc"],
#             color=COLORS[name], linestyle="-",
#             linewidth=2.0, label="Val")
#     ax.set_title(name, fontsize=12, fontweight="bold")
#     ax.set_xlabel("Epoch", fontsize=11)
#     ax.yaxis.set_major_formatter(
#         plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
#     ax.set_ylim(0.60, 1.05)
#     ax.legend(fontsize=10)
#     ax.grid(True, alpha=0.3)
#     best = d["val_acc"].max()
#     ax.axhline(best, color=COLORS[name],
#                linestyle=":", linewidth=1.2, alpha=0.6)
#     ax.text(48, best + 0.005, f"{best:.1%}",
#             ha="right", fontsize=9, color=COLORS[name])

# axes[0].set_ylabel("Accuracy", fontsize=12)
# fig.suptitle("PASCAL VOC 4-shot: Train vs Validation Accuracy",
#              fontsize=13, fontweight="bold")
# fig.tight_layout()
# fig.savefig(os.path.join(OUTPUT_DIR, "train_val_comparison.pdf"), dpi=300)
# fig.savefig(os.path.join(OUTPUT_DIR, "train_val_comparison.png"), dpi=300)
# print("Saved: train_val_comparison")

# print(f"\n所有图片已保存到 {OUTPUT_DIR}/")

# # ─────────────────────────────────────────────────────────────────────────────
# # 打印数值汇总
# # ─────────────────────────────────────────────────────────────────────────────

# print("\n" + "="*55)
# print(f"{'Method':<25} {'Best Val':>9} {'Epoch':>7} {'Last Val':>9}")
# print("="*55)
# for name, d in data.items():
#     best_ep  = d["val_acc"].argmax()
#     best_val = d["val_acc"].max()
#     last_val = d["val_acc"][-1]
#     print(f"{name:<25} {best_val:>8.1%} {best_ep:>7d} {last_val:>8.1%}")
# print("="*55)

"""
可视化 Propose-Select 过程：
  每类取 SAMPLES_PER_CLASS 张源图，展示 K 个候选 + selector 选中结果
  标题只显示 p= 和 clip=，无边框，无箭头
"""

import os
import os.path as osp
import torch
import numpy as np
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision.transforms.functional import to_pil_image
import torch.nn.functional as F

from semantic_aug.datasets.pascal import PASCALDataset
from semantic_aug.augmentations.real_guidance import RealGuidance
from semantic_aug.augmentations.compose import ComposeParallel
from semantic_aug.augmentations.selection import CandidateSelectionAugmentation
from semantic_aug.augmentations.memory import SimilarityMode, UpdateMode

# ─────────────────────────────────────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────────────────────────────────────

PASCAL_DIR    = "/home/610-sty/money/da-fusion-main/data/VOCdevkit/VOC2012"
MODEL_PATH    = "/home/public/stable-diffusion-v1-5"
SELECTOR_CKPT = "selector_ckpt/pascal_4shot_seed0/best"

NUM_CANDIDATES    = 4
SAMPLES_PER_CLASS = 3   # 每类取几张源图

CLASSES_TO_VIS = [
    "airplane", "bicycle", "bird", "boat", "bus",
    "cat", "car", "dog", "horse", "person",
]

OUTPUT_DIR = "figures/selection_process"
SEED = 0

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────────────────────────────────────

def to_pil(img):
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, torch.Tensor):
        t = img.float()
        if t.min() < 0:
            t = t * 0.5 + 0.5
        return to_pil_image(t.clamp(0, 1)).convert("RGB")
    if isinstance(img, np.ndarray):
        arr = img if img.dtype == np.uint8 \
              else (img * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported type: {type(img)}")


def resize_pil(img, size=224):
    return img.resize((size, size), Image.LANCZOS)

# ─────────────────────────────────────────────────────────────────────────────
# 1. 加载数据集
# ─────────────────────────────────────────────────────────────────────────────

print("Loading dataset...")
dataset = PASCALDataset(
    split                 = "train",
    examples_per_class    = 4,
    seed                  = SEED,
    generative_aug        = None,
    synthetic_probability = 0.0,
    train_image_set = osp.join(PASCAL_DIR,
        "ImageSets/Segmentation/train.txt"),
    val_image_set   = osp.join(PASCAL_DIR,
        "ImageSets/Segmentation/val.txt"),
    image_dir       = osp.join(PASCAL_DIR, "JPEGImages"),
    label_dir       = osp.join(PASCAL_DIR, "SegmentationClass"),
    instance_dir    = osp.join(PASCAL_DIR, "SegmentationObject"),
)

# class_name → [dataset_idx, ...]
class_to_idxs = {}
for i in range(len(dataset)):
    name = dataset.get_metadata_by_idx(i)["name"]
    class_to_idxs.setdefault(name, []).append(i)

# ─────────────────────────────────────────────────────────────────────────────
# 2. 加载 augmentation + selector
# ─────────────────────────────────────────────────────────────────────────────

print("Loading diffusion pipeline & selector...")

base_aug = ComposeParallel([
    RealGuidance(
        model_path        = MODEL_PATH,
        prompt            = "a photo of a {name}",
        strength          = 0.5,
        guidance_scale    = 7.5,
        mask              = 0,
        inverted          = 0,
        erasure_ckpt_path = None,
    )
])

selector_aug = CandidateSelectionAugmentation(
    base_aug           = base_aug,
    selector_ckpt      = SELECTOR_CKPT,
    num_candidates     = NUM_CANDIDATES,
    memory_bank_size   = 100,
    memory_sim_mode    = SimilarityMode.MAX,
    memory_update_mode = UpdateMode.FIFO,
    diversity_beta     = 0.1,
    selection_mode     = "argmax",
    clip_model_name    = "ViT-B/32",
    n_prototypes       = 1,
    device             = device,
    prompt_template    = "a photo of a {name}",
)
print("Ready.\n")

# ─────────────────────────────────────────────────────────────────────────────
# 3. 生成候选 + 打分
# ────────────────────────���────────────────────────────────────────────────────

def generate_and_score(src_image, label, metadata):
    """
    返回：
      candidates_pil : List[PIL.Image]  K 张候选
      scores         : np.ndarray (K,)  归一化概率
      selected_idx   : int
      clip_text_sims : np.ndarray (K,)  CLIP-text 余弦相似度
    """
    class_name = metadata.get("name", str(label))
    prompt     = selector_aug.prompt_template.format(name=class_name)

    candidates = selector_aug._propose_candidates(src_image, label, metadata)
    if len(candidates) == 0:
        raise RuntimeError("No candidates generated.")

    cand_embs    = selector_aug.clip.encode_images(candidates)
    src_emb      = selector_aug.clip.encode_image(src_image)
    text_emb     = selector_aug.clip.encode_text(prompt)
    memory_proto = selector_aug._get_memory_proto(
        class_name, selector_aug.n_prototypes)
    mem_sims     = selector_aug.memory.batch_similarity(
        class_name, cand_embs)

    # CLIP-text 相似度（用于标题显示）
    clip_text_sims = F.cosine_similarity(
        cand_embs,
        text_emb.unsqueeze(0).expand_as(cand_embs), dim=-1
    ).cpu().numpy()

    # 打分
    if selector_aug.use_learned and selector_aug.selector is not None:
        idx, probs = selector_aug._select_learned(
            cand_embs, src_emb, text_emb, memory_proto, mem_sims)
    else:
        idx, probs = selector_aug._select_clip_top1(
            cand_embs, text_emb, mem_sims)

    selector_aug.memory.push(class_name, cand_embs[idx])

    candidates_pil = [to_pil(c) for c in candidates]
    scores         = probs.detach().cpu().numpy()
    return candidates_pil, scores, idx, clip_text_sims

# ─────────────────────────────────────────────────────────────────────────────
# 4. 单行可视化：[源图] [候选1] ... [候选K]
#    - 只显示 p= 和 clip=
#    - 无边框，无箭头
#    - 选中用红色加粗✓标注
# ─────────────────────────────────────────────────────────────────────────────

def visualize_selection_row(src_image, candidates, scores,
                            selected_idx, clip_text_sims,
                            class_name, sample_no, save_path):
    K   = len(candidates)
    fig, axes = plt.subplots(1, K + 1, figsize=(3.0 * (K + 1), 3.2))
    fig.patch.set_facecolor("#F8F8F8")

    # 源图
    axes[0].imshow(resize_pil(src_image))
    axes[0].set_title("Source", fontsize=10,
                      fontweight="bold", color="#333333", pad=6)
    axes[0].axis("off")

    # 候选图
    for i, (cand, score) in enumerate(zip(candidates, scores)):
        ax = axes[i + 1]
        ax.imshow(resize_pil(cand))
        ax.axis("off")

        is_sel = (i == selected_idx)
        col    = "#CC2222" if is_sel else "#666666"
        fw     = "bold"    if is_sel else "normal"
        prefix = "✓  "     if is_sel else ""
        ct     = clip_text_sims[i]

        ax.set_title(
            f"{prefix}p={score:.3f}   clip={ct:.3f}",
            fontsize=9, color=col, fontweight=fw, pad=4)

    fig.suptitle(
        f'"{class_name}"  sample #{sample_no}'
        f'  —  Propose & Select  (K={K})',
        fontsize=11, fontweight="bold", color="#222222", y=1.02)

    plt.tight_layout(pad=0.3)
    plt.savefig(save_path, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# 5. 主循环
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("Propose-Select Visualisation")
print("=" * 60)

all_row_paths = []

for class_name in CLASSES_TO_VIS:
    idxs = class_to_idxs.get(class_name, [])
    if not idxs:
        print(f"  [{class_name}] not found, skip.")
        continue

    for sno, ds_idx in enumerate(idxs[:SAMPLES_PER_CLASS]):
        print(f"  [{class_name}] sample {sno+1}/{min(SAMPLES_PER_CLASS, len(idxs))} ...")

        src_image = to_pil(dataset.get_image_by_idx(ds_idx))
        label     = dataset.get_label_by_idx(ds_idx)
        metadata  = dataset.get_metadata_by_idx(ds_idx)

        try:
            cands, scores, sel, clip_sims = generate_and_score(
                src_image, label, metadata)
        except Exception as e:
            print(f"    ERROR: {e}")
            continue

        print(f"    p={[f'{s:.3f}' for s in scores]}  "
              f"clip={[f'{c:.3f}' for c in clip_sims]}  "
              f"→ selected cand {sel+1}")

        save_path = osp.join(OUTPUT_DIR, f"{class_name}_s{sno+1}.png")
        visualize_selection_row(
            src_image, cands, scores, sel, clip_sims,
            class_name, sno + 1, save_path)
        all_row_paths.append(save_path)

# ─────────────────────────────────────────────────────────────────────────────
# 6. 拼合大图（所有行垂直拼接）
# ─────────────────────────────────────────────────────────────────────────────

if all_row_paths:
    print("\nBuilding combined figure...")
    row_imgs = [Image.open(p) for p in all_row_paths]
    max_w    = max(im.width  for im in row_imgs)
    total_h  = sum(im.height for im in row_imgs) + 6 * (len(row_imgs) - 1)

    canvas = Image.new("RGB", (max_w, total_h), color=(248, 248, 248))
    y = 0
    for im in row_imgs:
        canvas.paste(im, (0, y))
        y += im.height + 6

    out = osp.join(OUTPUT_DIR, "selection_combined.png")
    canvas.save(out, dpi=(160, 160))
    print(f"Combined figure → {out}")

print(f"\nDone.  Output: {OUTPUT_DIR}/")
print("Files:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {f}")