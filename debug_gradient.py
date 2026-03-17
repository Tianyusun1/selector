"""
扩大规模诊断（新架构 CandidateQualitySelector）：
  - 用多个真实样本（N_SAMPLES）
  - 模拟 N_STEPS 步训练，观察 loss 曲线
  - 真正对比 加法teacher vs 减法teacher（各自独立计算，不复用）
  - 检测 logits_std 是否过快增长（过拟合信号）
  - 跨样本一致性：同一模型对不同样本的 logits_std
"""
import torch
import torch.nn.functional as F
import os, os.path as osp, random
import numpy as np
from torchvision.transforms.functional import to_pil_image

random.seed(0); np.random.seed(0); torch.manual_seed(0)

PASCAL_DIR = "/home/610-sty/money/da-fusion-main/data/VOCdevkit/VOC2012"
DEVICE     = "cuda"
K          = 4
ALPHA_SRC  = 0.3
N_SAMPLES  = 8
N_STEPS    = 30
ACCUM      = 4

# ─────────────────────────────────────────────────────────────────────────────
# 加载
# ───────────────────────────────────���─────────────────────────────────────────
from semantic_aug.datasets.pascal import PASCALDataset
ds = PASCALDataset(
    split="train", examples_per_class=4, seed=0,
    generative_aug=None, synthetic_probability=0.0,
    train_image_set=osp.join(PASCAL_DIR, "ImageSets/Segmentation/train.txt"),
    val_image_set  =osp.join(PASCAL_DIR, "ImageSets/Segmentation/val.txt"),
    image_dir      =osp.join(PASCAL_DIR, "JPEGImages"),
    label_dir      =osp.join(PASCAL_DIR, "SegmentationClass"),
    instance_dir   =osp.join(PASCAL_DIR, "SegmentationObject"),
)

from semantic_aug.augmentations.selection import FrozenCLIPEncoder
clip = FrozenCLIPEncoder("ViT-B/32", device=DEVICE)

from semantic_aug.augmentations.real_guidance import RealGuidance
aug = RealGuidance(
    model_path="/home/public/stable-diffusion-v1-5",
    prompt="a photo of a {name}", strength=0.5, guidance_scale=7.5,
)

from semantic_aug.selector.model import (
    MemoryConditionedMambaSelector, MambaSelectorConfig)
from semantic_aug.selector.losses import (
    SelectorLoss, SelectorLossConfig, compute_teacher_scores)
from semantic_aug.augmentations.memory import DiversityMemory

# ── 新架构配置（d_model=128, n_layers=2 作为 n_heads）─────────────────────────
config = MambaSelectorConfig(
    d_clip=512, d_model=128, n_layers=2,
    d_state=16, d_conv=4, expand=2,
    n_prototypes=1, dropout=0.1,
    use_gate=True, num_candidates=K,
)

# 打印一次确认架构
_tmp = MemoryConditionedMambaSelector(config).to(DEVICE)
print(f"Architecture : {_tmp.__class__.__name__}")
print(f"Selector params: {_tmp.num_parameters():,}  "
      f"(旧Mamba=8,656,905, 新CQS应<300K)")
del _tmp

memory    = DiversityMemory(embedding_dim=512, bank_size=100, device=DEVICE)
criterion = SelectorLoss(SelectorLossConfig(
    lambda_rank=1.0, lambda_sem=1.0,
    lambda_div=0.1,  lambda_perm=0.05,
    tau=0.02, alpha_src=ALPHA_SRC,
))

# ─────────────────────────────────────────────────────────────────────────────
# 预生成 N_SAMPLES 个批次
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'─'*60}")
print(f"预生成 {N_SAMPLES} 个样本批次...")

batches = []
teacher_ranges_add  = []
teacher_ranges_sub  = []
teacher_ranges_text = []

for si in range(N_SAMPLES):
    sample   = ds[si]
    image    = sample[0]; label = sample[1]
    metadata = sample[2] if len(sample) == 3 \
               else {"name": ds.class_names[label]}

    img_t = image.float()
    if img_t.min() < 0: img_t = img_t * 0.5 + 0.5
    pil_img    = to_pil_image(img_t.clamp(0, 1))
    class_name = metadata.get("name", str(label))
    prompt     = f"a photo of a {class_name}"

    candidates = []
    for _ in range(K):
        try:
            aug_img, _ = aug(pil_img, label, metadata)
            if aug_img is not None:
                candidates.append(aug_img)
        except:
            pass
    while len(candidates) < K:
        candidates.append(candidates[-1])

    with torch.no_grad():
        cand_embs = clip.encode_images(candidates)   # (K, D)
        src_emb   = clip.encode_image(pil_img)       # (D,)
        text_emb  = clip.encode_text(prompt)         # (D,)

        # ── text-only（基线）─────────────────────────────────────────────────
        t_text = compute_teacher_scores(
            cand_embs.unsqueeze(0), text_emb.unsqueeze(0),
            source_embedding=None, alpha_src=0.0,
        ).squeeze(0)

        # ── src_sim（用于手动计算加/减法）───────────────────────────────────
        c_norm = F.normalize(cand_embs.float(), dim=-1)
        s_norm = F.normalize(src_emb.float().unsqueeze(0), dim=-1)
        src_sim = torch.mv(c_norm, s_norm.squeeze(0))   # (K,)

        # ── 加法 teacher（旧版，WRONG方向）：text + α·src ─────────────────
        t_add = (1.0 - ALPHA_SRC) * t_text + ALPHA_SRC * src_sim

        # ── 减法 teacher（新版，CORRECT方向）：text - α·src ───────────────
        # 注意：新版 compute_teacher_scores 已经是减法，
        # 但这里手动算保证对比的独立性
        t_sub = t_text - ALPHA_SRC * src_sim

    r_text = (t_text.max() - t_text.min()).item()
    r_add  = (t_add.max()  - t_add.min()).item()
    r_sub  = (t_sub.max()  - t_sub.min()).item()
    teacher_ranges_text.append(r_text)
    teacher_ranges_add.append(r_add)
    teacher_ranges_sub.append(r_sub)

    # 方向验证
    best_add     = t_add.argmax().item()
    best_sub     = t_sub.argmax().item()
    src_sorted   = src_sim.argsort().tolist()          # index 0 = 最低 src_sim
    src_rank_add = src_sorted.index(best_add) + 1      # 1=最低src_sim(最好)
    src_rank_sub = src_sorted.index(best_sub) + 1

    mem_sims = memory.batch_similarity(class_name, cand_embs).detach()

    batches.append({
        "cand_b"      : cand_embs.unsqueeze(0),
        "src_b"       : src_emb.unsqueeze(0),
        "text_b"      : text_emb.unsqueeze(0),
        "teacher_add" : t_add.unsqueeze(0),
        "teacher_sub" : t_sub.unsqueeze(0),
        "teacher_text": t_text.unsqueeze(0),
        "mem_sims"    : mem_sims.unsqueeze(0),
        "class_name"  : class_name,
        "src_rank_add": src_rank_add,
        "src_rank_sub": src_rank_sub,
        "src_sim"     : src_sim,
        "t_add_vals"  : t_add.cpu().numpy().round(4),
        "t_sub_vals"  : t_sub.cpu().numpy().round(4),
    })
    print(f"  sample {si:2d} [{class_name:12s}] "
          f"text_range={r_text:.4f}  "
          f"add_range={r_add:.4f}  "
          f"sub_range={r_sub:.4f}  │  "
          f"add选cand{best_add}(src排名{src_rank_add}/4)  "
          f"sub选cand{best_sub}(src排名{src_rank_sub}/4)")

print(f"\n平均 teacher range:")
print(f"  text-only : {np.mean(teacher_ranges_text):.5f}")
print(f"  加法(+src): {np.mean(teacher_ranges_add):.5f}  "
      f"(amplify {np.mean(teacher_ranges_add)/max(np.mean(teacher_ranges_text),1e-8):.1f}×)")
print(f"  减法(-src): {np.mean(teacher_ranges_sub):.5f}  "
      f"(amplify {np.mean(teacher_ranges_sub)/max(np.mean(teacher_ranges_text),1e-8):.1f}×)")

print(f"\n方向验证（减法应选 src_sim 排名1或2 的候选，即最不像原图的）:")
add_correct = sum(1 for b in batches if b["src_rank_add"] <= 2)
sub_correct = sum(1 for b in batches if b["src_rank_sub"] <= 2)
print(f"  加法teacher 选出低src_sim候选: {add_correct}/{N_SAMPLES}  ← 期望低")
print(f"  减法teacher 选出低src_sim候选: {sub_correct}/{N_SAMPLES}  ← 期望高")

# ─────────────────────────────────────────────────────────────────────────────
# 模拟训练对比
# ─────────────────────────────────────────────────────────────────────────────

def run_training_sim(teacher_key, n_steps, accum):
    torch.manual_seed(42)
    sel = MemoryConditionedMambaSelector(config).to(DEVICE)
    sel.train()
    opt = torch.optim.AdamW(sel.parameters(), lr=3e-4, weight_decay=1e-4)

    results     = []
    accum_loss  = torch.tensor(0.0, device=DEVICE)
    accum_cnt   = 0
    opt.zero_grad()

    for step in range(n_steps):
        b = batches[step % len(batches)]
        logits    = sel(b["cand_b"], b["src_b"], b["text_b"], None)
        loss_dict = criterion(
            logits=logits,
            teacher_scores=b[teacher_key],
            mem_sims=b["mem_sims"],
            logits_perm=None,
        )
        (loss_dict["total"] / accum).backward()
        accum_loss = accum_loss + loss_dict["total"].detach()
        accum_cnt += 1

        if accum_cnt >= accum:
            torch.nn.utils.clip_grad_norm_(sel.parameters(), 1.0)
            opt.step(); opt.zero_grad()
            results.append({
                "step"       : step + 1,
                "total"      : (accum_loss / accum_cnt).item(),
                "rank"       : loss_dict["rank"].item(),
                "logits_std" : logits.std().item(),
            })
            accum_loss = torch.tensor(0.0, device=DEVICE)
            accum_cnt  = 0

    return results

print(f"\n{'─'*60}")
print(f"模拟训练对比（{N_STEPS}步, accum={ACCUM}, {N_SAMPLES}样本轮换）:")
print(f"  注意：加法/减法是两个独立模型，seed相同，teacher不同")
print(f"\n  {'step':>4} │ {'rank(加法)':>10} {'std(加法)':>10} │ "
      f"{'rank(减法)':>10} {'std(减法)':>10}")
print(f"  {'─'*4}-+{'─'*11}{'─'*11}-+{'─'*11}{'─'*11}")

res_add = run_training_sim("teacher_add", N_STEPS, ACCUM)
res_sub = run_training_sim("teacher_sub", N_STEPS, ACCUM)

for ra, rs in zip(res_add, res_sub):
    marker = " ←" if rs["rank"] < ra["rank"] else ""
    print(f"  {ra['step']:>4} │ {ra['rank']:>10.4f} {ra['logits_std']:>10.4f} │ "
          f"{rs['rank']:>10.4f} {rs['logits_std']:>10.4f}{marker}")

print(f"\n最终结果（step {N_STEPS}）:")
print(f"  加法teacher: rank={res_add[-1]['rank']:.4f}  "
      f"logits_std={res_add[-1]['logits_std']:.4f}")
print(f"  减法teacher: rank={res_sub[-1]['rank']:.4f}  "
      f"logits_std={res_sub[-1]['logits_std']:.4f}")
better = "减法" if res_sub[-1]["rank"] < res_add[-1]["rank"] else "加法"
print(f"  → {better}teacher 最终 rank 更低（更好）")

# ─────────────────────────────────────────────────────────────────────────────
# 跨样本 logits_std（检测过拟合）
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'─'*60}")
print(f"跨样本 logits_std 检查（减法teacher训练{N_STEPS}步后）:")

torch.manual_seed(42)
sel_final = MemoryConditionedMambaSelector(config).to(DEVICE)
sel_final.train()
opt_final = torch.optim.AdamW(
    sel_final.parameters(), lr=3e-4, weight_decay=1e-4)
opt_final.zero_grad()
accum_loss = torch.tensor(0.0, device=DEVICE); accum_cnt = 0

for step in range(N_STEPS):
    b = batches[step % len(batches)]
    logits    = sel_final(b["cand_b"], b["src_b"], b["text_b"], None)
    loss_dict = criterion(
        logits=logits,
        teacher_scores=b["teacher_sub"],
        mem_sims=b["mem_sims"], logits_perm=None,
    )
    (loss_dict["total"] / ACCUM).backward()
    accum_loss = accum_loss + loss_dict["total"].detach()
    accum_cnt += 1
    if accum_cnt >= ACCUM:
        torch.nn.utils.clip_grad_norm_(sel_final.parameters(), 1.0)
        opt_final.step(); opt_final.zero_grad()
        accum_loss = torch.tensor(0.0, device=DEVICE); accum_cnt = 0

sel_final.eval()
stds = []
with torch.no_grad():
    for i, b in enumerate(batches):
        logits = sel_final(b["cand_b"], b["src_b"], b["text_b"], None)
        std    = logits.std().item()
        probs  = F.softmax(logits, dim=-1).squeeze(0)
        stds.append(std)
        # 显示选中的候选是否符合减法teacher的期望
        chosen  = probs.argmax().item()
        src_r   = b["src_sim"].argsort().tolist().index(chosen) + 1
        print(f"  sample {i:2d} [{b['class_name']:12s}] "
              f"std={std:.4f}  "
              f"probs={probs.cpu().numpy().round(3)}  "
              f"选cand{chosen}(src排名{src_r}/4)")

print(f"\n  logits_std: mean={np.mean(stds):.4f}  "
      f"max={np.max(stds):.4f}  min={np.min(stds):.4f}")
ratio = np.max(stds) / max(np.min(stds), 1e-8)
print(f"  max/min 比值: {ratio:.1f}×")
if ratio < 5:
    print(f"  ✅ 泛化好，模型大小合适")
elif ratio < 20:
    print(f"  ⚠️  轻微过拟合，可适当增大 dropout")
else:
    print(f"  ❌ 严重过拟合，需要缩小模型或增大正则化")

print(f"\n{'─'*60}")
print("诊断完成。")
print("  减法 rank 更低 + 方向验证 8/8 → losses.py 已正确")
print("  max/min < 5                   → 新模型大小合适，可以正式训练")