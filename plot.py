import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
import seaborn as sns

import os
import glob
import argparse
import math


def pretty(text):
    text = text.replace("_", " ")
    text = text.replace("-", " ")
    text = text.replace("/", " ")
    text = text.strip()
    prev_c = None
    out_str = []
    for c in text:
        if prev_c is not None and \
                prev_c.islower() and c.isupper():
            out_str.append(" ")
            prev_c = " "
        if prev_c is None or prev_c == " ":
            c = c.upper()
        out_str.append(c)
        prev_c = c
    return "".join(out_str)


if __name__ == "__main__":

    parser = argparse.ArgumentParser("Few-Shot Baseline")

    parser.add_argument(
        "--logdir", type=str,
        default="pascal-baselines",
        help="根目录，下面每个子目录对应一种方法")

    parser.add_argument(
        "--method-dirs", nargs="+", type=str,
        default=["no_aug", "baseline", "selector"],
        help="logdir 下的子目录名，顺序对应 method-names")

    parser.add_argument(
        "--method-names", nargs="+", type=str,
        default=[
            "No Augmentation",
            "DA-Fusion (Baseline)",
            "Ours (Selector)",
        ],
        help="图例中显示的方法名")

    parser.add_argument(
        "--dataset-name", type=str,
        default="PASCAL VOC",
        help="子图标题")

    parser.add_argument(
        "--name", type=str,
        default="results_pascal",
        help="输出文件名（不含后缀）")

    args = parser.parse_args()

    combined_dataframe = []

    for method_dir, method_name in zip(
            args.method_dirs, args.method_names):

        bpath = os.path.join(args.logdir, method_dir)
        if not os.path.isdir(bpath):
            print(f"[WARN] directory not found: {bpath}, skip.")
            continue

        files = list(glob.glob(os.path.join(bpath, "*.csv")))
        if len(files) == 0:
            print(f"[WARN] no CSV found in {bpath}, skip.")
            continue

        data = pd.concat(
            [pd.read_csv(x, index_col=0) for x in files],
            ignore_index=True)

        data = data[
            (data["metric"] == "Accuracy") &
            (data["split"]  == "Validation")
        ]

        def select_best_epoch(df):
            selected_row = df.loc[df["value"].idxmax()]
            return data[
                (data["epoch"] == selected_row["epoch"]) &
                (data["examples_per_class"] ==
                 selected_row["examples_per_class"])
            ]

        best = (data
                .groupby(["examples_per_class", "epoch"])["value"]
                .mean()
                .to_frame("value")
                .reset_index())
        best = best.groupby("examples_per_class").apply(
            select_best_epoch).reset_index(drop=True)

        best["method"]  = method_dir
        best["dataset"] = args.dataset_name
        combined_dataframe.append(best)
        print(f"  [{method_name}] loaded {len(files)} CSV(s), "
              f"n-shot values: "
              f"{sorted(best['examples_per_class'].unique().tolist())}")

    if len(combined_dataframe) == 0:
        raise RuntimeError("No data loaded. Check --logdir and --method-dirs.")

    combined_dataframe = pd.concat(combined_dataframe, ignore_index=True)

    combined_dataframe = pd.concat([
        combined_dataframe[combined_dataframe["method"] == m]
        for m in args.method_dirs
        if m in combined_dataframe["method"].values
    ], ignore_index=True)

    matplotlib.rc("font", family="Times New Roman", serif="cm10")
    matplotlib.rc("mathtext", fontset="cm")
    plt.rcParams["text.usetex"] = False

    # 颜色：灰 / 蓝 / 红（对应 no_aug / baseline / ours）
    color_palette = ["#888888", "#4C72B0", "#DD4444"]
    color_palette = color_palette[:len(args.method_dirs)]

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.lineplot(
        x         = "examples_per_class",
        y         = "value",
        hue       = "method",
        hue_order = args.method_dirs,
        data      = combined_dataframe,
        errorbar  = ("ci", 68),
        linewidth = 3,
        palette   = color_palette,
        markers   = True,
        markersize= 8,
        ax        = ax,
    )

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.xaxis.set_ticks_position("bottom")
    ax.yaxis.set_ticks_position("left")

    ax.set_xlabel("Examples Per Class",
                  fontsize=18, fontweight="bold", labelpad=10)
    ax.set_ylabel("Validation Accuracy",
                  fontsize=18, fontweight="bold", labelpad=10)
    ax.set_title(args.dataset_name,
                 fontsize=20, fontweight="bold", pad=12)

    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.yaxis.set_tick_params(labelsize=14)
    ax.xaxis.set_tick_params(labelsize=14)
    ax.set_xticks(sorted(combined_dataframe["examples_per_class"].unique()))

    ax.grid(color="grey", linestyle="dotted", linewidth=1.5, alpha=0.7)

    handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        args.method_names,
        loc          = "lower right",
        fontsize     = 13,
        frameon      = True,
        framealpha   = 0.9,
        edgecolor    = "#CCCCCC",
    )
    for lh in ax.get_legend().legend_handles:
        lh.set_linewidth(3.0)

    plt.tight_layout(pad=1.5)
    plt.savefig(f"{args.name}.pdf", dpi=300, bbox_inches="tight")
    plt.savefig(f"{args.name}.png", dpi=300, bbox_inches="tight")
    print(f"\nSaved: {args.name}.pdf / {args.name}.png")



    '''
    请注意，一定要多跑几个实验，这个图是对比图
    # Selector
    python train_classifier.py \
    --dataset pascal \
    --pascal-dir /home/610-sty/money/da-fusion-main/data/VOCdevkit/VOC2012 \
    --aug real-guidance \
    --strength 0.5 --guidance-scale 7.5 --mask 0 --inverted 0 \
    --examples-per-class 1 2 4 8 16 \
    --num-synthetic 0 \
    --synthetic-dir augmented_pascal_selector/ \
    --synthetic-probability 0.5 \
    --model-path /home/public/stable-diffusion-v1-5 \
    --num-trials 3 --num-epochs 50 \
    --logdir results/selector_full

    # Baseline
    python train_classifier.py \
    --dataset pascal \
    --pascal-dir /home/610-sty/money/da-fusion-main/data/VOCdevkit/VOC2012 \
    --aug real-guidance \
    --strength 0.5 --guidance-scale 7.5 --mask 0 --inverted 0 \
    --examples-per-class 1 2 4 8 16 \
    --num-synthetic 0 \
    --synthetic-dir augmented_pascal_baseline/ \
    --synthetic-probability 0.5 \
    --model-path /home/public/stable-diffusion-v1-5 \
    --num-trials 3 --num-epochs 50 \
    --logdir results/baseline_full

    # No-aug
    python train_classifier.py \
    --dataset pascal \
    --pascal-dir /home/610-sty/money/da-fusion-main/data/VOCdevkit/VOC2012 \
    --examples-per-class 1 2 4 8 16 \
    --num-synthetic 0 \
    --model-path /home/public/stable-diffusion-v1-5 \
    --num-trials 3 --num-epochs 50 \
    --logdir results/no_aug_full

    最后运行这个画图代码
    python visualize.py \
    --logdir pascal-baselines \
    --method-dirs no_aug baseline selector \
    --method-names "No Augmentation" "DA-Fusion (Baseline)" "Ours (Selector)" \
    --dataset-name "PASCAL VOC  (4-shot)" \
    --name results_pascal
    
    '''