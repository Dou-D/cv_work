"""Render the six experiment charts and the ten reviewed phone cases."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import METHODS
from dataset import OUTPUT, SCENES
from evaluation.batch_evaluate import case_figure
from evaluation.gamma_study import PAIR

DEST = OUTPUT / "figures"
LABELS = dict(original="原图", gamma="固定 Gamma", clahe="CLAHE", retinex="Retinex", adaptive_gamma="自适应 Gamma")
COLORS = dict(original="#64748b", gamma="#2274ad", clahe="#008474", retinex="#cb6325", adaptive_gamma="#8253aa")
SCENE_NAMES = ["室内", "室外", "逆光", "局部阴影", "夜间"]
# Normalized crop centers on the preprocessed RGB images.
CASES = {
    "indoor_010": (0.5, 0.64), "indoor_007": (0.54, 0.62),
    "outdoor_004": (0.64, 0.48), "outdoor_082": (0.49, 0.39),
    "backlight_001": (0.53, 0.54), "backlight_026": (0.53, 0.45),
    "shadow_010": (0.53, 0.69), "shadow_025": (0.52, 0.65),
    "night_004": (0.54, 0.57), "night_019": (0.48, 0.40),
}


def save(fig, name):
    fig.savefig(DEST / (name + ".png"), dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def bars(ax, frame, title, categories, methods=METHODS, fmt=None):
    positions = np.arange(len(frame))
    width = 0.78 / len(methods)
    for i, method in enumerate(methods):
        coords = positions + width * (i - (len(methods) - 1) / 2)
        rects = ax.bar(coords, frame[method], width * 0.93, color=COLORS[method], label=LABELS[method])
        if fmt:
            ax.bar_label(rects, fmt=fmt, fontsize=9, padding=2)
    ax.set_xticks(positions, categories)
    ax.set_title(title, loc="left", pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0")
    ax.margins(y=0.17)


def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(handles), loc="lower center", frameon=False)
    fig.subplots_adjust(bottom=0.21, wspace=0.25)


def charts(main):
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#cbd5e1", "axes.titlecolor": "#15354d", "axes.unicode_minus": False})
    public = pd.read_csv(OUTPUT / "summary_LOL.csv").pivot(index="metric", columns="method", values="mean")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, metric, title in zip(axes, ["psnr", "ssim", "niqe"], ["PSNR ↑  (dB)", "SSIM ↑", "NIQE ↓"]):
        bars(ax, public.loc[[metric]], title, ["LOL-v1  ·  15 对"], fmt="%.3f" if metric == "ssim" else "%.2f")
    legend(fig, axes[0])
    save(fig, "lol_scores")

    scores = pd.read_csv(OUTPUT / "summary_phone.csv").query("metric == 'niqe'")
    counts = scores.groupby("scene").n_common.first().loc[list(SCENES)]
    names = [f"{label} ({count})" for label, count in zip(SCENE_NAMES, counts)]
    means = scores.pivot(index="scene", columns="method", values="mean").loc[list(SCENES)]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    bars(ax, means, "手机测试集  ·  平均 NIQE ↓", names, fmt="%.2f")
    legend(fig, ax)
    save(fig, "phone_niqe")

    delta = scores.pivot(index="scene", columns="method", values="delta").loc[list(SCENES), list(METHODS[1:])]
    limit = abs(delta.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(8, 4))
    matrix = ax.imshow(delta, cmap="RdBu_r", aspect="auto", vmin=-limit, vmax=limit)
    ax.set_title("增强后 NIQE 减原图 NIQE  ·  负值表示改善", pad=15)
    ax.set_xticks(range(3), [LABELS[m] for m in METHODS[1:]])
    ax.set_yticks(range(len(names)), names)
    for (y, x), number in np.ndenumerate(delta.to_numpy()):
        ax.text(x, y, f"{number:+.3f}", color="white" if abs(number) > 0.55 * limit else "#143348",
                ha="center", va="center")
    fig.colorbar(matrix, ax=ax, label="ΔNIQE")
    save(fig, "phone_delta")

    phone = main[main.dataset == "phone"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, title in zip(axes, ["brightness", "contrast"], ["平均灰度", "灰度标准差的均值"]):
        table = phone.groupby(["scene", "method"])[metric].mean().unstack().loc[list(SCENES)]
        bars(ax, table, title, SCENE_NAMES)
    legend(fig, axes[0])
    save(fig, "phone_light")

    runtime = main.groupby(["dataset", "method"]).runtime_ms.mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars(ax, runtime.loc[["LOL", "phone"]], "平均增强耗时 (ms)  ·  不含解码、评价与写盘",
         ["LOL-v1", "手机"], METHODS[1:], "%.2f")
    legend(fig, ax)
    save(fig, "runtime")

    study = pd.read_csv(OUTPUT / "gamma_summary.csv").query("dataset == 'phone'")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, metric, title in zip(axes, ["niqe", "brightness", "highlight_fraction"],
                                 ["平均 NIQE ↓", "平均灰度", "高亮像素占比 (%)"]):
        table = study[study.metric == metric].pivot(index="scene", columns="method", values="mean")
        if metric == "highlight_fraction":
            table *= 100
        bars(ax, table.loc[list(SCENES)], title, SCENE_NAMES, PAIR)
    legend(fig, axes[0])
    save(fig, "gamma_comparison")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    primary = pd.read_csv(OUTPUT / "results.csv")
    charts(primary)
    adaptive = pd.read_csv(OUTPUT / "gamma_detail.csv").query("method == 'adaptive_gamma'")
    combined = pd.concat([primary, adaptive])
    for sid, center in CASES.items():
        group = combined[combined.sample_id == sid]
        if set(group.method) != {*METHODS, "adaptive_gamma"} or group.output_path.isna().any():
            raise ValueError(f"{sid} 缺少输出，请先完成两组实验")
        case_figure(group, DEST / f"phone_{sid}.png", center)


if __name__ == "__main__":
    main()
