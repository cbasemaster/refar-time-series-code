from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

COLORS = {
    "base": "#4C78A8",
    "raf": "#F58518",
    "refar": "#54A24B",
    "improve_base": "#72B7B2",
    "improve_raf": "#B279A2",
    "gate": "#E45756",
    "ret_err": "#9D755D",
}

VARIANTS = {
    "w_o_raf": "base",
    "raw_future_alpha_0_5": "raf",
    "validation_selected_key_candidate_scale": "refar",
}

LABELS = {"base": "w/o RAF", "raf": "+RAF", "refar": "+ReFAR"}


def read_rows(path: str) -> list[dict[str, str]]:
    with (ROOT / path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_dataset_variant(rows: list[dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    data: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        variant = VARIANTS.get(row["variant"])
        if variant:
            data.setdefault(row["dataset"], {})[variant] = row
    return data


def enrich_summary_from_results(summary_rows: list[dict[str, str]], result_path: str) -> None:
    result_rows = read_rows(result_path)
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in result_rows:
        variant = VARIANTS.get(row["variant"])
        if variant:
            groups.setdefault((row["dataset"], variant), []).append(row)
    for row in summary_rows:
        variant = VARIANTS.get(row["variant"])
        group = groups.get((row["dataset"], variant or ""))
        if not group:
            continue
        for target, source in (
            ("gap_mean", "topk_similarity_gap"),
            ("conc_mean", "similarity_concentration"),
            ("ret_err_mean", "retrieval_error_rate"),
            ("gate_mean", "gate_mean"),
        ):
            values = [float(item[source]) for item in group if item.get(source, "") != ""]
            if values and row.get(target, "") == "":
                row[target] = f"{sum(values) / len(values):.6f}"


def value(row: dict[str, str], key: str, default: float = 0.0) -> float:
    raw = row.get(key, "")
    return default if raw == "" else float(raw)


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", dpi=300, facecolor="white", transparent=False)
    png_path = OUT / f"{stem}.png"
    fig.savefig(png_path, bbox_inches="tight", dpi=300, facecolor="white", transparent=False)
    plt.close(fig)
    with Image.open(png_path) as image:
        image.convert("RGB").save(png_path)


def grouped_mse(ax: plt.Axes, data: dict[str, dict[str, dict[str, str]]], datasets: list[str]) -> None:
    x = np.arange(len(datasets))
    width = 0.24
    offsets = {"base": -width, "raf": 0.0, "refar": width}
    for key in ("base", "raf", "refar"):
        means = [value(data[d][key], "mse_mean") for d in datasets]
        stds = [value(data[d][key], "mse_std") for d in datasets]
        ax.bar(
            x + offsets[key],
            means,
            width,
            yerr=stds,
            capsize=2,
            label=LABELS[key],
            color=COLORS[key],
            edgecolor="black",
            linewidth=0.35,
        )
    ax.set_ylabel("MSE")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)


def top_legend(ax: plt.Axes, ncols: int, y: float = 1.01, fontsize: float = 6.2) -> None:
    ax.legend(
        ncols=ncols,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        fontsize=fontsize,
        borderaxespad=0.2,
        columnspacing=0.8,
        handlelength=1.4,
        handletextpad=0.45,
    )


def improvement(base: float, refar: float) -> float:
    return (base - refar) / base * 100.0


def annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.1f}%") -> None:
    y_min, y_max = ax.get_ylim()
    pad = (y_max - y_min) * 0.030
    for bar in bars:
        h = bar.get_height()
        y = h + pad if h >= 0 else h - pad
        va = "bottom" if h >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2, y, fmt.format(h), ha="center", va=va, fontsize=6.2, clip_on=False)


def main_compact_figures() -> None:
    rows = read_rows("outputs/refar_same_backbone_seq96_pred96_multiseed_summary.csv")
    full_rows = read_rows("outputs/refar_same_backbone_fullchannel_seq96_pred96_completed_summary.csv")
    enrich_summary_from_results(full_rows, "outputs/refar_same_backbone_fullchannel_seq96_pred96_completed_results.csv")
    rows.extend(full_rows)
    data = by_dataset_variant(rows)
    datasets = ["ETTh1", "Weather", "Electricity-full", "Traffic-full"]
    short = ["ETTh1", "Weather", "Elec-full", "Traffic-full"]

    fig, ax = plt.subplots(figsize=(3.55, 2.12), layout="constrained")
    grouped_mse(ax, data, datasets)
    ax.set_xticklabels(short)
    top_legend(ax, 3)
    save(fig, "refar_phase1_mse_comparison")

    base_imp = [improvement(value(data[d]["base"], "mse_mean"), value(data[d]["refar"], "mse_mean")) for d in datasets]
    raf_imp = [improvement(value(data[d]["raf"], "mse_mean"), value(data[d]["refar"], "mse_mean")) for d in datasets]
    x = np.arange(len(datasets))
    width = 0.36
    fig, ax = plt.subplots(figsize=(3.55, 2.18), layout="constrained")
    b1 = ax.bar(x - width / 2, base_imp, width, color=COLORS["improve_base"], edgecolor="black", linewidth=0.35, label="vs w/o RAF")
    b2 = ax.bar(x + width / 2, raf_imp, width, color=COLORS["improve_raf"], edgecolor="black", linewidth=0.35, label="vs +RAF")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_ylabel("MSE reduction (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylim(min(base_imp + raf_imp) - 4.0, max(base_imp + raf_imp) + 5.2)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(ax, 2)
    annotate_bars(ax, b1)
    annotate_bars(ax, b2)
    save(fig, "refar_relative_improvement")

    ret_err = [value(data[d]["refar"], "ret_err_mean") for d in datasets]
    gates = [value(data[d]["refar"], "gate_mean") for d in datasets]
    fig, ax = plt.subplots(figsize=(3.55, 2.18), layout="constrained")
    b1 = ax.bar(x - width / 2, ret_err, width, color=COLORS["ret_err"], edgecolor="black", linewidth=0.35, label="retrieval error")
    b2 = ax.bar(x + width / 2, gates, width, color=COLORS["gate"], edgecolor="black", linewidth=0.35, label="selected gate")
    ax.set_ylabel("Mean value")
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylim(0, max(ret_err + gates) + 0.16)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(ax, 2)
    annotate_bars(ax, b1, "{:.2f}")
    annotate_bars(ax, b2, "{:.2f}")
    save(fig, "refar_reliability_diagnostics")

    fig, axes = plt.subplots(1, 2, figsize=(3.55, 2.2), layout="constrained")
    axes[0].bar(short, gates, color=COLORS["gate"], edgecolor="black", linewidth=0.35)
    axes[0].set_title("Selected scale", fontsize=8)
    axes[0].set_ylim(0, 0.65)
    axes[0].grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    mse = [value(data[d]["refar"], "mse_mean") for d in datasets]
    axes[1].bar(short, mse, color=COLORS["refar"], edgecolor="black", linewidth=0.35)
    axes[1].set_title("ReFAR MSE", fontsize=8)
    axes[1].grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    for axis in axes:
        axis.tick_params(axis="x", labelrotation=25)
    save(fig, "refar_candidate_selection")


def ett_figure() -> None:
    rows = read_rows("outputs/refar_same_backbone_ett_family_seq96_pred96_summary.csv")
    data = by_dataset_variant(rows)
    datasets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55), layout="constrained")
    grouped_mse(axes[0], data, datasets)
    axes[0].set_title("ETT-family MSE", fontsize=8, pad=4)
    top_legend(axes[0], 3, y=1.03, fontsize=6.6)
    raf_imp = [improvement(value(data[d]["raf"], "mse_mean"), value(data[d]["refar"], "mse_mean")) for d in datasets]
    base_imp = [improvement(value(data[d]["base"], "mse_mean"), value(data[d]["refar"], "mse_mean")) for d in datasets]
    x = np.arange(len(datasets))
    width = 0.36
    b1 = axes[1].bar(x - width / 2, base_imp, width, color=COLORS["improve_base"], edgecolor="black", linewidth=0.35, label="vs w/o RAF")
    b2 = axes[1].bar(x + width / 2, raf_imp, width, color=COLORS["improve_raf"], edgecolor="black", linewidth=0.35, label="vs +RAF")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_title("ReFAR MSE reduction", fontsize=8, pad=4)
    axes[1].set_ylabel("Reduction (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets)
    axes[1].set_ylim(min(base_imp + raf_imp) - 3.0, max(base_imp + raf_imp) + 4.0)
    axes[1].grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(axes[1], 2, y=1.03, fontsize=6.6)
    annotate_bars(axes[1], b1)
    annotate_bars(axes[1], b2)
    save(fig, "refar_ett_family_extension")


def pems_figure() -> None:
    rows = read_rows("outputs/refar_same_backbone_pems_challenging_seq96_pred96_summary.csv")
    data = by_dataset_variant(rows)
    datasets = ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]
    short = ["PEMS03\n358 vars", "PEMS04\n307 vars", "PEMS07\n883 vars", "PEMS08\n170 vars"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    grouped_mse(axes[0], data, datasets)
    axes[0].set_xticklabels(short)
    axes[0].set_title("PEMS MSE", fontsize=8, pad=4)
    top_legend(axes[0], 3, y=1.03, fontsize=6.6)
    x = np.arange(len(datasets))
    width = 0.36
    base_imp = [improvement(value(data[d]["base"], "mse_mean"), value(data[d]["refar"], "mse_mean")) for d in datasets]
    raf_imp = [improvement(value(data[d]["raf"], "mse_mean"), value(data[d]["refar"], "mse_mean")) for d in datasets]
    b1 = axes[1].bar(x - width / 2, base_imp, width, color=COLORS["improve_base"], edgecolor="black", linewidth=0.35, label="vs w/o RAF")
    b2 = axes[1].bar(x + width / 2, raf_imp, width, color=COLORS["improve_raf"], edgecolor="black", linewidth=0.35, label="vs +RAF")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_title("ReFAR MSE reduction", fontsize=8, pad=4)
    axes[1].set_ylabel("Reduction (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short)
    axes[1].set_ylim(0, max(base_imp + raf_imp) + 4.0)
    axes[1].grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(axes[1], 2, y=1.03, fontsize=6.6)
    annotate_bars(axes[1], b1)
    annotate_bars(axes[1], b2)
    save(fig, "refar_pems_challenging_extension")


def fullchannel_figure() -> None:
    rows = read_rows("outputs/refar_same_backbone_fullchannel_seq96_pred96_completed_summary.csv")
    data = by_dataset_variant(rows)
    datasets = ["Electricity-full", "Traffic-full"]
    short = ["Electricity\n321 vars", "Traffic\n862 vars"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained")
    grouped_mse(axes[0], data, datasets)
    axes[0].set_xticklabels(short)
    axes[0].set_title("Full-channel MSE", fontsize=8, pad=4)
    top_legend(axes[0], 3, y=1.03, fontsize=6.6)
    x = np.arange(len(datasets))
    width = 0.36
    base_imp = [improvement(value(data[d]["base"], "mse_mean"), value(data[d]["refar"], "mse_mean")) for d in datasets]
    raf_imp = [improvement(value(data[d]["raf"], "mse_mean"), value(data[d]["refar"], "mse_mean")) for d in datasets]
    b1 = axes[1].bar(x - width / 2, base_imp, width, color=COLORS["improve_base"], edgecolor="black", linewidth=0.35, label="vs w/o RAF")
    b2 = axes[1].bar(x + width / 2, raf_imp, width, color=COLORS["improve_raf"], edgecolor="black", linewidth=0.35, label="vs +RAF")
    axes[1].set_title("ReFAR MSE reduction", fontsize=8, pad=4)
    axes[1].set_ylabel("Reduction (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short)
    axes[1].set_ylim(0, max(base_imp + raf_imp) + 3.5)
    axes[1].grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(axes[1], 2, y=1.03, fontsize=6.6)
    annotate_bars(axes[1], b1)
    annotate_bars(axes[1], b2)
    save(fig, "refar_fullchannel_scalability")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.titlesize": 8,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    main_compact_figures()
    ett_figure()
    pems_figure()
    fullchannel_figure()


if __name__ == "__main__":
    main()
