from __future__ import annotations

import csv
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "figures"

VARIANT_MAP = {
    "w_o_raf": "base",
    "raw_future_alpha_0_5": "raf",
    "validation_selected_key_candidate_scale": "refar",
}

VARIANT_LABEL = {
    "base": "w/o RAF",
    "raf": "+RAF",
    "refar": "+ReFAR",
}

DATASET_ORDER = [
    "ETTh1",
    "Weather",
    "Electricity-full",
    "Traffic-full",
    "PEMS03",
    "PEMS04",
    "PEMS07",
    "PEMS08",
]

ETT_ORDER = ["ETTh2", "ETTm1", "ETTm2"]
PEMS_ORDER = ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]
HEADLINE_ORDER = ["ETTh1", "Weather", "Electricity-full", "Traffic-full"]

KEY_DISPLAY = {
    "pdm_raw_hybrid": "PDM-hybrid",
    "raw": "raw",
}

COLORS = {
    "base": "#4C78A8",
    "raf": "#F58518",
    "refar": "#54A24B",
    "vs_base": "#72B7B2",
    "vs_raf": "#B279A2",
    "diag": "#E45756",
    "diag2": "#9D755D",
    "ablation": "#59A14F",
}


def result_files() -> list[Path]:
    traffic_e200 = OUT / "refar_converged_trafficfull_seq96_pred96_results_e200.csv"
    traffic_e100 = OUT / "refar_converged_trafficfull_seq96_pred96_results.csv"
    traffic = traffic_e200 if traffic_e200.exists() else traffic_e100
    return [
        OUT / "refar_converged_headline_core_seq96_pred96_results.csv",
        OUT / "refar_converged_ett_family_seq96_pred96_results.csv",
        OUT / "refar_converged_pems_core_seq96_pred96_results.csv",
        OUT / "refar_converged_pems07_seq96_pred96_results.csv",
        traffic,
    ]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def fstd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def optional_mean(rows: list[dict[str, str]], key: str) -> str:
    vals = [float(r[key]) for r in rows if r.get(key, "") not in ("", None)]
    return "" if not vals else f"{fmean(vals):.6f}"


def parse_note(notes: str, key: str) -> str:
    match = re.search(rf"(?:^|; )({re.escape(key)})=([^;]+)", notes)
    return match.group(2) if match else ""


def parse_int_note(notes: str, key: str) -> str:
    raw = parse_note(notes, key)
    return raw if raw.isdigit() else ""


def parse_float_note(notes: str, key: str) -> str:
    raw = parse_note(notes, key)
    if not raw:
        return ""
    try:
        return f"{float(raw):.6f}"
    except ValueError:
        return ""


def canonical_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for path in result_files():
        for row in read_csv(path):
            variant = VARIANT_MAP.get(row.get("variant", ""))
            if not variant:
                continue
            key = (row["dataset"], row["seed"], variant)
            if key in seen:
                continue
            seen.add(key)
            item = dict(row)
            item["variant_key"] = variant
            item["source_file"] = path.name
            rows.append(item)
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["variant_key"])].append(row)

    summary: list[dict[str, str]] = []
    for dataset in sorted({r["dataset"] for r in rows}, key=dataset_sort_key):
        for variant in ("base", "raf", "refar"):
            group = groups.get((dataset, variant), [])
            if not group:
                continue
            mses = [float(r["mse"]) for r in group]
            maes = [float(r["mae"]) for r in group]
            notes = " | ".join(r.get("notes", "") for r in group)
            summary.append(
                {
                    "dataset": dataset,
                    "variables": group[0].get("variables", ""),
                    "variant": variant,
                    "variant_label": VARIANT_LABEL[variant],
                    "n": str(len(group)),
                    "mse_mean": f"{fmean(mses):.6f}",
                    "mse_std": f"{fstd(mses):.6f}",
                    "mae_mean": f"{fmean(maes):.6f}",
                    "mae_std": f"{fstd(maes):.6f}",
                    "kb_coverage_mean": optional_mean(group, "kb_coverage"),
                    "gap_mean": optional_mean(group, "topk_similarity_gap"),
                    "concentration_mean": optional_mean(group, "similarity_concentration"),
                    "ret_err_mean": optional_mean(group, "retrieval_error_rate"),
                    "gate_mean": optional_mean(group, "gate_mean"),
                    "train_time_sec_mean": optional_mean(group, "train_time_sec"),
                    "inference_time_ms_mean": optional_mean(group, "inference_time_ms"),
                    "gpu_memory_mb_mean": optional_mean(group, "gpu_memory_mb"),
                    "key_mode": most_common(parse_note(r.get("notes", ""), "key") for r in group),
                    "candidate": most_common(parse_note(r.get("notes", ""), "candidate") for r in group),
                    "scale_mean": mean_note(group, "scale"),
                    "stopped_epoch_mean": mean_note(group, "stopped_epoch"),
                    "best_epoch_mean": mean_note(group, "best_epoch"),
                    "best_val_mse_mean": mean_note(group, "best_val_mse"),
                    "early_stopped_all": str(all("early_stopped=True" in r.get("notes", "") for r in group if variant == "base"))
                    if variant == "base"
                    else "",
                    "notes": notes,
                }
            )
    return summary


def mean_note(rows: list[dict[str, str]], key: str) -> str:
    vals: list[float] = []
    for row in rows:
        raw = parse_note(row.get("notes", ""), key)
        if raw:
            try:
                vals.append(float(raw))
            except ValueError:
                pass
    return "" if not vals else f"{fmean(vals):.6f}"


def most_common(values) -> str:
    vals = [v for v in values if v]
    if not vals:
        return ""
    return Counter(vals).most_common(1)[0][0]


def dataset_sort_key(dataset: str) -> tuple[int, str]:
    order = DATASET_ORDER + ETT_ORDER
    return (order.index(dataset) if dataset in order else 999, dataset)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def wide(summary: list[dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    data: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in summary:
        data[row["dataset"]][row["variant"]] = row
    return data


def pct(base: str, refar: str) -> float:
    b = float(base)
    r = float(refar)
    return (b - r) / b * 100.0


def metric_cell(mean: str, std: str, rank: int) -> str:
    value = f"{float(mean):.4f}"
    spread = f"{float(std):.4f}"
    if rank == 0:
        return rf"\best{{{value}}}{{\pm}}{spread}"
    if rank == 1:
        return rf"\second{{{value}}}{{\pm}}{spread}"
    return rf"{value}{{\pm}}{spread}"


def joined_metric_cell(row: dict[str, str], mse_rank: int, mae_rank: int) -> str:
    mse = metric_cell(row["mse_mean"], row["mse_std"], mse_rank)
    mae = metric_cell(row["mae_mean"], row["mae_std"], mae_rank)
    return rf"${mse}$ / ${mae}$"


def ranks_for_dataset(data: dict[str, dict[str, str]], metric: str) -> dict[str, int]:
    ordered = sorted(data, key=lambda v: float(data[v][f"{metric}_mean"]))
    return {variant: rank for rank, variant in enumerate(ordered)}


def main_table_rows(summary: list[dict[str, str]], datasets: list[str]) -> list[str]:
    data = wide(summary)
    lines = []
    for dataset in datasets:
        variants = data[dataset]
        mse_ranks = ranks_for_dataset(variants, "mse")
        mae_ranks = ranks_for_dataset(variants, "mae")
        base = variants["base"]
        raf = variants["raf"]
        refar = variants["refar"]
        base_cell = joined_metric_cell(base, mse_ranks["base"], mae_ranks["base"])
        raf_cell = joined_metric_cell(raf, mse_ranks["raf"], mae_ranks["raf"])
        refar_cell = joined_metric_cell(refar, mse_ranks["refar"], mae_ranks["refar"])
        vs_base = f"{pct(base['mse_mean'], refar['mse_mean']):+.2f}\\% / {pct(base['mae_mean'], refar['mae_mean']):+.2f}\\%"
        vs_raf = f"{pct(raf['mse_mean'], refar['mse_mean']):+.2f}\\% / {pct(raf['mae_mean'], refar['mae_mean']):+.2f}\\%"
        lines.append(
            f"{dataset} & {base['variables']} & {base_cell} & {raf_cell} & {refar_cell} & {vs_base} & {vs_raf} \\\\"
        )
    return lines


def selector_rows(summary: list[dict[str, str]], datasets: list[str]) -> list[str]:
    data = wide(summary)
    lines = []
    for dataset in datasets:
        base = data[dataset]["base"]
        raf = data[dataset]["raf"]
        refar = data[dataset]["refar"]
        raw_key = refar.get("key_mode", "") or "--"
        key = KEY_DISPLAY.get(raw_key, raw_key)
        candidate = refar.get("candidate", "") or "--"
        scale = float(refar.get("scale_mean", "nan"))
        vs_base = f"{pct(base['mse_mean'], refar['mse_mean']):+.2f}\\% / {pct(base['mae_mean'], refar['mae_mean']):+.2f}\\%"
        vs_raf = f"{pct(raf['mse_mean'], refar['mse_mean']):+.2f}\\% / {pct(raf['mae_mean'], refar['mae_mean']):+.2f}\\%"
        lines.append(f"{dataset} & {key} & {candidate} & ${scale:.2f}$ & {vs_base} & {vs_raf} \\\\")
    return lines


def diagnostics_rows(summary: list[dict[str, str]], datasets: list[str]) -> list[str]:
    data = wide(summary)
    lines = []
    for dataset in datasets:
        row = data[dataset]["refar"]
        lines.append(
            f"{dataset} & {float(row['gap_mean']):.4f} & {float(row['concentration_mean']):.4f} & "
            f"{float(row['ret_err_mean']):.4f} & {float(row['gate_mean']):.4f} \\\\"
        )
    return lines


def ablation_rows() -> list[str]:
    rows = read_csv(OUT / "refar_converged_pems08_component_ablation_summary.csv")
    label = {
        "backbone_no_retrieval": ("Backbone w/o retrieval", "no retrieval memory", "no-retrieval reference"),
        "w_o_dimension_aware_retrieval": ("w/o dimension-aware retrieval", "raw sequence embeddings", "descriptor choice matters"),
        "w_o_reliability_gate": ("w/o reliability gate", r"gate forced to $1.00$", "unconditional retrieval is weaker"),
        "w_o_multiscale_retrieval_memory": ("w/o multiscale retrieval memory", "single descriptor scale", "close but less accurate"),
        "w_o_reliability_aware_fusion": ("w/o reliability-aware fusion", "ungated output-concat proxy", "unstable non-gated fusion"),
        "fixed_k_retrieval": (r"ReFAR fixed-$k$", r"multiscale memory, $k=5$", "headline setting"),
        "adaptive_k_retrieval": (r"ReFAR adaptive-$k$", r"multiscale memory, adaptive $k \leq 8$", "adaptive retrieval variant"),
    }
    by_variant = {r["variant"]: r for r in rows}
    mse_order = sorted(by_variant, key=lambda v: float(by_variant[v]["mse_mean"]))
    mae_order = sorted(by_variant, key=lambda v: float(by_variant[v]["mae_mean"]))
    mse_rank = {v: i for i, v in enumerate(mse_order)}
    mae_rank = {v: i for i, v in enumerate(mae_order)}
    lines = []
    for variant, (name, changed, interp) in label.items():
        row = by_variant[variant]
        mse = metric_cell(row["mse_mean"], row["mse_std"], mse_rank[variant])
        mae = metric_cell(row["mae_mean"], row["mae_std"], mae_rank[variant])
        gate = "--" if not row.get("gate_mean") else f"{float(row['gate_mean']):.2f}"
        lines.append(f"{name} & {changed} & ${mse}$ & ${mae}$ & {gate} & {interp} \\\\")
    return lines


def paired_stability_rows(rows: list[dict[str, str]], datasets: list[str]) -> list[str]:
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        grouped[(row["dataset"], row["seed"])][row["variant_key"]] = row

    lines: list[str] = []
    for dataset in datasets:
        complete = [variants for (d, _), variants in grouped.items() if d == dataset and {"base", "raf", "refar"} <= set(variants)]
        better_raf = 0
        nonworse_raf = 0
        better_base = 0
        delta_raf: list[float] = []
        delta_base: list[float] = []
        infer = {"base": [], "raf": [], "refar": []}
        memory: list[float] = []
        for variants in complete:
            base = variants["base"]
            raf = variants["raf"]
            refar = variants["refar"]
            raf_mse = float(raf["mse"])
            base_mse = float(base["mse"])
            refar_mse = float(refar["mse"])
            better_raf += int(refar_mse < raf_mse)
            nonworse_raf += int(refar_mse <= raf_mse)
            better_base += int(refar_mse < base_mse)
            delta_raf.append(raf_mse - refar_mse)
            delta_base.append(base_mse - refar_mse)
            for variant in ("base", "raf", "refar"):
                if variants[variant].get("inference_time_ms"):
                    infer[variant].append(float(variants[variant]["inference_time_ms"]))
                if variants[variant].get("gpu_memory_mb"):
                    memory.append(float(variants[variant]["gpu_memory_mb"]))
        n = len(complete)
        infer_cell = " / ".join(f"{fmean(infer[v]):.3f}" for v in ("base", "raf", "refar"))
        mem_cell = f"{max(memory):.1f} MB" if memory else "--"
        lines.append(
            f"{dataset} & {better_raf}/{n} / {nonworse_raf}/{n} & "
            f"${fmean(delta_raf):.4f}{{\\pm}}{fstd(delta_raf):.4f}$ & "
            f"{better_base}/{n} & ${fmean(delta_base):.4f}{{\\pm}}{fstd(delta_base):.4f}$ & "
            f"{infer_cell} & {mem_cell} \\\\"
        )
    return lines


def markdown_summary(summary: list[dict[str, str]]) -> str:
    data = wide(summary)
    lines = [
        "# ReFAR Converged Same-Backbone Summary",
        "",
        "Protocol: GPU, L=96, H=96, seeds 2021-2023, max_epochs up to 200 when needed, early-stopping patience 10.",
        "",
        "| Dataset | Vars | w/o RAF MSE/MAE | +RAF MSE/MAE | +ReFAR MSE/MAE | ReFAR vs w/o RAF | ReFAR vs +RAF |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASET_ORDER + ETT_ORDER:
        if dataset not in data:
            continue
        base = data[dataset]["base"]
        raf = data[dataset]["raf"]
        refar = data[dataset]["refar"]
        lines.append(
            f"| {dataset} | {base['variables']} | "
            f"{float(base['mse_mean']):.6f}/{float(base['mae_mean']):.6f} | "
            f"{float(raf['mse_mean']):.6f}/{float(raf['mae_mean']):.6f} | "
            f"{float(refar['mse_mean']):.6f}/{float(refar['mae_mean']):.6f} | "
            f"{pct(base['mse_mean'], refar['mse_mean']):+.2f}%/{pct(base['mae_mean'], refar['mae_mean']):+.2f}% | "
            f"{pct(raf['mse_mean'], refar['mse_mean']):+.2f}%/{pct(raf['mae_mean'], refar['mae_mean']):+.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Generated LaTeX Rows",
            "",
            "### Main Comparison",
            "```tex",
            *main_table_rows(summary, DATASET_ORDER),
            "```",
            "",
            "### ETT Family Extension",
            "```tex",
            *main_table_rows(summary, ETT_ORDER),
            "```",
            "",
            "### Selector Summary",
            "```tex",
            *selector_rows(summary, HEADLINE_ORDER),
            "```",
            "",
            "### Retrieval Diagnostics",
            "```tex",
            *diagnostics_rows(summary, HEADLINE_ORDER),
            "```",
            "",
            "### PEMS08 Ablation",
            "```tex",
            *ablation_rows(),
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def convergence_audit(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    audit = []
    for row in rows:
        if row["variant_key"] != "base":
            continue
        notes = row.get("notes", "")
        audit.append(
            {
                "dataset": row["dataset"],
                "seed": row["seed"],
                "source_file": row["source_file"],
                "max_epochs": parse_int_note(notes, "max_epochs"),
                "stopped_epoch": parse_int_note(notes, "stopped_epoch"),
                "best_epoch": parse_int_note(notes, "best_epoch"),
                "best_val_mse": parse_float_note(notes, "best_val_mse"),
                "early_stopped": "True" if "early_stopped=True" in notes else "False",
            }
        )
    return sorted(audit, key=lambda r: dataset_sort_key(r["dataset"]) + (r["seed"],))


def get_value(data: dict[str, dict[str, dict[str, str]]], dataset: str, variant: str, key: str) -> float:
    return float(data[dataset][variant][key])


def grouped_mse(ax: plt.Axes, data: dict[str, dict[str, dict[str, str]]], datasets: list[str], labels: list[str]) -> None:
    x = np.arange(len(datasets))
    width = 0.24
    offsets = {"base": -width, "raf": 0.0, "refar": width}
    for variant in ("base", "raf", "refar"):
        means = [get_value(data, d, variant, "mse_mean") for d in datasets]
        stds = [get_value(data, d, variant, "mse_std") for d in datasets]
        ax.bar(
            x + offsets[variant],
            means,
            width,
            yerr=stds,
            capsize=2,
            color=COLORS[variant],
            edgecolor="black",
            linewidth=0.35,
            label=VARIANT_LABEL[variant],
        )
    ax.set_ylabel("MSE")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)


def annotate(ax: plt.Axes, bars, fmt: str = "{:+.1f}%") -> None:
    ymin, ymax = ax.get_ylim()
    pad = (ymax - ymin) * 0.025
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + pad if h >= 0 else h - pad,
            fmt.format(h),
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=6.0,
            clip_on=False,
        )


def top_legend(ax: plt.Axes, ncols: int = 3) -> None:
    ax.legend(
        ncols=ncols,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        fontsize=6.4,
        borderaxespad=0.1,
        columnspacing=0.75,
        handlelength=1.2,
        handletextpad=0.35,
    )


def save(fig: plt.Figure, stem: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", dpi=300, facecolor="white")
    fig.savefig(FIG / f"{stem}.png", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)


def plot_improvement(stem: str, title: str, data: dict[str, dict[str, dict[str, str]]], datasets: list[str], labels: list[str]) -> None:
    x = np.arange(len(datasets))
    width = 0.36
    vs_base = [pct(data[d]["base"]["mse_mean"], data[d]["refar"]["mse_mean"]) for d in datasets]
    vs_raf = [pct(data[d]["raf"]["mse_mean"], data[d]["refar"]["mse_mean"]) for d in datasets]
    fig, ax = plt.subplots(figsize=(max(3.55, 0.82 * len(datasets)), 2.35), layout="constrained")
    b1 = ax.bar(x - width / 2, vs_base, width, color=COLORS["vs_base"], edgecolor="black", linewidth=0.35, label="vs w/o RAF")
    b2 = ax.bar(x + width / 2, vs_raf, width, color=COLORS["vs_raf"], edgecolor="black", linewidth=0.35, label="vs +RAF")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_ylabel("MSE reduction (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ymin = min(vs_base + vs_raf)
    ymax = max(vs_base + vs_raf)
    ax.set_ylim(ymin - 3.0, ymax + 4.0)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(ax, 2)
    annotate(ax, b1)
    annotate(ax, b2)
    save(fig, stem)


def make_figures(summary: list[dict[str, str]]) -> None:
    data = wide(summary)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 8,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, ax = plt.subplots(figsize=(3.55, 2.35), layout="constrained")
    grouped_mse(ax, data, HEADLINE_ORDER, ["ETTh1", "Weather", "Elec.\nfull", "Traffic\nfull"])
    top_legend(ax, 3)
    save(fig, "refar_phase1_mse_comparison")
    plot_improvement("refar_relative_improvement", "Headline ReFAR MSE reduction", data, HEADLINE_ORDER, ["ETTh1", "Weather", "Elec.\nfull", "Traffic\nfull"])

    fig, ax = plt.subplots(figsize=(3.55, 2.35), layout="constrained")
    x = np.arange(len(HEADLINE_ORDER))
    width = 0.36
    ret_err = [get_value(data, d, "refar", "ret_err_mean") for d in HEADLINE_ORDER]
    gate = [get_value(data, d, "refar", "gate_mean") for d in HEADLINE_ORDER]
    ax.bar(x - width / 2, ret_err, width, color=COLORS["diag2"], edgecolor="black", linewidth=0.35, label="retrieval error")
    ax.bar(x + width / 2, gate, width, color=COLORS["diag"], edgecolor="black", linewidth=0.35, label="selected gate")
    ax.set_ylabel("Mean value")
    ax.set_xticks(x)
    ax.set_xticklabels(["ETTh1", "Weather", "Elec.\nfull", "Traffic\nfull"])
    ax.set_ylim(0, max(ret_err + gate) + 0.16)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(ax, 2)
    save(fig, "refar_reliability_diagnostics")

    ett_datasets = ["ETTh1"] + ETT_ORDER
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55), layout="constrained")
    grouped_mse(axes[0], data, ett_datasets, ett_datasets)
    top_legend(axes[0], 3)
    x = np.arange(len(ett_datasets))
    vs_base = [pct(data[d]["base"]["mse_mean"], data[d]["refar"]["mse_mean"]) for d in ett_datasets]
    vs_raf = [pct(data[d]["raf"]["mse_mean"], data[d]["refar"]["mse_mean"]) for d in ett_datasets]
    width = 0.36
    b1 = axes[1].bar(x - width / 2, vs_base, width, color=COLORS["vs_base"], edgecolor="black", linewidth=0.35, label="vs w/o RAF")
    b2 = axes[1].bar(x + width / 2, vs_raf, width, color=COLORS["vs_raf"], edgecolor="black", linewidth=0.35, label="vs +RAF")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_ylabel("Reduction (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ett_datasets)
    axes[1].set_ylim(min(vs_base + vs_raf) - 3.0, max(vs_base + vs_raf) + 4.0)
    axes[1].grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(axes[1], 2)
    annotate(axes[1], b1)
    annotate(axes[1], b2)
    save(fig, "refar_ett_family_extension")

    pems_labels = ["PEMS03\n358 vars", "PEMS04\n307 vars", "PEMS07\n883 vars", "PEMS08\n170 vars"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    grouped_mse(axes[0], data, PEMS_ORDER, pems_labels)
    top_legend(axes[0], 3)
    x = np.arange(len(PEMS_ORDER))
    vs_base = [pct(data[d]["base"]["mse_mean"], data[d]["refar"]["mse_mean"]) for d in PEMS_ORDER]
    vs_raf = [pct(data[d]["raf"]["mse_mean"], data[d]["refar"]["mse_mean"]) for d in PEMS_ORDER]
    b1 = axes[1].bar(x - width / 2, vs_base, width, color=COLORS["vs_base"], edgecolor="black", linewidth=0.35, label="vs w/o RAF")
    b2 = axes[1].bar(x + width / 2, vs_raf, width, color=COLORS["vs_raf"], edgecolor="black", linewidth=0.35, label="vs +RAF")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_ylabel("Reduction (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pems_labels)
    axes[1].set_ylim(min(0, min(vs_base + vs_raf)) - 1.0, max(vs_base + vs_raf) + 4.0)
    axes[1].grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(axes[1], 2)
    annotate(axes[1], b1)
    annotate(axes[1], b2)
    save(fig, "refar_pems_challenging_extension")

    full_datasets = ["Electricity-full", "Traffic-full"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained")
    grouped_mse(axes[0], data, full_datasets, ["Electricity\n321 vars", "Traffic\n862 vars"])
    top_legend(axes[0], 3)
    x = np.arange(len(full_datasets))
    vs_base = [pct(data[d]["base"]["mse_mean"], data[d]["refar"]["mse_mean"]) for d in full_datasets]
    vs_raf = [pct(data[d]["raf"]["mse_mean"], data[d]["refar"]["mse_mean"]) for d in full_datasets]
    b1 = axes[1].bar(x - width / 2, vs_base, width, color=COLORS["vs_base"], edgecolor="black", linewidth=0.35, label="vs w/o RAF")
    b2 = axes[1].bar(x + width / 2, vs_raf, width, color=COLORS["vs_raf"], edgecolor="black", linewidth=0.35, label="vs +RAF")
    axes[1].set_ylabel("Reduction (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Electricity\n321 vars", "Traffic\n862 vars"])
    axes[1].set_ylim(0, max(vs_base + vs_raf) + 3.5)
    axes[1].grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    top_legend(axes[1], 2)
    annotate(axes[1], b1)
    annotate(axes[1], b2)
    save(fig, "refar_fullchannel_scalability")

    fig, ax = plt.subplots(figsize=(7.1, 2.85), layout="constrained")
    labels = ["ETTh1", "Weather", "Elec.\nfull", "Traffic\nfull", "PEMS03", "PEMS04", "PEMS07", "PEMS08"]
    grouped_mse(ax, data, DATASET_ORDER, labels)
    top_legend(ax, 3)
    save(fig, "refar_converged_all_dataset_mse")

    ab_rows = read_csv(OUT / "refar_converged_pems08_component_ablation_summary.csv")
    ab_order = [
        "backbone_no_retrieval",
        "w_o_dimension_aware_retrieval",
        "w_o_reliability_gate",
        "w_o_multiscale_retrieval_memory",
        "w_o_reliability_aware_fusion",
        "fixed_k_retrieval",
        "adaptive_k_retrieval",
    ]
    ab_labels = ["Backbone", "No dim.\naware", "No gate", "Single\nscale", "Ungated\nfusion", "Fixed k", "Adaptive k"]
    by_variant = {r["variant"]: r for r in ab_rows}
    x = np.arange(len(ab_order))
    fig, ax = plt.subplots(figsize=(7.1, 2.6), layout="constrained")
    vals = [float(by_variant[v]["mse_mean"]) for v in ab_order]
    stds = [float(by_variant[v]["mse_std"]) for v in ab_order]
    bars = ax.bar(x, vals, yerr=stds, capsize=2, color=COLORS["ablation"], edgecolor="black", linewidth=0.35)
    ax.set_ylabel("MSE")
    ax.set_xticks(x)
    ax.set_xticklabels(ab_labels)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.015, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=6.0)
    save(fig, "refar_pems08_component_ablation")


def write_latex_tables(summary: list[dict[str, str]], rows: list[dict[str, str]]) -> None:
    content = [
        "% Auto-generated by scripts/regenerate_refar_converged_outputs.py",
        "% Paste these rows into paper_refar_ieee_transactions.tex after regenerating converged outputs.",
        "",
        "% Main comparison rows",
        *main_table_rows(summary, DATASET_ORDER),
        "",
        "% ETT-family extension rows",
        *main_table_rows(summary, ETT_ORDER),
        "",
        "% Headline selector rows",
        *selector_rows(summary, HEADLINE_ORDER),
        "",
        "% Retrieval diagnostics rows",
        *diagnostics_rows(summary, HEADLINE_ORDER),
        "",
        "% Paired stability and efficiency rows",
        *paired_stability_rows(rows, HEADLINE_ORDER),
        "",
        "% PEMS08 ablation rows",
        *ablation_rows(),
    ]
    (OUT / "refar_converged_latex_rows.tex").write_text("\n".join(content) + "\n", encoding="utf-8")


def main() -> None:
    rows = canonical_rows()
    summary = summarize(rows)
    write_csv(OUT / "refar_converged_same_backbone_summary.csv", summary)
    write_csv(OUT / "refar_converged_convergence_audit.csv", convergence_audit(rows))
    (OUT / "refar_converged_same_backbone_summary.md").write_text(markdown_summary(summary), encoding="utf-8")
    write_latex_tables(summary, rows)
    make_figures(summary)
    print(f"wrote {OUT / 'refar_converged_same_backbone_summary.csv'}")
    print(f"wrote {OUT / 'refar_converged_convergence_audit.csv'}")
    print(f"wrote {OUT / 'refar_converged_latex_rows.tex'}")


if __name__ == "__main__":
    main()
