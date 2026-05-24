from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "darmixer_experiment"))

from run_darmixer_experiment import (  # noqa: E402
    CSV_FIELDS,
    RetrievalMemory,
    append_results,
    choose_device,
    format_csv_value,
    prepare_data,
    resolve_memory_dtype,
    set_seed,
)
from run_refar_same_backbone_experiment import (  # noqa: E402
    calibrate_selector,
    evaluate_base,
    evaluate_mixed,
    make_cfg,
    row,
    train_backbone,
)


RESULTS_CSV = ROOT / "outputs" / "refar_pems08_table3_ablation_results.csv"
SUMMARY_CSV = ROOT / "outputs" / "refar_pems08_table3_ablation_summary.csv"
SEEDS = (2021, 2022, 2023)


def select_on_validation(backbone, val_loader, device, memory, candidates, scales):
    best = ("", 0.0, math.inf)
    for candidate in candidates:
        for scale in scales:
            metrics = evaluate_mixed(backbone, val_loader, device, memory, candidate, scale)
            if metrics["mse"] < best[2]:
                best = (candidate, scale, metrics["mse"])
    return best


def build_memory(cfg, train_x, train_y, device, key_mode, memory_dtype):
    return RetrievalMemory.build(
        windows_x=train_x,
        windows_y=train_y,
        device=device,
        top_k=cfg.retrieval_top_k,
        temperature=cfg.retrieval_temperature,
        coverage_threshold=cfg.coverage_threshold,
        memory_max=cfg.memory_max,
        key_mode=key_mode,
        value_mode="dual_future_delta",
        storage_dtype=memory_dtype,
    )


def run_seed(seed: int):
    output_csv = RESULTS_CSV
    cfg = make_cfg(
        "PEMS08",
        "data/PEMS/PEMS08.npz",
        170,
        output_csv,
        seed=seed,
        memory_max=4096,
        retrieval_memory_dtype="float32",
    )
    print(f"\n=== PEMS08 Table III ablation seed={seed} ===")
    set_seed(seed)
    device = choose_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_ds, val_ds, test_ds, train_x, train_y = prepare_data(cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    backbone, train_time_sec, _training_info = train_backbone(cfg, device, train_loader, val_loader)
    base_metrics = evaluate_base(backbone, test_loader, device)
    memory_dtype = resolve_memory_dtype(cfg.retrieval_memory_dtype, device)
    raw_memory = build_memory(cfg, train_x, train_y, device, "raw", memory_dtype)
    hybrid_memory = build_memory(cfg, train_x, train_y, device, "pdm_raw_hybrid", memory_dtype)
    scales = [round(i / 20.0, 2) for i in range(0, 21)]

    raf_metrics = evaluate_mixed(backbone, test_loader, device, raw_memory, "future", 0.50)

    raw_candidate, raw_scale, raw_val = select_on_validation(
        backbone,
        val_loader,
        device,
        raw_memory,
        ("future", "residual_delta", "average"),
        scales,
    )
    raw_selected_metrics = evaluate_mixed(
        backbone,
        test_loader,
        device,
        raw_memory,
        raw_candidate,
        raw_scale,
    )

    residual_metrics = evaluate_mixed(
        backbone,
        test_loader,
        device,
        hybrid_memory,
        "residual_delta",
        0.50,
    )
    average_metrics = evaluate_mixed(
        backbone,
        test_loader,
        device,
        hybrid_memory,
        "average",
        0.50,
    )

    key_mode, candidate, scale, val_mse = calibrate_selector(
        backbone,
        val_loader,
        device,
        {"raw": raw_memory, "pdm_raw_hybrid": hybrid_memory},
    )
    full_memory = raw_memory if key_mode == "raw" else hybrid_memory
    full_metrics = evaluate_mixed(backbone, test_loader, device, full_memory, candidate, scale)

    gpu_memory_mb = 0.0
    if device.type == "cuda":
        gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)

    rows = [
        row(
            cfg,
            "SameBackbone",
            "w_o_raf",
            base_metrics,
            train_time_sec,
            gpu_memory_mb,
            "device=cuda; table3_pems08_ablation; no retrieval",
        ),
        row(
            cfg,
            "SameBackbone+RAF",
            "raw_future_alpha_0_5",
            raf_metrics,
            train_time_sec,
            gpu_memory_mb,
            "device=cuda; table3_pems08_ablation; key=raw; candidate=future; scale=0.50",
        ),
        row(
            cfg,
            "ReFAR ablation",
            "w_o_dimension_aware_key",
            raw_selected_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                "device=cuda; table3_pems08_ablation; key=raw; "
                f"candidate={raw_candidate}; scale={raw_scale:.2f}; val_mse={raw_val:.6f}"
            ),
        ),
        row(
            cfg,
            "ReFAR ablation",
            "residual_delta_candidate_alpha_0_5",
            residual_metrics,
            train_time_sec,
            gpu_memory_mb,
            "device=cuda; table3_pems08_ablation; key=pdm_raw_hybrid; candidate=residual_delta; scale=0.50",
        ),
        row(
            cfg,
            "ReFAR ablation",
            "dual_average_candidate_alpha_0_5",
            average_metrics,
            train_time_sec,
            gpu_memory_mb,
            "device=cuda; table3_pems08_ablation; key=pdm_raw_hybrid; candidate=average; scale=0.50",
        ),
        row(
            cfg,
            "SameBackbone+ReFAR",
            "validation_selected_key_candidate_scale",
            full_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                "device=cuda; table3_pems08_ablation; "
                f"key={key_mode}; candidate={candidate}; scale={scale:.2f}; val_mse={val_mse:.6f}"
            ),
        ),
    ]
    append_results(output_csv, rows)
    for result in rows:
        print(
            f"{result['variant']}: MSE={float(result['mse']):.6f} "
            f"MAE={float(result['mae']):.6f} notes={result['notes']}"
        )
    return rows


def write_summary(rows):
    fields = [
        "dataset",
        "model",
        "variant",
        "mse_mean",
        "mse_std",
        "mae_mean",
        "mae_std",
        "ret_err_mean",
        "gate_mean",
        "n",
        "notes",
    ]
    groups = {}
    for result in rows:
        key = (result["dataset"], result["model"], result["variant"])
        groups.setdefault(key, []).append(result)

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (dataset, model, variant), group in groups.items():
            n = len(group)
            mse_values = [float(item["mse"]) for item in group]
            mae_values = [float(item["mae"]) for item in group]
            ret_values = [
                float(item["retrieval_error_rate"])
                for item in group
                if item["retrieval_error_rate"] != ""
            ]
            gate_values = [float(item["gate_mean"]) for item in group if item["gate_mean"] != ""]
            notes = " | ".join(sorted({str(item["notes"]) for item in group}))
            mse_mean = sum(mse_values) / n
            mae_mean = sum(mae_values) / n
            mse_std = math.sqrt(sum((value - mse_mean) ** 2 for value in mse_values) / (n - 1)) if n > 1 else 0.0
            mae_std = math.sqrt(sum((value - mae_mean) ** 2 for value in mae_values) / (n - 1)) if n > 1 else 0.0
            ret_mean = sum(ret_values) / len(ret_values) if ret_values else ""
            gate_mean = sum(gate_values) / len(gate_values) if gate_values else ""
            writer.writerow(
                {
                    "dataset": dataset,
                    "model": model,
                    "variant": variant,
                    "mse_mean": f"{mse_mean:.6f}",
                    "mse_std": f"{mse_std:.6f}",
                    "mae_mean": f"{mae_mean:.6f}",
                    "mae_std": f"{mae_std:.6f}",
                    "ret_err_mean": "" if ret_mean == "" else f"{ret_mean:.6f}",
                    "gate_mean": "" if gate_mean == "" else f"{gate_mean:.6f}",
                    "n": n,
                    "notes": notes,
                }
            )


def main():
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    for path in (RESULTS_CSV, SUMMARY_CSV):
        if path.exists():
            path.unlink()
    all_rows = []
    for seed in SEEDS:
        all_rows.extend(run_seed(seed))
    write_summary(all_rows)
    print(f"\nWrote {len(all_rows)} rows to {RESULTS_CSV}")
    print(f"Wrote summary to {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
