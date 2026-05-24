from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "darmixer_experiment"))

from run_darmixer_experiment import (  # noqa: E402
    RetrievalMemory,
    append_results,
    build_descriptor,
    choose_device,
    prepare_data,
    resolve_memory_dtype,
    set_seed,
)
from run_refar_same_backbone_experiment import (  # noqa: E402
    evaluate_base,
    evaluate_mixed,
    make_cfg,
    row,
    train_backbone,
)


RESULTS_CSV = Path(
    os.environ.get(
        "REFAR_COMPONENT_RESULTS_CSV",
        str(ROOT / "outputs" / "refar_pems08_component_ablation_results.csv"),
    )
)
SUMMARY_CSV = Path(
    os.environ.get(
        "REFAR_COMPONENT_SUMMARY_CSV",
        str(ROOT / "outputs" / "refar_pems08_component_ablation_summary.csv"),
    )
)
SEEDS = (2021, 2022, 2023)
CANDIDATES = ("future", "residual_delta", "average")
SCALES = tuple(round(i / 20.0, 2) for i in range(0, 21))


class ComponentRetrievalMemory(RetrievalMemory):
    def __init__(
        self,
        *args,
        descriptor_scales: tuple[int, ...],
        adaptive_k: bool,
        adaptive_mass: float,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.descriptor_scales = descriptor_scales
        self.adaptive_k = adaptive_k
        self.adaptive_mass = adaptive_mass

    @classmethod
    def build(
        cls,
        windows_x: np.ndarray,
        windows_y: np.ndarray,
        device: torch.device,
        top_k: int,
        temperature: float,
        coverage_threshold: float,
        memory_max: int,
        key_mode: str,
        value_mode: str,
        descriptor_scales: tuple[int, ...] = (3, 7, 15),
        adaptive_k: bool = False,
        adaptive_mass: float = 0.85,
        batch_size: int = 512,
        storage_dtype: torch.dtype = torch.float32,
    ) -> "ComponentRetrievalMemory":
        n = len(windows_x)
        if memory_max > 0 and n > memory_max:
            selected = np.linspace(0, n - 1, memory_max).round().astype(np.int64)
        else:
            selected = np.arange(n, dtype=np.int64)

        x_mem_np = windows_x[selected]
        y_mem_np = windows_y[selected]
        if value_mode == "dual_future_delta":
            y_delta_np = y_mem_np - np.repeat(x_mem_np[:, -1:, :], y_mem_np.shape[1], axis=1)
            y_value_np = np.stack([y_mem_np, y_delta_np], axis=-1)
        elif value_mode == "residual_delta":
            y_value_np = y_mem_np - np.repeat(x_mem_np[:, -1:, :], y_mem_np.shape[1], axis=1)
        else:
            y_value_np = y_mem_np

        key_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(x_mem_np), batch_size):
                stop = start + batch_size
                x_batch = torch.as_tensor(x_mem_np[start:stop], dtype=torch.float32, device=device)
                key_chunks.append(
                    build_descriptor(x_batch, key_mode, scales=descriptor_scales).detach().to(storage_dtype)
                )
        keys = torch.cat(key_chunks, dim=0)
        values = torch.as_tensor(y_value_np, dtype=storage_dtype, device=device)
        return cls(
            keys=keys,
            values=values,
            memory_indices=selected,
            top_k=top_k,
            temperature=temperature,
            coverage_threshold=coverage_threshold,
            channels=windows_x.shape[-1],
            seq_len=windows_x.shape[1],
            pred_len=windows_y.shape[1],
            key_mode=key_mode,
            descriptor_scales=descriptor_scales,
            adaptive_k=adaptive_k,
            adaptive_mass=adaptive_mass,
        )

    def retrieve(
        self,
        x: torch.Tensor,
        exclude_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        query = build_descriptor(x, self.key_mode, scales=self.descriptor_scales).to(self.keys.dtype)
        sim = query @ self.keys.T
        self._mask_excluded(sim, exclude_indices)

        k = min(self.top_k, self.keys.shape[0])
        if k < 1:
            raise ValueError("Retrieval memory is empty.")

        top_vals, top_idx = torch.topk(sim, k=k, dim=1)
        safe_temp = max(self.temperature, 1e-4)
        top_vals_float = top_vals.float()
        weights = torch.softmax(top_vals_float / safe_temp, dim=1)
        if self.adaptive_k and k > 1:
            cumulative = weights.cumsum(dim=1)
            selected_k = torch.argmax((cumulative >= self.adaptive_mass).int(), dim=1) + 1
            ranks = torch.arange(k, device=x.device).view(1, -1)
            mask = ranks < selected_k.view(-1, 1)
            weights = weights * mask.to(weights.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        else:
            selected_k = torch.full((x.shape[0],), k, dtype=torch.long, device=x.device)

        selected_values = self.values[top_idx]
        weight_shape = weights.shape + (1,) * (selected_values.dim() - weights.dim())
        retrieved = torch.sum(selected_values * weights.reshape(weight_shape), dim=1).to(x.dtype)

        top1 = top_vals_float[:, 0]
        top2 = top_vals_float[:, 1] if k > 1 else top1
        gap = top1 - top2
        topk_mean = top_vals.mean(dim=1)
        topk_var = top_vals.var(dim=1, unbiased=False)
        topk_std = torch.sqrt(topk_var + 1e-8)
        concentration = (top1 - topk_mean) / (topk_std + 1e-6)
        coverage = (top1 > self.coverage_threshold).float()
        return retrieved, {
            "top1": top1,
            "gap": gap,
            "topk_mean": topk_mean,
            "topk_var": topk_var,
            "coverage": coverage,
            "concentration": concentration,
            "adaptive_k": selected_k.float(),
        }


def select_on_validation(backbone, val_loader, device, memory, candidates=CANDIDATES, scales=SCALES):
    best = ("", 0.0, math.inf)
    for candidate in candidates:
        for scale in scales:
            metrics = evaluate_mixed(backbone, val_loader, device, memory, candidate, scale)
            if metrics["mse"] < best[2]:
                best = (candidate, scale, metrics["mse"])
    return best


def build_memory(
    cfg,
    train_x,
    train_y,
    device,
    memory_dtype,
    key_mode: str,
    descriptor_scales: tuple[int, ...],
    top_k: int,
    adaptive_k: bool = False,
) -> ComponentRetrievalMemory:
    return ComponentRetrievalMemory.build(
        windows_x=train_x,
        windows_y=train_y,
        device=device,
        top_k=top_k,
        temperature=cfg.retrieval_temperature,
        coverage_threshold=cfg.coverage_threshold,
        memory_max=cfg.memory_max,
        key_mode=key_mode,
        value_mode="dual_future_delta",
        descriptor_scales=descriptor_scales,
        adaptive_k=adaptive_k,
        storage_dtype=memory_dtype,
    )


def run_seed(seed: int):
    cfg = make_cfg(
        "PEMS08",
        "data/PEMS/PEMS08.npz",
        170,
        RESULTS_CSV,
        seed=seed,
        memory_max=4096,
        retrieval_memory_dtype="float32",
    )
    print(f"\n=== PEMS08 component ablation seed={seed} ===")
    set_seed(seed)
    device = choose_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_ds, val_ds, test_ds, train_x, train_y = prepare_data(cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    backbone, train_time_sec, training_info = train_backbone(cfg, device, train_loader, val_loader)
    training_note = (
        f"max_epochs={cfg.epochs}; stopped_epoch={training_info['stopped_epoch']}; "
        f"best_epoch={training_info['best_epoch']}; best_val_mse={training_info['best_val_mse']:.6f}; "
        f"early_stopped={training_info['early_stopped']}"
    )
    base_metrics = evaluate_base(backbone, test_loader, device)
    memory_dtype = resolve_memory_dtype(cfg.retrieval_memory_dtype, device)

    raw_memory = build_memory(cfg, train_x, train_y, device, memory_dtype, "raw", (3, 7, 15), 5)
    multiscale_memory = build_memory(
        cfg, train_x, train_y, device, memory_dtype, "pdm_raw_hybrid", (3, 7, 15), 5
    )
    single_scale_memory = build_memory(
        cfg, train_x, train_y, device, memory_dtype, "pdm_raw_hybrid", (7,), 5
    )
    adaptive_memory = build_memory(
        cfg, train_x, train_y, device, memory_dtype, "pdm_raw_hybrid", (3, 7, 15), 8, adaptive_k=True
    )

    raw_candidate, raw_scale, raw_val = select_on_validation(backbone, val_loader, device, raw_memory)
    fixed_candidate, fixed_scale, fixed_val = select_on_validation(backbone, val_loader, device, multiscale_memory)
    single_candidate, single_scale, single_val = select_on_validation(
        backbone, val_loader, device, single_scale_memory
    )
    adaptive_candidate, adaptive_scale, adaptive_val = select_on_validation(
        backbone, val_loader, device, adaptive_memory
    )

    raw_metrics = evaluate_mixed(backbone, test_loader, device, raw_memory, raw_candidate, raw_scale)
    fixed_metrics = evaluate_mixed(backbone, test_loader, device, multiscale_memory, fixed_candidate, fixed_scale)
    no_gate_metrics = evaluate_mixed(backbone, test_loader, device, multiscale_memory, fixed_candidate, 1.0)
    single_metrics = evaluate_mixed(
        backbone, test_loader, device, single_scale_memory, single_candidate, single_scale
    )
    ungated_output_metrics = evaluate_mixed(backbone, test_loader, device, multiscale_memory, "average", 1.0)
    adaptive_metrics = evaluate_mixed(
        backbone, test_loader, device, adaptive_memory, adaptive_candidate, adaptive_scale
    )

    gpu_memory_mb = 0.0
    if device.type == "cuda":
        gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)

    rows = [
        row(
            cfg,
            "SameBackbone",
            "backbone_no_retrieval",
            base_metrics,
            train_time_sec,
            gpu_memory_mb,
            f"device={device}; component_ablation; no retrieval; {training_note}",
        ),
        row(
            cfg,
            "ReFAR ablation",
            "w_o_dimension_aware_retrieval",
            raw_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                f"device={device}; component_ablation; raw sequence embeddings; "
                f"candidate={raw_candidate}; scale={raw_scale:.2f}; val_mse={raw_val:.6f}; {training_note}"
            ),
        ),
        row(
            cfg,
            "ReFAR ablation",
            "w_o_reliability_gate",
            no_gate_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                f"device={device}; component_ablation; gate forced to 1.00; "
                f"key=pdm_raw_hybrid; candidate={fixed_candidate}; fixed_k=5; val_mse={fixed_val:.6f}; {training_note}"
            ),
        ),
        row(
            cfg,
            "ReFAR ablation",
            "w_o_multiscale_retrieval_memory",
            single_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                f"device={device}; component_ablation; single descriptor scale=(7,); "
                f"candidate={single_candidate}; scale={single_scale:.2f}; val_mse={single_val:.6f}; {training_note}"
            ),
        ),
        row(
            cfg,
            "ReFAR ablation",
            "w_o_reliability_aware_fusion",
            ungated_output_metrics,
            train_time_sec,
            gpu_memory_mb,
            f"device={device}; component_ablation; ungated output-concat proxy; candidate=average; scale=1.00; {training_note}",
        ),
        row(
            cfg,
            "ReFAR fixed-k",
            "fixed_k_retrieval",
            fixed_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                f"device={device}; component_ablation; key=pdm_raw_hybrid; fixed_k=5; "
                f"candidate={fixed_candidate}; scale={fixed_scale:.2f}; val_mse={fixed_val:.6f}; {training_note}"
            ),
        ),
        row(
            cfg,
            "ReFAR adaptive-k",
            "adaptive_k_retrieval",
            adaptive_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                f"device={device}; component_ablation; key=pdm_raw_hybrid; adaptive_k=max8,mass0.85; "
                f"candidate={adaptive_candidate}; scale={adaptive_scale:.2f}; val_mse={adaptive_val:.6f}; {training_note}"
            ),
        ),
    ]
    append_results(RESULTS_CSV, rows)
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
