"""Run same-backbone ReFAR diagnostics.

This script trains one compact multiscale backbone per dataset, then evaluates
three variants from the same frozen backbone weights:
- Backbone w/o RAF
- Backbone + RAF with raw-window future retrieval and fixed alpha
- Backbone + ReFAR with validation-selected key/candidate/scale
"""

from __future__ import annotations

import csv
import argparse
import gc
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from run_darmixer_experiment import (
    CSV_FIELDS,
    MODEL_NAMES,
    RetrievalMemory,
    RunConfig,
    ForecastSystem,
    append_results,
    choose_device,
    format_csv_value,
    generate_synthetic_series,
    load_csv_series,
    resolve_memory_dtype,
    set_seed,
)


def make_cfg(
    dataset_name: str,
    csv_path: str,
    channels: int,
    output_csv: Path,
    seed: int = 2021,
    memory_max: int = 4096,
    retrieval_memory_dtype: str = "float32",
    model: str = "timemixer",
    epochs: int = 100,
    early_stopping_patience: int = 10,
    early_stopping_min_delta: float = 1e-5,
) -> RunConfig:
    return RunConfig(
        dataset_name=dataset_name,
        synthetic_profile="ett_regular",
        csv_path=Path(csv_path),
        model=model,
        seq_len=96,
        pred_len=96,
        channels=channels,
        length=1400,
        seed=seed,
        batch_size=128,
        epochs=epochs,
        hidden_dim=64,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.1,
        retrieval_top_k=5,
        retrieval_temperature=0.08,
        retrieval_alpha=0.5,
        retrieval_key="pdm_raw_hybrid",
        retrieval_value="dual_future_delta",
        coverage_threshold=0.45,
        gate_regularization=0.001,
        calibrate_gate=True,
        base_loss_weight=0.0,
        fusion_mode="validation_select",
        gate_supervision_weight=0.0,
        gate_supervision_margin=0.0,
        allow_highdim_candidates=True,
        memory_max=memory_max,
        retrieval_memory_dtype=retrieval_memory_dtype,
        device="cuda",
        output_csv=output_csv,
        notes="same_backbone_seq96_pred96",
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
    )


class LazyWindowDataset(Dataset):
    def __init__(self, series: np.ndarray, seq_len: int, pred_len: int, start_index: int = 0) -> None:
        total = len(series) - seq_len - pred_len + 1
        if total <= 0:
            raise ValueError(
                f"Series length {len(series)} is too short for seq_len={seq_len} and pred_len={pred_len}."
            )
        self.series = torch.from_numpy(np.ascontiguousarray(series.astype(np.float32, copy=False)))
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.start_index = start_index

    def __len__(self) -> int:
        return len(self.series) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_start = idx
        x_stop = x_start + self.seq_len
        y_stop = x_stop + self.pred_len
        return (
            self.series[x_start:x_stop],
            self.series[x_stop:y_stop],
            torch.tensor(self.start_index + idx, dtype=torch.long),
        )


def make_indexed_windows(
    series: np.ndarray,
    seq_len: int,
    pred_len: int,
    indices: np.ndarray,
    dtype: np.dtype = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.empty((len(indices), seq_len, series.shape[1]), dtype=dtype)
    ys = np.empty((len(indices), pred_len, series.shape[1]), dtype=dtype)
    for row, idx in enumerate(indices.tolist()):
        xs[row] = series[idx : idx + seq_len]
        ys[row] = series[idx + seq_len : idx + seq_len + pred_len]
    return xs, ys


def prepare_same_backbone_data(cfg: RunConfig) -> tuple[Dataset, Dataset, Dataset, np.ndarray, np.ndarray]:
    if cfg.csv_path is not None:
        raw = load_csv_series(cfg.csv_path, channels=cfg.channels)
    else:
        raw = generate_synthetic_series(cfg.synthetic_profile, cfg.length, cfg.channels, cfg.seed)

    n = len(raw)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    train_raw = raw[:train_end]
    val_raw = raw[train_end - cfg.seq_len - cfg.pred_len + 1 : val_end]
    test_raw = raw[val_end - cfg.seq_len - cfg.pred_len + 1 :]

    mean = train_raw.mean(axis=0, keepdims=True)
    std = train_raw.std(axis=0, keepdims=True) + 1e-6
    train_norm = (train_raw - mean) / std
    val_norm = (val_raw - mean) / std
    test_norm = (test_raw - mean) / std

    train_ds = LazyWindowDataset(train_norm, cfg.seq_len, cfg.pred_len, start_index=0)
    val_ds = LazyWindowDataset(val_norm, cfg.seq_len, cfg.pred_len, start_index=len(train_ds))
    test_ds = LazyWindowDataset(
        test_norm,
        cfg.seq_len,
        cfg.pred_len,
        start_index=len(train_ds) + len(val_ds),
    )

    train_total = len(train_ds)
    if cfg.memory_max > 0 and train_total > cfg.memory_max:
        memory_indices = np.linspace(0, train_total - 1, cfg.memory_max).round().astype(np.int64)
    else:
        memory_indices = np.arange(train_total, dtype=np.int64)
    memory_np_dtype = np.float16 if cfg.retrieval_memory_dtype == "float16" else np.float32
    train_x, train_y = make_indexed_windows(
        train_norm,
        cfg.seq_len,
        cfg.pred_len,
        memory_indices,
        dtype=memory_np_dtype,
    )
    return train_ds, val_ds, test_ds, train_x, train_y


def train_backbone(
    cfg: RunConfig,
    device: torch.device,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> tuple[ForecastSystem, float, dict[str, float | int | bool]]:
    model = ForecastSystem(replace(cfg, model="timemixer")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_val = math.inf
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_epoch = cfg.epochs
    early_stopped = False
    start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for x, y, _idx in train_loader:
            x = x.to(device)
            y = y.to(device)
            pred, _base, _features = model(x, memory=None)
            loss = F.mse_loss(pred, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_metrics = evaluate_base(model, val_loader, device)
        improved = val_metrics["mse"] < best_val - cfg.early_stopping_min_delta
        if improved:
            best_val = val_metrics["mse"]
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
        print(
            f"epoch={epoch:03d} model=same_backbone dataset={cfg.dataset_name} "
            f"val_mse={val_metrics['mse']:.5f} val_mae={val_metrics['mae']:.5f} "
            f"best_epoch={best_epoch:03d} wait={epochs_without_improvement}"
        )
        if cfg.early_stopping_patience > 0 and epochs_without_improvement >= cfg.early_stopping_patience:
            stopped_epoch = epoch
            early_stopped = True
            print(
                f"early_stop model=same_backbone dataset={cfg.dataset_name} "
                f"best_epoch={best_epoch:03d} best_val_mse={best_val:.6f} "
                f"stopped_epoch={stopped_epoch:03d} patience={cfg.early_stopping_patience} "
                f"min_delta={cfg.early_stopping_min_delta:g}"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    return (
        model,
        time.perf_counter() - start,
        {
            "best_epoch": best_epoch,
            "stopped_epoch": stopped_epoch,
            "best_val_mse": best_val,
            "early_stopped": early_stopped,
        },
    )


@torch.no_grad()
def evaluate_base(model: ForecastSystem, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    total_count = 0
    start = time.perf_counter()
    for x, y, _idx in loader:
        x = x.to(device)
        y = y.to(device)
        pred, _base, _features = model(x, memory=None)
        total_mse += ((pred - y) ** 2).mean(dim=(1, 2)).sum().item()
        total_mae += (pred - y).abs().mean(dim=(1, 2)).sum().item()
        total_count += x.shape[0]
    elapsed = time.perf_counter() - start
    return {
        "mse": total_mse / total_count,
        "mae": total_mae / total_count,
        "inference_time_ms": 1000.0 * elapsed / max(total_count, 1),
    }


@torch.no_grad()
def evaluate_mixed(
    backbone: ForecastSystem,
    loader: DataLoader,
    device: torch.device,
    memory: RetrievalMemory,
    candidate: str,
    scale: float,
) -> dict[str, float]:
    backbone.eval()
    total_mse = 0.0
    total_mae = 0.0
    total_base_mse = 0.0
    total_retrieval_worse = 0.0
    total_count = 0
    feature_sums: dict[str, float] = {}
    batch_count = 0
    start = time.perf_counter()

    for x, y, _idx in loader:
        x = x.to(device)
        y = y.to(device)
        base, _unused, _features = backbone(x, memory=None)
        retrieved_value, features = memory.retrieve(x)
        retrieved_future = retrieved_value[..., 0]
        residual_corrected = base + retrieved_value[..., 1]
        if candidate == "future":
            retrieval_candidate = retrieved_future
        elif candidate == "average":
            retrieval_candidate = 0.5 * (retrieved_future + residual_corrected)
        else:
            retrieval_candidate = residual_corrected
        pred = base + scale * (retrieval_candidate - base)

        sample_mse = ((pred - y) ** 2).mean(dim=(1, 2))
        sample_base_mse = ((base - y) ** 2).mean(dim=(1, 2))
        total_mse += sample_mse.sum().item()
        total_base_mse += sample_base_mse.sum().item()
        total_mae += (pred - y).abs().mean(dim=(1, 2)).sum().item()
        total_retrieval_worse += (sample_mse > sample_base_mse).float().sum().item()
        total_count += x.shape[0]
        for key in ("coverage", "gap", "concentration"):
            feature_sums[key] = feature_sums.get(key, 0.0) + features[key].mean().item()
        batch_count += 1

    elapsed = time.perf_counter() - start
    result = {
        "mse": total_mse / total_count,
        "mae": total_mae / total_count,
        "base_mse": total_base_mse / total_count,
        "retrieval_error_rate": total_retrieval_worse / total_count,
        "gate_mean": scale,
        "inference_time_ms": 1000.0 * elapsed / max(total_count, 1),
    }
    for key, value in feature_sums.items():
        result[key] = value / max(batch_count, 1)
    return result


def calibrate_selector(
    backbone: ForecastSystem,
    val_loader: DataLoader,
    device: torch.device,
    memories: dict[str, RetrievalMemory],
) -> tuple[str, str, float, float]:
    candidates = ("future", "residual_delta", "average")
    scales = [round(i / 20.0, 2) for i in range(0, 21)]
    best = ("", "", 0.0, math.inf)
    for key_mode, memory in memories.items():
        for candidate in candidates:
            for scale in scales:
                metrics = evaluate_mixed(backbone, val_loader, device, memory, candidate, scale)
                if metrics["mse"] < best[3]:
                    best = (key_mode, candidate, scale, metrics["mse"])
    return best


def row(
    cfg: RunConfig,
    model_name: str,
    variant: str,
    metrics: dict[str, float],
    train_time_sec: float,
    gpu_memory_mb: float,
    notes: str,
) -> dict[str, float | str | int]:
    return {
        "phase": "csv_experiment",
        "dataset": cfg.dataset_name,
        "variables": cfg.channels,
        "seq_len": cfg.seq_len,
        "pred_len": cfg.pred_len,
        "model": model_name,
        "variant": variant,
        "seed": cfg.seed,
        "mse": metrics["mse"],
        "mae": metrics["mae"],
        "kb_coverage": metrics.get("coverage", ""),
        "topk_similarity_gap": metrics.get("gap", ""),
        "similarity_concentration": metrics.get("concentration", ""),
        "retrieval_error_rate": metrics.get("retrieval_error_rate", ""),
        "gate_mean": metrics.get("gate_mean", ""),
        "train_time_sec": train_time_sec,
        "inference_time_ms": metrics["inference_time_ms"],
        "gpu_memory_mb": gpu_memory_mb,
        "status": "completed",
        "notes": notes,
    }


def run_dataset(cfg: RunConfig, selector_key_modes: tuple[str, ...] = ("raw", "pdm_raw_hybrid")) -> list[dict[str, float | str | int]]:
    print(f"\n=== Same-backbone run: {cfg.dataset_name} ===")
    set_seed(cfg.seed)
    device = choose_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_ds, val_ds, test_ds, train_x, train_y = prepare_same_backbone_data(cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    if cfg.channels >= 800:
        eval_batch_size = min(cfg.batch_size, 16)
    elif cfg.channels >= 256:
        eval_batch_size = min(cfg.batch_size, 32)
    else:
        eval_batch_size = cfg.batch_size
    if eval_batch_size != cfg.batch_size:
        print(
            f"using_eval_batch_size={eval_batch_size} for dataset={cfg.dataset_name} "
            f"channels={cfg.channels}"
        )
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, drop_last=False)

    backbone, train_time_sec, training_info = train_backbone(cfg, device, train_loader, val_loader)
    base_metrics = evaluate_base(backbone, test_loader, device)
    memory_dtype = resolve_memory_dtype(cfg.retrieval_memory_dtype, device)

    raw_memory = RetrievalMemory.build(
        windows_x=train_x,
        windows_y=train_y,
        device=device,
        top_k=cfg.retrieval_top_k,
        temperature=cfg.retrieval_temperature,
        coverage_threshold=cfg.coverage_threshold,
        memory_max=cfg.memory_max,
        key_mode="raw",
        value_mode="dual_future_delta",
        storage_dtype=memory_dtype,
    )
    memories = {"raw": raw_memory}
    if "pdm_raw_hybrid" in selector_key_modes:
        memories["pdm_raw_hybrid"] = RetrievalMemory.build(
            windows_x=train_x,
            windows_y=train_y,
            device=device,
            top_k=cfg.retrieval_top_k,
            temperature=cfg.retrieval_temperature,
            coverage_threshold=cfg.coverage_threshold,
            memory_max=cfg.memory_max,
            key_mode="pdm_raw_hybrid",
            value_mode="dual_future_delta",
            storage_dtype=memory_dtype,
        )
    del train_x, train_y
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    raf_metrics = evaluate_mixed(
        backbone,
        test_loader,
        device,
        raw_memory,
        candidate="future",
        scale=cfg.retrieval_alpha,
    )
    key_mode, candidate, scale, val_mse = calibrate_selector(
        backbone,
        val_loader,
        device,
        memories,
    )
    refar_memory = memories[key_mode]
    refar_metrics = evaluate_mixed(backbone, test_loader, device, refar_memory, candidate, scale)

    gpu_memory_mb = 0.0
    if device.type == "cuda":
        gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)

    print(
        f"{cfg.dataset_name}: base={base_metrics['mse']:.5f}, "
        f"raf={raf_metrics['mse']:.5f}, "
        f"refar={refar_metrics['mse']:.5f} "
        f"selector={key_mode}/{candidate}/scale={scale:.2f}/val={val_mse:.5f}"
    )

    return [
        row(
            cfg,
            "SameBackbone",
            "w_o_raf",
            base_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                f"device={device}; same_backbone_seq96_pred96; max_epochs={cfg.epochs}; "
                f"patience={cfg.early_stopping_patience}; min_delta={cfg.early_stopping_min_delta:g}; "
                f"memory_max={cfg.memory_max}; memory_dtype={cfg.retrieval_memory_dtype}; "
                f"stopped_epoch={training_info['stopped_epoch']}; best_epoch={training_info['best_epoch']}; "
                f"best_val_mse={training_info['best_val_mse']:.6f}; early_stopped={training_info['early_stopped']}"
            ),
        ),
        row(
            cfg,
            "SameBackbone+RAF",
            "raw_future_alpha_0_5",
            raf_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                f"device={device}; same_backbone_seq96_pred96; key=raw; "
                f"candidate=future; scale=0.50; memory_dtype={cfg.retrieval_memory_dtype}; "
                f"memory_max={cfg.memory_max}; "
                f"max_epochs={cfg.epochs}; stopped_epoch={training_info['stopped_epoch']}; "
                f"best_epoch={training_info['best_epoch']}; best_val_mse={training_info['best_val_mse']:.6f}"
            ),
        ),
        row(
            cfg,
            "SameBackbone+ReFAR",
            "validation_selected_key_candidate_scale",
            refar_metrics,
            train_time_sec,
            gpu_memory_mb,
            (
                f"device={device}; same_backbone_seq96_pred96; "
                f"key={key_mode}; candidate={candidate}; scale={scale:.2f}; "
                f"val_mse={val_mse:.6f}; memory_dtype={cfg.retrieval_memory_dtype}; "
                f"memory_max={cfg.memory_max}; "
                f"max_epochs={cfg.epochs}; stopped_epoch={training_info['stopped_epoch']}; "
                f"best_epoch={training_info['best_epoch']}; best_val_mse={training_info['best_val_mse']:.6f}"
            ),
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run same-backbone ReFAR diagnostics.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/refar_same_backbone_seq96_pred96_results.csv"),
        help="CSV path for experiment results.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[2021],
        help="One or more random seeds to run.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[
            "ett",
            "etth2",
            "ettm1",
            "ettm2",
            "weather",
            "electricity64",
            "traffic64",
            "pems08",
            "pems04",
            "pems03",
            "pems07",
            "electricityfull",
            "trafficfull",
        ],
        default=["ett", "weather", "electricity64", "traffic64"],
        help="Dataset configurations to run.",
    )
    parser.add_argument(
        "--memory-max",
        type=int,
        default=4096,
        help="Maximum retrieval memory items.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Maximum training epochs for the shared backbone.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=10,
        help="Stop after this many epochs without validation-MSE improvement. 0 disables early stopping.",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-5,
        help="Minimum validation-MSE improvement required to reset patience.",
    )
    parser.add_argument(
        "--retrieval-memory-dtype",
        choices=["float32", "float16"],
        default="float32",
        help="Storage dtype for retrieval memory keys and values.",
    )
    parser.add_argument(
        "--selector-key-modes",
        nargs="+",
        choices=["raw", "pdm_raw_hybrid"],
        default=["raw", "pdm_raw_hybrid"],
        help="Retrieval key modes considered by the ReFAR validation selector.",
    )
    args = parser.parse_args()

    output_csv = args.output_csv
    if output_csv.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_csv.rename(output_csv.with_name(f"{output_csv.stem}_{stamp}{output_csv.suffix}"))

    all_rows: list[dict[str, float | str | int]] = []
    dataset_factories = {
        "ett": lambda seed: make_cfg(
            "ETTh1",
            "data/ETT/ETTh1.csv",
            7,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "etth2": lambda seed: make_cfg(
            "ETTh2",
            "data/ETT/ETTh2.csv",
            7,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "ettm1": lambda seed: make_cfg(
            "ETTm1",
            "data/ETT/ETTm1.csv",
            7,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "ettm2": lambda seed: make_cfg(
            "ETTm2",
            "data/ETT/ETTm2.csv",
            7,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "weather": lambda seed: make_cfg(
            "Weather",
            "data/weather/weather.csv",
            21,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "electricity64": lambda seed: make_cfg(
            "Electricity-64",
            "data/electricity/electricity.csv",
            64,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "traffic64": lambda seed: make_cfg(
            "Traffic-64",
            "data/traffic/traffic.csv",
            64,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "pems08": lambda seed: make_cfg(
            "PEMS08",
            "data/PEMS/PEMS08.npz",
            170,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "pems04": lambda seed: make_cfg(
            "PEMS04",
            "data/PEMS/PEMS04.npz",
            307,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "pems03": lambda seed: make_cfg(
            "PEMS03",
            "data/PEMS/PEMS03.npz",
            358,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "pems07": lambda seed: make_cfg(
            "PEMS07",
            "data/PEMS/PEMS07.npz",
            883,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "electricityfull": lambda seed: make_cfg(
            "Electricity-full",
            "data/electricity/electricity.csv",
            321,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
        "trafficfull": lambda seed: make_cfg(
            "Traffic-full",
            "data/traffic/traffic.csv",
            862,
            output_csv,
            seed=seed,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        ),
    }
    for seed in args.seeds:
        datasets = [dataset_factories[name](seed) for name in args.datasets]
        for cfg in datasets:
            rows = run_dataset(cfg, tuple(args.selector_key_modes))
            all_rows.extend(rows)
            append_results(output_csv, rows)
    print(f"\nWrote {len(all_rows)} row(s) to {output_csv.resolve()}")


if __name__ == "__main__":
    main()
