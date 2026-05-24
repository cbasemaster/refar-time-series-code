"""Run Chronos foundation-backbone ReFAR diagnostics.

The script evaluates a frozen Chronos backbone under three output-level variants:
- Chronos baseline
- Chronos + naive RAF using train-only raw-window retrieval
- Chronos + ReFAR with validation-selected key, candidate, and scale

This is intentionally separate from the same-backbone TimeMixer-style pipeline so
foundation-model evidence can be added without disturbing the existing runs.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F


def channel_standardize(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
    return (x - mean) / std


def moving_average(x: torch.Tensor, kernel: int) -> torch.Tensor:
    pad = kernel // 2
    xt = x.transpose(1, 2)
    xt = F.pad(xt, (pad, pad), mode="replicate")
    return F.avg_pool1d(xt, kernel_size=kernel, stride=1).transpose(1, 2)


def build_descriptor(
    x: torch.Tensor,
    key_mode: str,
    scales: Iterable[int] = (3, 7, 15),
    bins: int = 4,
) -> torch.Tensor:
    x = channel_standardize(x.float())
    if key_mode == "raw":
        return F.normalize(x.reshape(x.shape[0], -1), p=2, dim=1)

    parts: list[torch.Tensor] = []
    if key_mode == "pdm_raw_hybrid":
        raw_pooled = F.adaptive_avg_pool1d(x.transpose(1, 2), bins * 2)
        raw_energy = F.adaptive_avg_pool1d(x.abs().transpose(1, 2), bins * 2)
        raw_slope = x[:, -1, :] - x[:, 0, :]
        parts.extend([raw_pooled.reshape(x.shape[0], -1), raw_energy.reshape(x.shape[0], -1), raw_slope])

    for kernel in scales:
        trend = moving_average(x, kernel)
        seasonal = x - trend
        for signal in (trend, seasonal):
            pooled = F.adaptive_avg_pool1d(signal.transpose(1, 2), bins)
            energy = F.adaptive_avg_pool1d(signal.abs().transpose(1, 2), bins)
            parts.extend([pooled.reshape(x.shape[0], -1), energy.reshape(x.shape[0], -1)])
    return F.normalize(torch.cat(parts, dim=1), p=2, dim=1)


def load_csv_series(csv_path: Path, channels: int | None) -> np.ndarray:
    frame = pd.read_csv(csv_path)
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.empty:
        raise ValueError(f"No numeric columns found in {csv_path}.")
    if channels is not None and channels > 0:
        numeric = numeric.iloc[:, :channels]
    numeric = numeric.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    return numeric.to_numpy(dtype=np.float32)


def make_windows(series: np.ndarray, seq_len: int, pred_len: int, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.empty((len(indices), seq_len, series.shape[1]), dtype=np.float32)
    ys = np.empty((len(indices), pred_len, series.shape[1]), dtype=np.float32)
    for row, idx in enumerate(indices.tolist()):
        xs[row] = series[idx : idx + seq_len]
        ys[row] = series[idx + seq_len : idx + seq_len + pred_len]
    return xs, ys


def spaced_indices(total: int, limit: int, offset: int = 0) -> np.ndarray:
    if total <= 0:
        raise ValueError("Window split is empty.")
    if limit <= 0 or total <= limit:
        return np.arange(total, dtype=np.int64) + offset
    return np.linspace(0, total - 1, limit).round().astype(np.int64) + offset


@dataclass
class SplitData:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray


def prepare_data(
    csv_path: Path,
    channels: int | None,
    seq_len: int,
    pred_len: int,
    max_memory_windows: int,
    max_val_windows: int,
    max_test_windows: int,
) -> SplitData:
    raw = load_csv_series(csv_path, channels)
    n = len(raw)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    train_raw = raw[:train_end]
    val_raw = raw[train_end - seq_len - pred_len + 1 : val_end]
    test_raw = raw[val_end - seq_len - pred_len + 1 :]

    mean = train_raw.mean(axis=0, keepdims=True)
    std = train_raw.std(axis=0, keepdims=True) + 1e-6
    train_norm = (train_raw - mean) / std
    val_norm = (val_raw - mean) / std
    test_norm = (test_raw - mean) / std

    train_total = len(train_norm) - seq_len - pred_len + 1
    val_total = len(val_norm) - seq_len - pred_len + 1
    test_total = len(test_norm) - seq_len - pred_len + 1

    train_idx = spaced_indices(train_total, max_memory_windows)
    val_idx = spaced_indices(val_total, max_val_windows)
    test_idx = spaced_indices(test_total, max_test_windows)

    train_x, train_y = make_windows(train_norm, seq_len, pred_len, train_idx)
    val_x, val_y = make_windows(val_norm, seq_len, pred_len, val_idx)
    test_x, test_y = make_windows(test_norm, seq_len, pred_len, test_idx)
    return SplitData(train_x, train_y, val_x, val_y, test_x, test_y)


class ChronosForecaster:
    def __init__(
        self,
        model_id: str,
        pred_len: int,
        num_samples: int,
        series_batch_size: int,
        device: str,
    ) -> None:
        from chronos import BaseChronosPipeline

        self.pred_len = pred_len
        self.num_samples = num_samples
        self.series_batch_size = series_batch_size
        dtype = torch.float16 if device == "cuda" and torch.cuda.is_available() else torch.float32
        self.pipeline = BaseChronosPipeline.from_pretrained(
            model_id,
            device_map=device,
            torch_dtype=dtype,
        )
        self.supports_num_samples = "num_samples" in inspect.signature(self.pipeline.predict).parameters

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        n, seq_len, channels = x.shape
        contexts = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1).reshape(n * channels, seq_len)))
        preds: list[torch.Tensor] = []
        for start in range(0, len(contexts), self.series_batch_size):
            batch = contexts[start : start + self.series_batch_size]
            if self.supports_num_samples:
                forecast = self.pipeline.predict(
                    batch,
                    prediction_length=self.pred_len,
                    num_samples=self.num_samples,
                    limit_prediction_length=False,
                )
            else:
                forecast = self.pipeline.predict(
                    batch,
                    prediction_length=self.pred_len,
                    limit_prediction_length=False,
                )
            if isinstance(forecast, tuple):
                forecast = forecast[0]
            if forecast.dim() == 3:
                point = forecast.median(dim=1).values
            else:
                point = forecast
            preds.append(point.detach().cpu().float())
        flat = torch.cat(preds, dim=0).numpy()
        flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
        return flat.reshape(n, channels, self.pred_len).transpose(0, 2, 1).astype(np.float32)


class FoundationRetrievalMemory:
    def __init__(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        key_mode: str,
        top_k: int,
        temperature: float,
        coverage_threshold: float,
    ) -> None:
        self.keys = keys
        self.values = values
        self.key_mode = key_mode
        self.top_k = top_k
        self.temperature = temperature
        self.coverage_threshold = coverage_threshold

    @classmethod
    def build(
        cls,
        windows_x: np.ndarray,
        windows_y: np.ndarray,
        base_y: np.ndarray,
        key_mode: str,
        top_k: int,
        temperature: float,
        coverage_threshold: float,
        device: torch.device,
        storage_dtype: torch.dtype,
        batch_size: int = 256,
    ) -> "FoundationRetrievalMemory":
        key_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(windows_x), batch_size):
                stop = start + batch_size
                xb = torch.as_tensor(windows_x[start:stop], dtype=torch.float32, device=device)
                key_chunks.append(build_descriptor(xb, key_mode).detach().to(storage_dtype))
        keys = torch.cat(key_chunks, dim=0)
        delta = windows_y - base_y
        values_np = np.stack([windows_y, delta], axis=-1).astype(np.float32)
        values = torch.as_tensor(values_np, dtype=storage_dtype, device=device)
        return cls(keys, values, key_mode, top_k, temperature, coverage_threshold)

    @torch.no_grad()
    def retrieve(self, x_np: np.ndarray, device: torch.device) -> tuple[np.ndarray, dict[str, float]]:
        x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
        query = build_descriptor(x, self.key_mode).to(self.keys.dtype)
        sim = query @ self.keys.T
        k = min(self.top_k, self.keys.shape[0])
        top_vals, top_idx = torch.topk(sim, k=k, dim=1)
        weights = torch.softmax(top_vals.float() / max(self.temperature, 1e-4), dim=1)
        selected = self.values[top_idx]
        weight_shape = weights.shape + (1,) * (selected.dim() - weights.dim())
        retrieved = torch.sum(selected * weights.reshape(weight_shape), dim=1).float()

        top1 = top_vals.float()[:, 0]
        top2 = top_vals.float()[:, 1] if k > 1 else top1
        topk_mean = top_vals.float().mean(dim=1)
        topk_std = torch.sqrt(top_vals.float().var(dim=1, unbiased=False) + 1e-8)
        features = {
            "coverage": (top1 > self.coverage_threshold).float().mean().item(),
            "gap": (top1 - top2).mean().item(),
            "concentration": ((top1 - topk_mean) / (topk_std + 1e-6)).mean().item(),
        }
        return retrieved.cpu().numpy(), features


def metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "mse": float(np.mean((pred - y) ** 2)),
        "mae": float(np.mean(np.abs(pred - y))),
    }


def evaluate_mixed(
    x: np.ndarray,
    y: np.ndarray,
    base: np.ndarray,
    memory: FoundationRetrievalMemory,
    candidate: str,
    scale: float,
    device: torch.device,
) -> dict[str, float]:
    retrieved, features = memory.retrieve(x, device)
    retrieved_future = retrieved[..., 0]
    residual_corrected = base + retrieved[..., 1]
    if candidate == "future":
        selected = retrieved_future
    elif candidate == "average":
        selected = 0.5 * (retrieved_future + residual_corrected)
    else:
        selected = residual_corrected
    pred = base + scale * (selected - base)
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    out = metrics(pred, y)
    sample_mse = ((pred - y) ** 2).mean(axis=(1, 2))
    sample_base_mse = ((base - y) ** 2).mean(axis=(1, 2))
    out.update(features)
    out["retrieval_error_rate"] = float(np.mean(sample_mse > sample_base_mse))
    out["gate_mean"] = float(scale)
    return out


def calibrate(
    x: np.ndarray,
    y: np.ndarray,
    base: np.ndarray,
    memories: dict[str, FoundationRetrievalMemory],
    device: torch.device,
) -> tuple[str, str, float, float]:
    candidates = ("future", "residual_delta", "average")
    scales = [round(i / 20.0, 2) for i in range(0, 21)]
    best = ("", "", 0.0, math.inf)
    for key_mode, memory in memories.items():
        for candidate in candidates:
            for scale in scales:
                score = evaluate_mixed(x, y, base, memory, candidate, scale, device)["mse"]
                if math.isfinite(score) and score < best[3]:
                    best = (key_mode, candidate, scale, score)
    if not best[0]:
        fallback = metrics(base, y)["mse"]
        best = ("raw", "future", 0.0, fallback)
    return best


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fields = [
        "dataset",
        "backbone",
        "model_id",
        "variant",
        "seq_len",
        "pred_len",
        "channels",
        "memory_windows",
        "val_windows",
        "test_windows",
        "mse",
        "mae",
        "kb_coverage",
        "topk_similarity_gap",
        "similarity_concentration",
        "retrieval_error_rate",
        "gate_mean",
        "key_mode",
        "candidate",
        "scale",
        "selector_val_mse",
        "inference_time_sec",
        "notes",
    ]
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen Chronos ReFAR diagnostic run.")
    parser.add_argument("--dataset-name", default="ETTh1")
    parser.add_argument("--csv-path", type=Path, default=Path("data/ETT/ETTh1.csv"))
    parser.add_argument("--channels", type=int, default=7)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--model-id", default="amazon/chronos-t5-tiny")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--series-batch-size", type=int, default=64)
    parser.add_argument("--max-memory-windows", type=int, default=256)
    parser.add_argument("--max-val-windows", type=int, default=64)
    parser.add_argument("--max-test-windows", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument("--coverage-threshold", type=float, default=0.45)
    parser.add_argument("--retrieval-alpha", type=float, default=0.5)
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/refar_foundation_chronos_smoke.csv"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    start = time.perf_counter()
    data = prepare_data(
        args.csv_path,
        args.channels,
        args.seq_len,
        args.pred_len,
        args.max_memory_windows,
        args.max_val_windows,
        args.max_test_windows,
    )
    forecaster = ChronosForecaster(
        args.model_id,
        args.pred_len,
        args.num_samples,
        args.series_batch_size,
        str(device),
    )

    print(
        f"running dataset={args.dataset_name} model={args.model_id} "
        f"memory={len(data.train_x)} val={len(data.val_x)} test={len(data.test_x)} device={device}"
    )
    memory_base = forecaster.predict(data.train_x)
    val_base = forecaster.predict(data.val_x)
    test_base = forecaster.predict(data.test_x)
    base_metrics = metrics(test_base, data.test_y)

    storage_dtype = torch.float16 if device.type == "cuda" else torch.float32
    memories = {
        key: FoundationRetrievalMemory.build(
            data.train_x,
            data.train_y,
            memory_base,
            key,
            args.top_k,
            args.temperature,
            args.coverage_threshold,
            device,
            storage_dtype,
        )
        for key in ("raw", "pdm_raw_hybrid")
    }

    raf_metrics = evaluate_mixed(
        data.test_x,
        data.test_y,
        test_base,
        memories["raw"],
        "future",
        args.retrieval_alpha,
        device,
    )
    key_mode, candidate, scale, selector_val_mse = calibrate(data.val_x, data.val_y, val_base, memories, device)
    refar_metrics = evaluate_mixed(
        data.test_x,
        data.test_y,
        test_base,
        memories[key_mode],
        candidate,
        scale,
        device,
    )

    elapsed = time.perf_counter() - start
    common = {
        "dataset": args.dataset_name,
        "backbone": "Chronos",
        "model_id": args.model_id,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "channels": data.test_y.shape[-1],
        "memory_windows": len(data.train_x),
        "val_windows": len(data.val_x),
        "test_windows": len(data.test_x),
        "inference_time_sec": elapsed,
        "notes": f"frozen_backbone; num_samples={args.num_samples}; series_batch_size={args.series_batch_size}",
    }
    rows = [
        {
            **common,
            "variant": "w_o_raf",
            "mse": base_metrics["mse"],
            "mae": base_metrics["mae"],
            "kb_coverage": "",
            "topk_similarity_gap": "",
            "similarity_concentration": "",
            "retrieval_error_rate": "",
            "gate_mean": "",
            "key_mode": "",
            "candidate": "",
            "scale": "",
            "selector_val_mse": "",
        },
        {
            **common,
            "variant": "raw_future_alpha_0_5",
            "mse": raf_metrics["mse"],
            "mae": raf_metrics["mae"],
            "kb_coverage": raf_metrics["coverage"],
            "topk_similarity_gap": raf_metrics["gap"],
            "similarity_concentration": raf_metrics["concentration"],
            "retrieval_error_rate": raf_metrics["retrieval_error_rate"],
            "gate_mean": raf_metrics["gate_mean"],
            "key_mode": "raw",
            "candidate": "future",
            "scale": args.retrieval_alpha,
            "selector_val_mse": "",
        },
        {
            **common,
            "variant": "validation_selected_key_candidate_scale",
            "mse": refar_metrics["mse"],
            "mae": refar_metrics["mae"],
            "kb_coverage": refar_metrics["coverage"],
            "topk_similarity_gap": refar_metrics["gap"],
            "similarity_concentration": refar_metrics["concentration"],
            "retrieval_error_rate": refar_metrics["retrieval_error_rate"],
            "gate_mean": refar_metrics["gate_mean"],
            "key_mode": key_mode,
            "candidate": candidate,
            "scale": scale,
            "selector_val_mse": selector_val_mse,
        },
    ]
    write_rows(args.output_csv, rows)
    print(
        f"{args.dataset_name}: base_mse={base_metrics['mse']:.6f} "
        f"raf_mse={raf_metrics['mse']:.6f} refar_mse={refar_metrics['mse']:.6f} "
        f"selector={key_mode}/{candidate}/scale={scale:.2f}/val={selector_val_mse:.6f} "
        f"elapsed={elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
