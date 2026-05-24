"""Self-contained DARMixer experiment runner.

This is a compact experimental harness for the DARMixer paper draft in this
workspace. It is not the official TimeMixer implementation. The goal is to make
the paper idea executable while the original TimeMixer/RAF-TimeMixer repository
and public datasets are not present locally.

Implemented variants:
- TimeMixerLite: multiscale decomposition + MLP future mixer baseline.
- RAF-TimeMixerLite: raw-window retrieval with fixed residual fusion.
- DARMixer: PDM-style multiscale descriptors, dimension-aware cosine retrieval,
  and a deterministic reliability gate.
- DARMixerLearnedGate: same retrieval path with a trainable reliability gate.
- validation_select: validation-calibrated choice between absolute retrieved
  futures and residual-delta corrections when both candidates are stored.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


CSV_FIELDS = [
    "phase",
    "dataset",
    "variables",
    "seq_len",
    "pred_len",
    "model",
    "variant",
    "seed",
    "mse",
    "mae",
    "kb_coverage",
    "topk_similarity_gap",
    "similarity_concentration",
    "retrieval_error_rate",
    "gate_mean",
    "train_time_sec",
    "inference_time_ms",
    "gpu_memory_mb",
    "status",
    "notes",
]


MODEL_NAMES = {
    "timemixer": ("TimeMixerLite", "baseline"),
    "raf": ("RAF-TimeMixerLite", "naive_raw_retrieval"),
    "darmixer": ("DARMixer", "deterministic_gate_pdm_combined"),
    "darmixer_learned": ("DARMixer", "learned_gate_pdm_combined"),
}


@dataclass(frozen=True)
class RunConfig:
    dataset_name: str
    synthetic_profile: str
    csv_path: Path | None
    model: str
    seq_len: int
    pred_len: int
    channels: int
    length: int
    seed: int
    batch_size: int
    epochs: int
    hidden_dim: int
    lr: float
    weight_decay: float
    dropout: float
    retrieval_top_k: int
    retrieval_temperature: float
    retrieval_alpha: float
    retrieval_key: str
    retrieval_value: str
    coverage_threshold: float
    gate_regularization: float
    calibrate_gate: bool
    base_loss_weight: float
    fusion_mode: str
    gate_supervision_weight: float
    gate_supervision_margin: float
    allow_highdim_candidates: bool
    memory_max: int
    retrieval_memory_dtype: str
    device: str
    output_csv: Path
    notes: str = ""
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0


class WindowDataset(Dataset):
    def __init__(self, windows_x: np.ndarray, windows_y: np.ndarray, start_index: int = 0) -> None:
        self.windows_x = torch.from_numpy(windows_x.astype(np.float32, copy=False))
        self.windows_y = torch.from_numpy(windows_y.astype(np.float32, copy=False))
        self.indices = torch.arange(start_index, start_index + len(windows_x), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.windows_x)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.windows_x[idx], self.windows_y[idx], self.indices[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but torch.cuda.is_available() is false. Falling back to CPU.")
        requested = "cpu"
    return torch.device(requested)


def resolve_memory_dtype(name: str, device: torch.device) -> torch.dtype:
    if name in {"float16", "fp16", "half"}:
        if device.type != "cuda":
            print("float16 retrieval memory was requested without CUDA. Falling back to float32.")
            return torch.float32
        return torch.float16
    if name in {"float32", "fp32", "single"}:
        return torch.float32
    raise ValueError(f"Unsupported retrieval memory dtype: {name}")


def moving_average(x: torch.Tensor, kernel: int) -> torch.Tensor:
    if kernel <= 1:
        return x
    left = kernel // 2
    right = kernel - 1 - left
    y = x.transpose(1, 2)
    y = F.pad(y, (left, right), mode="replicate")
    y = F.avg_pool1d(y, kernel_size=kernel, stride=1)
    return y.transpose(1, 2)


def channel_standardize(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False)
    return (x - mean) / (std + eps)


def build_descriptor(
    x: torch.Tensor,
    key_mode: str,
    scales: Iterable[int] = (3, 7, 15),
    bins: int = 4,
) -> torch.Tensor:
    """Build retrieval keys from raw windows or PDM-style descriptors."""
    x = channel_standardize(x)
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
        for component in (trend, seasonal):
            pooled = F.adaptive_avg_pool1d(component.transpose(1, 2), bins)
            energy = F.adaptive_avg_pool1d(component.abs().transpose(1, 2), bins)
            parts.append(pooled.reshape(x.shape[0], -1))
            parts.append(energy.reshape(x.shape[0], -1))
    return F.normalize(torch.cat(parts, dim=1), p=2, dim=1)


class RetrievalMemory:
    def __init__(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        memory_indices: np.ndarray,
        top_k: int,
        temperature: float,
        coverage_threshold: float,
        channels: int,
        seq_len: int,
        pred_len: int,
        key_mode: str,
    ) -> None:
        self.keys = keys
        self.values = values
        self.memory_indices = memory_indices.astype(np.int64, copy=False)
        self.index_to_pos = {int(idx): pos for pos, idx in enumerate(self.memory_indices.tolist())}
        self.top_k = top_k
        self.temperature = temperature
        self.coverage_threshold = coverage_threshold
        self.channels = channels
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.key_mode = key_mode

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
        batch_size: int = 512,
        storage_dtype: torch.dtype = torch.float32,
    ) -> "RetrievalMemory":
        n = len(windows_x)
        if memory_max > 0 and n > memory_max:
            selected = np.linspace(0, n - 1, memory_max).round().astype(np.int64)
        else:
            selected = np.arange(n, dtype=np.int64)

        x_mem_np = windows_x[selected]
        y_mem_np = windows_y[selected]
        if value_mode == "residual_delta":
            y_value_np = y_mem_np - np.repeat(x_mem_np[:, -1:, :], y_mem_np.shape[1], axis=1)
        elif value_mode == "dual_future_delta":
            y_delta_np = y_mem_np - np.repeat(x_mem_np[:, -1:, :], y_mem_np.shape[1], axis=1)
            y_value_np = np.stack([y_mem_np, y_delta_np], axis=-1)
        else:
            y_value_np = y_mem_np
        key_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(x_mem_np), batch_size):
                stop = start + batch_size
                x_batch = torch.as_tensor(x_mem_np[start:stop], dtype=torch.float32, device=device)
                key_chunks.append(build_descriptor(x_batch, key_mode).detach().to(storage_dtype))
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
        )

    def _mask_excluded(self, sim: torch.Tensor, exclude_indices: torch.Tensor | None) -> None:
        if exclude_indices is None:
            return
        exclude_cpu = exclude_indices.detach().cpu().tolist()
        for row, idx in enumerate(exclude_cpu):
            pos = self.index_to_pos.get(int(idx))
            if pos is not None and self.keys.shape[0] > 1:
                sim[row, pos] = -torch.inf

    def retrieve(
        self,
        x: torch.Tensor,
        exclude_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        query = build_descriptor(x, self.key_mode).to(self.keys.dtype)
        sim = query @ self.keys.T
        self._mask_excluded(sim, exclude_indices)

        k = min(self.top_k, self.keys.shape[0])
        if k < 1:
            raise ValueError("Retrieval memory is empty.")

        top_vals, top_idx = torch.topk(sim, k=k, dim=1)
        safe_temp = max(self.temperature, 1e-4)
        top_vals_float = top_vals.float()
        weights = torch.softmax(top_vals_float / safe_temp, dim=1)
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

        features = {
            "top1": top1,
            "gap": gap,
            "topk_mean": topk_mean,
            "topk_var": topk_var,
            "coverage": coverage,
            "concentration": concentration,
        }
        return retrieved, features


class TimeMixerLite(nn.Module):
    """Small multiscale decomposition/FMM baseline inspired by TimeMixer."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channels: int,
        hidden_dim: int,
        dropout: float,
        scales: Iterable[int] = (3, 7, 15),
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.scales = tuple(scales)
        input_dim = seq_len * channels * 2
        self.scale_projectors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in self.scales
            ]
        )
        self.fmm = nn.Sequential(
            nn.Linear(hidden_dim * len(self.scales), hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pred_len * channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = channel_standardize(x)
        features: list[torch.Tensor] = []
        for projector, kernel in zip(self.scale_projectors, self.scales):
            trend = moving_average(x_norm, kernel)
            seasonal = x_norm - trend
            pdm = torch.cat([trend, seasonal], dim=2).reshape(x.shape[0], -1)
            features.append(projector(pdm))
        mixed = torch.cat(features, dim=1)
        return self.fmm(mixed).reshape(x.shape[0], self.pred_len, self.channels)


class ReliabilityGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(7),
            nn.Linear(7, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.net[-1].bias, -1.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features))


class LateFusionHead(nn.Module):
    """Learn a late fusion gate from base and retrieved future forecasts."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.constant_(self.net[-1].bias, -1.0)

    def forward(self, base: torch.Tensor, retrieved: torch.Tensor, prior_gate: torch.Tensor) -> torch.Tensor:
        residual = retrieved - base
        gate_feature = prior_gate.expand_as(base)
        fusion_features = torch.stack([base, retrieved, residual, gate_feature], dim=-1)
        return torch.sigmoid(self.net(fusion_features)).squeeze(-1)


class DualCandidateFusionHead(nn.Module):
    """Mix base, absolute retrieval, and residual-delta correction candidates."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 24),
            nn.GELU(),
            nn.Linear(24, 3),
        )
        with torch.no_grad():
            self.net[-1].bias[:] = torch.tensor([1.0, -0.5, -0.5])

    def forward(
        self,
        base: torch.Tensor,
        retrieved_future: torch.Tensor,
        residual_corrected: torch.Tensor,
        prior_gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate_feature = prior_gate.expand_as(base)
        features = torch.stack(
            [
                base,
                retrieved_future,
                residual_corrected,
                retrieved_future - base,
                residual_corrected - base,
                gate_feature,
            ],
            dim=-1,
        )
        weights = torch.softmax(self.net(features), dim=-1)
        forecast = (
            weights[..., 0] * base
            + weights[..., 1] * retrieved_future
            + weights[..., 2] * residual_corrected
        )
        retrieval_weight = weights[..., 1] + weights[..., 2]
        return forecast, retrieval_weight


class ForecastSystem(nn.Module):
    def __init__(self, cfg: RunConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = TimeMixerLite(
            seq_len=cfg.seq_len,
            pred_len=cfg.pred_len,
            channels=cfg.channels,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        )
        self.gate = ReliabilityGate() if cfg.model == "darmixer_learned" else None
        self.late_fusion = LateFusionHead() if cfg.fusion_mode == "learned_late" and cfg.model != "timemixer" else None
        self.dual_fusion = (
            DualCandidateFusionHead()
            if cfg.retrieval_value == "dual_future_delta"
            and cfg.fusion_mode != "validation_select"
            and cfg.model != "timemixer"
            else None
        )
        self.gate_scale = 1.0
        self.validation_candidate = "residual_delta"

    def deterministic_gate(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        concentration_penalty = torch.relu(1.0 - features["concentration"])
        log_channels = math.log(max(self.cfg.channels, 1))
        logit = (
            8.0 * features["gap"]
            + 2.0 * features["topk_mean"]
            + 2.5 * features["coverage"]
            - 1.2 * concentration_penalty
            - 0.18 * log_channels
            - 1.0
        )
        return torch.sigmoid(logit).view(-1, 1, 1)

    def learned_gate(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        assert self.gate is not None
        batch = features["gap"].shape[0]
        log_channels = torch.full_like(features["gap"], math.log(max(self.cfg.channels, 1)))
        horizon_ratio = torch.full_like(features["gap"], self.cfg.pred_len / max(self.cfg.seq_len, 1))
        feature_tensor = torch.stack(
            [
                features["gap"],
                features["topk_mean"],
                features["topk_var"],
                features["coverage"],
                features["concentration"],
                log_channels,
                horizon_ratio,
            ],
            dim=1,
        )
        return self.gate(feature_tensor).reshape(batch, 1, 1)

    def forward(
        self,
        x: torch.Tensor,
        memory: RetrievalMemory | None = None,
        exclude_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        base = self.backbone(x)
        if self.cfg.model == "timemixer":
            return base, base, {}
        if memory is None:
            raise ValueError("Retrieval model requires a RetrievalMemory.")

        retrieved_value, features = memory.retrieve(x, exclude_indices=exclude_indices)
        retrieved_future = retrieved_value
        residual_corrected = None
        if self.cfg.retrieval_value == "residual_delta":
            retrieved = base + retrieved_value
        elif self.cfg.retrieval_value == "dual_future_delta":
            retrieved_future = retrieved_value[..., 0]
            residual_corrected = base + retrieved_value[..., 1]
            if self.cfg.fusion_mode == "validation_select":
                if self.validation_candidate == "future":
                    retrieved = retrieved_future
                elif self.validation_candidate == "average":
                    retrieved = 0.5 * (retrieved_future + residual_corrected)
                else:
                    retrieved = residual_corrected
            else:
                retrieved = retrieved_future
        else:
            retrieved = retrieved_value
        if self.cfg.model == "raf":
            gate = torch.full((x.shape[0], 1, 1), self.cfg.retrieval_alpha, device=x.device)
        elif self.cfg.model == "darmixer":
            gate = self.deterministic_gate(features)
        elif self.cfg.model == "darmixer_learned":
            gate = self.learned_gate(features)
        else:
            raise ValueError(f"Unknown model: {self.cfg.model}")

        prior_gate = gate
        if self.dual_fusion is not None and residual_corrected is not None:
            forecast, raw_gate = self.dual_fusion(base, retrieved_future, residual_corrected, prior_gate)
            gate = torch.clamp(raw_gate * self.gate_scale, min=0.0, max=1.0)
            forecast = (1.0 - gate) * base + gate * forecast
            features = dict(features)
            features["retrieved_forecast"] = forecast
            features["raw_gate_tensor"] = raw_gate
            features["prior_gate"] = prior_gate.reshape(-1)
            features["raw_gate"] = raw_gate.reshape(-1)
            features["gate"] = gate.reshape(-1)
            return forecast, base, features
        if self.late_fusion is not None:
            gate = self.late_fusion(base, retrieved, prior_gate)
        raw_gate = gate
        gate = torch.clamp(gate * self.gate_scale, min=0.0, max=1.0)
        forecast = (1.0 - gate) * base + gate * retrieved
        features = dict(features)
        features["retrieved_forecast"] = retrieved
        features["raw_gate_tensor"] = raw_gate
        features["prior_gate"] = prior_gate.reshape(-1)
        features["raw_gate"] = raw_gate.reshape(-1)
        features["gate"] = gate.reshape(-1)
        return forecast, base, features


def generate_synthetic_series(profile: str, length: int, channels: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32)
    series = np.zeros((length, channels), dtype=np.float32)
    common_daily = np.sin(2.0 * np.pi * t / 24.0)
    common_weekly = np.cos(2.0 * np.pi * t / 168.0)

    if profile == "ett_regular":
        for channel in range(channels):
            phase = rng.uniform(0, 2 * np.pi)
            amp = 0.7 + 0.06 * channel
            trend = 0.0005 * (channel + 1) * t
            repeated = amp * np.sin(2.0 * np.pi * t / 24.0 + phase)
            slow = 0.35 * np.cos(2.0 * np.pi * t / 168.0 + phase / 2.0)
            noise = rng.normal(0.0, 0.05, size=length)
            series[:, channel] = repeated + slow + trend + noise
    elif profile == "weather_irregular":
        regime = np.where((t // 180) % 2 == 0, 1.0, -0.6)
        shocks = rng.normal(0.0, 0.03, size=length).cumsum()
        for channel in range(channels):
            phase = rng.uniform(0, 2 * np.pi)
            freq_jitter = 20.0 + (channel % 5) * 3.5
            local = np.sin(2.0 * np.pi * t / freq_jitter + phase)
            cross = 0.35 * common_daily + 0.25 * common_weekly
            nonlinear = 0.2 * np.tanh(common_daily * (channel % 4 + 1))
            noise = rng.normal(0.0, 0.22 + 0.01 * (channel % 3), size=length)
            series[:, channel] = cross + 0.45 * local + nonlinear + 0.22 * regime + shocks + noise
    elif profile == "traffic_highdim":
        groups = max(1, channels // 32)
        group_pattern = [np.sin(2.0 * np.pi * t / (24.0 + g)) for g in range(groups)]
        for channel in range(channels):
            group = min(channel // 32, groups - 1)
            phase = rng.uniform(0, 2 * np.pi)
            local = 0.4 * np.sin(2.0 * np.pi * t / 12.0 + phase)
            noise = rng.normal(0.0, 0.12, size=length)
            series[:, channel] = 0.6 * group_pattern[group] + 0.25 * common_weekly + local + noise
    else:
        raise ValueError(f"Unknown synthetic profile: {profile}")

    return series.astype(np.float32)


def load_csv_series(path: Path, channels: int | None = None) -> np.ndarray:
    if path.suffix.lower() == ".npz":
        loaded = np.load(path)
        if "data" in loaded.files:
            series = loaded["data"]
        elif len(loaded.files) == 1:
            series = loaded[loaded.files[0]]
        else:
            raise ValueError(f"Cannot infer time-series array key from {path}: {loaded.files}")
        if series.ndim == 3:
            # PEMS NPZ files are time x sensor x feature; feature 0 is the traffic-flow series.
            series = series[:, :, 0]
        elif series.ndim != 2:
            raise ValueError(f"Expected a 2D or 3D time-series array in {path}, got shape {series.shape}")
        if channels is not None and channels > 0:
            series = series[:, :channels]
        return np.asarray(series, dtype=np.float32)

    import pandas as pd

    frame = pd.read_csv(path)
    numeric = frame.select_dtypes(include=["number"])
    if numeric.empty:
        raise ValueError(f"No numeric columns found in {path}")
    if channels is not None and channels > 0:
        numeric = numeric.iloc[:, :channels]
    return numeric.to_numpy(dtype=np.float32)


def make_windows(series: np.ndarray, seq_len: int, pred_len: int) -> tuple[np.ndarray, np.ndarray]:
    total = len(series) - seq_len - pred_len + 1
    if total <= 0:
        raise ValueError(
            f"Series length {len(series)} is too short for seq_len={seq_len} and pred_len={pred_len}."
        )
    xs = np.empty((total, seq_len, series.shape[1]), dtype=np.float32)
    ys = np.empty((total, pred_len, series.shape[1]), dtype=np.float32)
    for i in range(total):
        xs[i] = series[i : i + seq_len]
        ys[i] = series[i + seq_len : i + seq_len + pred_len]
    return xs, ys


def prepare_data(cfg: RunConfig) -> tuple[WindowDataset, WindowDataset, WindowDataset, np.ndarray, np.ndarray]:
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

    train_x, train_y = make_windows(train_norm, cfg.seq_len, cfg.pred_len)
    val_x, val_y = make_windows(val_norm, cfg.seq_len, cfg.pred_len)
    test_x, test_y = make_windows(test_norm, cfg.seq_len, cfg.pred_len)
    return (
        WindowDataset(train_x, train_y, start_index=0),
        WindowDataset(val_x, val_y, start_index=len(train_x)),
        WindowDataset(test_x, test_y, start_index=len(train_x) + len(val_x)),
        train_x,
        train_y,
    )


def aggregate_feature(target: dict[str, float], features: dict[str, torch.Tensor], prefix: str = "") -> None:
    for name in ("coverage", "gap", "concentration", "prior_gate", "raw_gate", "gate"):
        if name in features:
            key = prefix + name
            value = features[name].detach().mean().item()
            target[key] = target.get(key, 0.0) + value


def retrieval_gate_supervision_loss(
    base: torch.Tensor,
    y: torch.Tensor,
    features: dict[str, torch.Tensor],
    margin: float,
) -> torch.Tensor:
    retrieved = features.get("retrieved_forecast")
    gate_tensor = features.get("raw_gate_tensor")
    if retrieved is None or gate_tensor is None:
        return base.new_tensor(0.0)

    with torch.no_grad():
        base_mse = ((base - y) ** 2).mean(dim=(1, 2))
        retrieved_mse = ((retrieved - y) ** 2).mean(dim=(1, 2))
        target = (retrieved_mse + margin < base_mse).float()

    gate_sample = gate_tensor.reshape(gate_tensor.shape[0], -1).mean(dim=1).clamp(1e-4, 1.0 - 1e-4)
    return F.binary_cross_entropy(gate_sample, target)


@torch.no_grad()
def calibrate_gate_scale(
    model: ForecastSystem,
    loader: DataLoader,
    device: torch.device,
    memory: RetrievalMemory | None,
) -> tuple[float, float]:
    if memory is None or model.cfg.model == "timemixer":
        return 1.0, math.nan

    model.eval()
    old_scale = model.gate_scale
    model.gate_scale = 1.0
    candidates = [round(i / 20.0, 2) for i in range(0, 21)]

    if model.cfg.fusion_mode == "validation_select" and model.cfg.retrieval_value == "dual_future_delta":
        old_candidate = model.validation_candidate
        candidate_names = ("future", "residual_delta", "average")
        if model.cfg.channels >= 16 and not model.cfg.allow_highdim_candidates:
            candidate_names = ("residual_delta",)
        totals = {(candidate, scale): 0.0 for candidate in candidate_names for scale in candidates}
        total_count = 0

        for candidate in candidate_names:
            model.validation_candidate = candidate
            for x, y, _idx in loader:
                x = x.to(device)
                y = y.to(device)
                pred_full, base, _features = model(x, memory=memory)
                delta = pred_full - base
                for scale in candidates:
                    pred = base + scale * delta
                    totals[(candidate, scale)] += ((pred - y) ** 2).mean(dim=(1, 2)).sum().item()
                if candidate == candidate_names[0]:
                    total_count += x.shape[0]

        best_candidate, best_scale = min(
            totals,
            key=lambda key: totals[key] / max(total_count, 1),
        )
        best_mse = totals[(best_candidate, best_scale)] / max(total_count, 1)
        model.gate_scale = old_scale
        model.validation_candidate = best_candidate if total_count else old_candidate
        return best_scale, best_mse

    totals = {scale: 0.0 for scale in candidates}
    total_count = 0

    for x, y, _idx in loader:
        x = x.to(device)
        y = y.to(device)
        pred_full, base, _features = model(x, memory=memory)
        delta = pred_full - base
        for scale in candidates:
            pred = base + scale * delta
            totals[scale] += ((pred - y) ** 2).mean(dim=(1, 2)).sum().item()
        total_count += x.shape[0]

    model.gate_scale = old_scale
    best_scale = min(candidates, key=lambda scale: totals[scale] / max(total_count, 1))
    best_mse = totals[best_scale] / max(total_count, 1)
    return best_scale, best_mse


@torch.no_grad()
def evaluate(
    model: ForecastSystem,
    loader: DataLoader,
    device: torch.device,
    memory: RetrievalMemory | None,
) -> dict[str, float]:
    model.eval()
    total_count = 0
    total_mse = 0.0
    total_mae = 0.0
    total_base_mse = 0.0
    total_retrieval_worse = 0.0
    feature_sums: dict[str, float] = {}
    batch_count = 0
    start = time.perf_counter()
    for x, y, _idx in loader:
        x = x.to(device)
        y = y.to(device)
        pred, base, features = model(x, memory=memory)
        sample_mse = ((pred - y) ** 2).mean(dim=(1, 2))
        sample_base_mse = ((base - y) ** 2).mean(dim=(1, 2))
        total_mse += sample_mse.sum().item()
        total_base_mse += sample_base_mse.sum().item()
        total_mae += (pred - y).abs().mean(dim=(1, 2)).sum().item()
        total_retrieval_worse += (sample_mse > sample_base_mse).float().sum().item()
        total_count += x.shape[0]
        aggregate_feature(feature_sums, features)
        batch_count += 1
    elapsed = time.perf_counter() - start
    metrics = {
        "mse": total_mse / total_count,
        "mae": total_mae / total_count,
        "base_mse": total_base_mse / total_count,
        "retrieval_error_rate": total_retrieval_worse / total_count,
        "inference_time_ms": 1000.0 * elapsed / max(total_count, 1),
    }
    if batch_count:
        for key, value in feature_sums.items():
            metrics[key] = value / batch_count
    return metrics


def train_and_evaluate(cfg: RunConfig) -> dict[str, float | str | int]:
    set_seed(cfg.seed)
    device = choose_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_ds, val_ds, test_ds, train_x, train_y = prepare_data(cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    eval_batch_size = min(cfg.batch_size, 32) if cfg.channels >= 256 else cfg.batch_size
    if eval_batch_size != cfg.batch_size:
        print(
            f"using_eval_batch_size={eval_batch_size} for dataset={cfg.dataset_name} "
            f"channels={cfg.channels}"
        )
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, drop_last=False)

    model = ForecastSystem(cfg).to(device)
    memory = None
    if cfg.model != "timemixer":
        key_mode = "raw" if cfg.model == "raf" else cfg.retrieval_key
        memory_dtype = resolve_memory_dtype(cfg.retrieval_memory_dtype, device)
        memory = RetrievalMemory.build(
            windows_x=train_x,
            windows_y=train_y,
            device=device,
            top_k=cfg.retrieval_top_k,
            temperature=cfg.retrieval_temperature,
            coverage_threshold=cfg.coverage_threshold,
            memory_max=cfg.memory_max,
            key_mode=key_mode,
            value_mode=cfg.retrieval_value,
            storage_dtype=memory_dtype,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    start = time.perf_counter()
    best_val = math.inf
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_epoch = cfg.epochs
    early_stopped = False
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for x, y, idx in train_loader:
            x = x.to(device)
            y = y.to(device)
            idx = idx.to(device)
            exclude = idx if cfg.model != "timemixer" else None
            pred, base, features = model(x, memory=memory, exclude_indices=exclude)
            loss = F.mse_loss(pred, y)
            if cfg.model != "timemixer" and cfg.base_loss_weight > 0:
                loss = loss + cfg.base_loss_weight * F.mse_loss(base, y)
            if cfg.model != "timemixer" and cfg.gate_supervision_weight > 0:
                gate_loss = retrieval_gate_supervision_loss(
                    base=base,
                    y=y,
                    features=features,
                    margin=cfg.gate_supervision_margin,
                )
                loss = loss + cfg.gate_supervision_weight * gate_loss
            if cfg.model == "darmixer_learned" and "gate" in features:
                loss = loss + cfg.gate_regularization * features["gate"].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_metrics = evaluate(model, val_loader, device, memory)
        improved = val_metrics["mse"] < best_val - cfg.early_stopping_min_delta
        if improved:
            best_val = float(val_metrics["mse"])
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
        print(
            f"epoch={epoch:03d} model={cfg.model} dataset={cfg.dataset_name} "
            f"val_mse={val_metrics['mse']:.5f} val_mae={val_metrics['mae']:.5f} "
            f"best_epoch={best_epoch:03d} wait={epochs_without_improvement}"
        )
        if cfg.early_stopping_patience > 0 and epochs_without_improvement >= cfg.early_stopping_patience:
            stopped_epoch = epoch
            early_stopped = True
            print(
                f"early_stop model={cfg.model} dataset={cfg.dataset_name} "
                f"best_epoch={best_epoch:03d} best_val_mse={best_val:.6f} "
                f"stopped_epoch={stopped_epoch:03d} patience={cfg.early_stopping_patience} "
                f"min_delta={cfg.early_stopping_min_delta:g}"
            )
            break

    train_time_sec = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    gate_calibration_note = ""
    if cfg.calibrate_gate and cfg.model != "timemixer":
        best_scale, best_mse = calibrate_gate_scale(model, val_loader, device, memory)
        model.gate_scale = best_scale
        candidate_note = ""
        if cfg.fusion_mode == "validation_select" and cfg.retrieval_value == "dual_future_delta":
            candidate_note = f"; validation_candidate={model.validation_candidate}"
        gate_calibration_note = (
            f"; gate_scale={best_scale:.2f}{candidate_note}; "
            f"gate_calibration_val_mse={best_mse:.6f}"
        )
        print(
            f"calibrated_gate model={cfg.model} dataset={cfg.dataset_name} "
            f"scale={best_scale:.2f}{candidate_note} val_mse={best_mse:.5f}"
        )

    test_metrics = evaluate(model, test_loader, device, memory)
    gpu_memory_mb = 0.0
    if device.type == "cuda":
        gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)

    model_name, variant = MODEL_NAMES[cfg.model]
    if cfg.fusion_mode == "learned_late" and cfg.model != "timemixer":
        variant = f"{variant}_learned_late_fusion"
    elif cfg.fusion_mode == "validation_select" and cfg.model != "timemixer":
        variant = f"{variant}_validation_select"
    return {
        "phase": "synthetic_phase1" if cfg.csv_path is None else "csv_experiment",
        "dataset": cfg.dataset_name,
        "variables": cfg.channels,
        "seq_len": cfg.seq_len,
        "pred_len": cfg.pred_len,
        "model": model_name,
        "variant": variant,
        "seed": cfg.seed,
        "mse": test_metrics["mse"],
        "mae": test_metrics["mae"],
        "kb_coverage": test_metrics.get("coverage", ""),
        "topk_similarity_gap": test_metrics.get("gap", ""),
        "similarity_concentration": test_metrics.get("concentration", ""),
        "retrieval_error_rate": "" if cfg.model == "timemixer" else test_metrics["retrieval_error_rate"],
        "gate_mean": test_metrics.get("gate", ""),
        "train_time_sec": train_time_sec,
        "inference_time_ms": test_metrics["inference_time_ms"],
        "gpu_memory_mb": gpu_memory_mb,
        "status": "completed",
        "notes": (
            f"device={device}; torch={torch.__version__}; fusion_mode={cfg.fusion_mode}"
            f"; retrieval_key={cfg.retrieval_key}; retrieval_value={cfg.retrieval_value}"
            f"; max_epochs={cfg.epochs}; patience={cfg.early_stopping_patience}"
            f"; min_delta={cfg.early_stopping_min_delta:g}; stopped_epoch={stopped_epoch}"
            f"; best_epoch={best_epoch}; best_val_mse={best_val:.6f}; early_stopped={early_stopped}"
            f"{gate_calibration_note}; {cfg.notes}"
        ).strip(),
    }


def format_csv_value(value: float | str | int) -> str | int:
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def append_results(path: Path, rows: list[dict[str, float | str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: format_csv_value(row.get(field, "")) for field in CSV_FIELDS})


def suite_configs(args: argparse.Namespace) -> list[RunConfig]:
    output = Path(args.output_csv)
    base = {
        "csv_path": None,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "length": args.length,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "hidden_dim": args.hidden_dim,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "retrieval_top_k": args.retrieval_top_k,
        "retrieval_temperature": args.retrieval_temperature,
        "retrieval_alpha": args.retrieval_alpha,
        "retrieval_key": args.retrieval_key,
        "retrieval_value": args.retrieval_value,
        "coverage_threshold": args.coverage_threshold,
        "gate_regularization": args.gate_regularization,
        "calibrate_gate": args.calibrate_gate,
        "base_loss_weight": args.base_loss_weight,
        "fusion_mode": args.fusion_mode,
        "gate_supervision_weight": args.gate_supervision_weight,
        "gate_supervision_margin": args.gate_supervision_margin,
        "allow_highdim_candidates": args.allow_highdim_candidates,
        "memory_max": args.memory_max,
        "retrieval_memory_dtype": args.retrieval_memory_dtype,
        "device": args.device,
        "output_csv": output,
        "notes": args.notes,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
    }
    if args.suite == "synthetic_phase1":
        configs: list[RunConfig] = []
        for dataset_name, profile, channels in (
            ("ETTh1Synthetic", "ett_regular", 7),
            ("WeatherSynthetic", "weather_irregular", 21),
        ):
            for model in args.models:
                configs.append(
                    RunConfig(
                        dataset_name=dataset_name,
                        synthetic_profile=profile,
                        channels=channels,
                        model=model,
                        **base,
                    )
                )
        return configs

    csv_path = Path(args.csv_path) if args.csv_path else None
    channels = args.channels
    if csv_path is None and channels <= 0:
        if args.synthetic_profile == "weather_irregular":
            channels = 21
        elif args.synthetic_profile == "traffic_highdim":
            channels = 128
        else:
            channels = 7
    return [
        RunConfig(
            dataset_name=args.dataset_name,
            synthetic_profile=args.synthetic_profile,
            csv_path=csv_path,
            model=args.model,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            channels=channels,
            length=args.length,
            seed=args.seed,
            batch_size=args.batch_size,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            retrieval_top_k=args.retrieval_top_k,
            retrieval_temperature=args.retrieval_temperature,
            retrieval_alpha=args.retrieval_alpha,
            retrieval_key=args.retrieval_key,
            retrieval_value=args.retrieval_value,
            coverage_threshold=args.coverage_threshold,
            gate_regularization=args.gate_regularization,
            calibrate_gate=args.calibrate_gate,
            base_loss_weight=args.base_loss_weight,
            fusion_mode=args.fusion_mode,
            gate_supervision_weight=args.gate_supervision_weight,
            gate_supervision_margin=args.gate_supervision_margin,
            allow_highdim_candidates=args.allow_highdim_candidates,
            memory_max=args.memory_max,
            retrieval_memory_dtype=args.retrieval_memory_dtype,
            device=args.device,
            output_csv=output,
            notes=args.notes,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
        )
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a self-contained DARMixer experiment.")
    parser.add_argument("--suite", choices=["none", "synthetic_phase1"], default="none")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_NAMES),
        default=["timemixer", "raf", "darmixer", "darmixer_learned"],
        help="Models to run when --suite synthetic_phase1 is used.",
    )
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), default="darmixer")
    parser.add_argument("--dataset-name", default="ETTh1Synthetic")
    parser.add_argument("--synthetic-profile", choices=["ett_regular", "weather_irregular", "traffic_highdim"], default="ett_regular")
    parser.add_argument("--csv-path", default="")
    parser.add_argument("--channels", type=int, default=7)
    parser.add_argument("--length", type=int, default=1400)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many epochs without validation-MSE improvement. 0 disables early stopping.",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Minimum validation-MSE improvement required to reset early-stopping patience.",
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--retrieval-temperature", type=float, default=0.08)
    parser.add_argument("--retrieval-alpha", type=float, default=0.5)
    parser.add_argument(
        "--retrieval-key",
        choices=["raw", "pdm_combined", "pdm_raw_hybrid"],
        default="pdm_combined",
        help="Retrieval descriptor used by DARMixer variants.",
    )
    parser.add_argument(
        "--retrieval-value",
        choices=["future", "residual_delta", "dual_future_delta"],
        default="future",
        help="Whether memory values store absolute futures or future deltas from the memory context endpoint.",
    )
    parser.add_argument("--coverage-threshold", type=float, default=0.45)
    parser.add_argument("--gate-regularization", type=float, default=0.001)
    parser.add_argument(
        "--calibrate-gate",
        action="store_true",
        help="Select a scalar retrieval-gate scale on the validation split before test evaluation.",
    )
    parser.add_argument(
        "--base-loss-weight",
        type=float,
        default=0.0,
        help="Auxiliary MSE weight on the backbone forecast for retrieval models.",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=["residual", "learned_late", "validation_select"],
        default="residual",
        help="How retrieval evidence is fused into the final forecast.",
    )
    parser.add_argument(
        "--gate-supervision-weight",
        type=float,
        default=0.0,
        help="Auxiliary BCE weight for pseudo-labeling whether retrieval beats the base forecast.",
    )
    parser.add_argument(
        "--gate-supervision-margin",
        type=float,
        default=0.0,
        help="Required MSE margin before a retrieved future is labeled useful.",
    )
    parser.add_argument(
        "--allow-highdim-candidates",
        action="store_true",
        help="Let validation_select test future, residual-delta, and average candidates even when channels >= 16.",
    )
    parser.add_argument("--memory-max", type=int, default=2048)
    parser.add_argument(
        "--retrieval-memory-dtype",
        choices=["float32", "float16"],
        default="float32",
        help="Storage dtype for retrieval memory keys and values.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-csv", default="outputs/darmixer_self_contained_results.csv")
    parser.add_argument("--notes", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, float | str | int]] = []
    for cfg in suite_configs(args):
        print(
            f"\nRunning {cfg.model} on {cfg.dataset_name} "
            f"(seq={cfg.seq_len}, pred={cfg.pred_len}, channels={cfg.channels})"
        )
        rows.append(train_and_evaluate(cfg))
    append_results(Path(args.output_csv), rows)
    print(f"\nWrote {len(rows)} result row(s) to {Path(args.output_csv).resolve()}")
    for row in rows:
        print(
            f"{row['dataset']} | {row['model']} | MSE={float(row['mse']):.5f} "
            f"MAE={float(row['mae']):.5f} gate={row['gate_mean']}"
        )


if __name__ == "__main__":
    main()
