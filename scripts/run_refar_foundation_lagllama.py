"""Run Lag-Llama foundation-backbone ReFAR diagnostics."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_refar_foundation_chronos import (  # noqa: E402
    FoundationRetrievalMemory,
    calibrate,
    evaluate_mixed,
    metrics,
    prepare_data,
    write_rows,
)


class LagLlamaForecaster:
    def __init__(
        self,
        checkpoint_path: Path | None,
        pred_len: int,
        context_len: int,
        num_samples: int,
        batch_size: int,
        device: torch.device,
        use_rope_scaling: bool,
    ) -> None:
        from gluonts.dataset.common import ListDataset
        from huggingface_hub import hf_hub_download
        from lag_llama.gluon.estimator import LagLlamaEstimator

        self.ListDataset = ListDataset
        self.pred_len = pred_len
        self.num_samples = num_samples
        if checkpoint_path is None:
            checkpoint_path = Path(
                hf_hub_download("time-series-foundation-models/Lag-Llama", filename="lag-llama.ckpt")
            )
        self.checkpoint_path = checkpoint_path
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        estimator_args = ckpt["hyper_parameters"]["model_kwargs"]
        rope_scaling = None
        if use_rope_scaling:
            rope_scaling = {
                "type": "linear",
                "factor": max(1.0, (context_len + pred_len) / estimator_args["context_length"]),
            }
        estimator = LagLlamaEstimator(
            ckpt_path=str(checkpoint_path),
            prediction_length=pred_len,
            context_length=context_len,
            input_size=estimator_args["input_size"],
            n_layer=estimator_args["n_layer"],
            n_embd_per_head=estimator_args["n_embd_per_head"],
            n_head=estimator_args["n_head"],
            scaling=estimator_args["scaling"],
            time_feat=estimator_args["time_feat"],
            rope_scaling=rope_scaling,
            batch_size=batch_size,
            num_parallel_samples=num_samples,
            device=device,
        )
        torch_load_original = torch.load

        def torch_load_compat(*load_args, **load_kwargs):
            load_kwargs.setdefault("weights_only", False)
            return torch_load_original(*load_args, **load_kwargs)

        torch.load = torch_load_compat
        try:
            module = estimator.create_lightning_module()
        finally:
            torch.load = torch_load_original
        transformation = estimator.create_transformation()
        self.predictor = estimator.create_predictor(transformation, module)

    def predict(self, x: np.ndarray) -> np.ndarray:
        n, _seq_len, channels = x.shape
        records = []
        for row in range(n):
            for channel in range(channels):
                records.append(
                    {
                        "target": x[row, :, channel].astype(np.float32),
                        "start": pd.Period("2000-01-01 00:00:00", freq="H"),
                    }
                )
        dataset = self.ListDataset(records, freq="H")
        forecasts = list(self.predictor.predict(dataset))
        flat = []
        for forecast in forecasts:
            samples = forecast.samples
            flat.append(np.median(samples, axis=0).astype(np.float32))
        flat_arr = np.asarray(flat, dtype=np.float32)
        flat_arr = np.nan_to_num(flat_arr, nan=0.0, posinf=0.0, neginf=0.0)
        return flat_arr.reshape(n, channels, self.pred_len).transpose(0, 2, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen Lag-Llama ReFAR diagnostic run.")
    parser.add_argument("--dataset-name", default="ETTh1")
    parser.add_argument("--csv-path", type=Path, default=Path("data/ETT/ETTh1.csv"))
    parser.add_argument("--channels", type=int, default=7)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--context-len", type=int, default=96)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-memory-windows", type=int, default=64)
    parser.add_argument("--max-val-windows", type=int, default=16)
    parser.add_argument("--max-test-windows", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument("--coverage-threshold", type=float, default=0.45)
    parser.add_argument("--retrieval-alpha", type=float, default=0.5)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--no-rope-scaling", action="store_true")
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/refar_foundation_lagllama_smoke.csv"))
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
    forecaster = LagLlamaForecaster(
        args.checkpoint_path,
        args.pred_len,
        args.context_len,
        args.num_samples,
        args.batch_size,
        device,
        not args.no_rope_scaling,
    )
    print(
        f"running dataset={args.dataset_name} model=Lag-Llama "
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
        "backbone": "Lag-Llama",
        "model_id": "time-series-foundation-models/Lag-Llama",
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "channels": data.test_y.shape[-1],
        "memory_windows": len(data.train_x),
        "val_windows": len(data.val_x),
        "test_windows": len(data.test_x),
        "inference_time_sec": elapsed,
        "notes": f"frozen_backbone; context_len={args.context_len}; num_samples={args.num_samples}; batch_size={args.batch_size}",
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
