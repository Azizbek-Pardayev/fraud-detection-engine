"""ONNX export and single-row latency benchmark for LightGBM serving speedup."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np


@dataclass(frozen=True)
class OnnxBenchmarkResult:
    """Latency and numerical parity comparison between LightGBM and ONNX Runtime."""

    lgbm_p50_ms: float
    lgbm_p95_ms: float
    onnx_p50_ms: float
    onnx_p95_ms: float
    speedup_p95: float
    max_abs_prob_diff: float
    onnx_is_faster: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialize benchmark metrics to JSON-safe dictionary."""
        return asdict(self)


def export_lightgbm_to_onnx(
    lgb_model: Any,
    n_features: int,
    output_path: Path,
    target_opset: int = 15,
) -> Path:
    """Convert a trained LGBMClassifier to an ONNX graph with tensor probability outputs."""
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    output_path.parent.mkdir(parents=True, exist_ok=True)
    initial_types = [("float_input", FloatTensorType([None, n_features]))]

    onnx_model = convert_lightgbm(
        lgb_model,
        initial_types=initial_types,
        target_opset=target_opset,
        options={id(lgb_model): {"zipmap": False}},
    )
    output_path.write_bytes(onnx_model.SerializeToString())
    return output_path


def _extract_onnx_probs(outputs: list[Any]) -> np.ndarray:
    probs = outputs[1] if len(outputs) > 1 else outputs[0]
    if isinstance(probs, list):
        return np.asarray([float(row[1]) for row in probs], dtype=np.float64)
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 1]
    return arr.ravel()


def benchmark_inference(
    lgb_model: Any,
    onnx_path: Path,
    sample_X: np.ndarray,
    n_iters: int = 1_000,
) -> OnnxBenchmarkResult:
    """Benchmark single-transaction inference latency and check probability parity."""
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    X_f64 = np.asarray(sample_X, dtype=np.float64)
    X_f32 = np.asarray(sample_X, dtype=np.float32)

    lgbm_probs = np.asarray(lgb_model.predict_proba(X_f64)[:, 1], dtype=np.float64)
    onnx_probs = _extract_onnx_probs(session.run(None, {input_name: X_f32}))
    max_abs_diff = float(np.max(np.abs(lgbm_probs - onnx_probs)))

    n_samples = len(X_f32)
    lgbm_latencies = np.empty(n_iters, dtype=np.float64)
    onnx_latencies = np.empty(n_iters, dtype=np.float64)

    # Warmup runs
    for idx in range(min(20, n_samples)):
        lgb_model.predict_proba(X_f64[idx : idx + 1])
        session.run(None, {input_name: X_f32[idx : idx + 1]})

    for i in range(n_iters):
        row_idx = i % n_samples
        row_64 = X_f64[row_idx : row_idx + 1]
        row_32 = X_f32[row_idx : row_idx + 1]

        t0 = time.perf_counter()
        lgb_model.predict_proba(row_64)
        lgbm_latencies[i] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        session.run(None, {input_name: row_32})
        onnx_latencies[i] = (time.perf_counter() - t1) * 1000.0

    lgbm_p50 = float(np.percentile(lgbm_latencies, 50))
    lgbm_p95 = float(np.percentile(lgbm_latencies, 95))
    onnx_p50 = float(np.percentile(onnx_latencies, 50))
    onnx_p95 = float(np.percentile(onnx_latencies, 95))
    speedup = lgbm_p95 / max(onnx_p95, 1e-6)

    return OnnxBenchmarkResult(
        lgbm_p50_ms=lgbm_p50,
        lgbm_p95_ms=lgbm_p95,
        onnx_p50_ms=onnx_p50,
        onnx_p95_ms=onnx_p95,
        speedup_p95=speedup,
        max_abs_prob_diff=max_abs_diff,
        onnx_is_faster=onnx_p95 < lgbm_p95,
    )
