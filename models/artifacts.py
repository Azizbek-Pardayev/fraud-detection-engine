"""Versioned model artifact persistence and unified LightGBM/ONNX inference wrapper."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from features.schemas import FEATURE_COLUMNS


@dataclass(frozen=True)
class ModelMetadata:
    """Versioned model metadata persisted alongside model weights."""

    model_version: str
    model_type: str
    feature_columns: List[str]
    threshold_block: float
    threshold_review: float
    threshold_f2: float
    threshold_cost: float
    onnx_enabled: bool
    metrics: Dict[str, Any]
    created_at_utc: str


class ModelBundle:
    """Runtime inference wrapper supporting native LightGBM and ONNX Runtime."""

    def __init__(
        self,
        model: Any,
        metadata: ModelMetadata,
        onnx_session: Optional[Any] = None,
    ) -> None:
        self.model = model
        self.metadata = metadata
        self.onnx_session = onnx_session
        self.onnx_input_name: Optional[str] = (
            onnx_session.get_inputs()[0].name if onnx_session is not None else None
        )

    @property
    def active_backend(self) -> str:
        """Return currently active inference runtime backend."""
        return "onnxruntime" if self.onnx_session is not None else self.metadata.model_type

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return P(fraud=1) for a 2D array of shape (N, n_features)."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if self.onnx_session is not None and self.onnx_input_name is not None:
            outputs = self.onnx_session.run(None, {self.onnx_input_name: arr})
            probs = outputs[1] if len(outputs) > 1 else outputs[0]
            if isinstance(probs, list):
                return np.asarray([float(row[1]) for row in probs], dtype=np.float64)
            probs_arr = np.asarray(probs, dtype=np.float64)
            if probs_arr.ndim == 2 and probs_arr.shape[1] >= 2:
                return probs_arr[:, 1]
            return probs_arr.ravel()

        probs_native = self.model.predict_proba(arr.astype(np.float64))
        return np.asarray(probs_native[:, 1], dtype=np.float64)

    def predict_single(self, feature_row: np.ndarray) -> float:
        """Return P(fraud=1) scalar for a single transaction vector."""
        return float(self.predict_proba(feature_row)[0])


def save_versioned_artifacts(
    artifact_dir: Path,
    version: str,
    model: Any,
    model_type: str,
    threshold_block: float,
    threshold_review: float,
    threshold_f2: float,
    threshold_cost: float,
    metrics: Dict[str, Any],
    onnx_enabled: bool = False,
) -> Path:
    """Persist model binary, metadata JSON, and update latest version pointer."""
    version_dir = artifact_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)

    model_path = version_dir / "model.joblib"
    joblib.dump(model, model_path)

    metadata = ModelMetadata(
        model_version=version,
        model_type=model_type,
        feature_columns=list(FEATURE_COLUMNS),
        threshold_block=float(threshold_block),
        threshold_review=float(threshold_review),
        threshold_f2=float(threshold_f2),
        threshold_cost=float(threshold_cost),
        onnx_enabled=onnx_enabled,
        metrics=metrics,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    metadata_path = version_dir / "metadata.json"
    metadata_path.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")

    (artifact_dir / "latest.txt").write_text(version, encoding="utf-8")
    return version_dir


def load_model_bundle(
    artifact_dir: Path,
    version: str = "latest",
    use_onnx: bool = True,
) -> ModelBundle:
    """Load versioned model, metadata, and optional ONNX Runtime session."""
    resolved_version = version
    if version == "latest":
        latest_file = artifact_dir / "latest.txt"
        if not latest_file.exists():
            raise FileNotFoundError(f"No latest.txt pointer found in {artifact_dir}")
        resolved_version = latest_file.read_text(encoding="utf-8").strip()

    version_dir = artifact_dir / resolved_version
    metadata_path = version_dir / "metadata.json"
    model_path = version_dir / "model.joblib"

    if not metadata_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            f"Incomplete model artifacts in {version_dir}; run training first."
        )

    raw_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata = ModelMetadata(**raw_meta)
    model = joblib.load(model_path)

    # Single-row inference: extra OpenMP threads only add contention under load.
    if hasattr(model, "set_params"):
        try:
            model.set_params(n_jobs=1)
        except Exception:
            pass  # model type without n_jobs; keep defaults

    onnx_session = None
    onnx_path = version_dir / "model.onnx"
    if use_onnx and onnx_path.exists():
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        onnx_session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    return ModelBundle(model=model, metadata=metadata, onnx_session=onnx_session)