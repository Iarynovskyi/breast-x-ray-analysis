from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

GATE_SIZE = 224
GATE_MEAN = (0.485, 0.456, 0.406)
GATE_STD = (0.229, 0.224, 0.225)
GATE_DIR, GATE_JSON, GATE_ONNX = "xray_gate", "xray_gate.json", "xray_gate.onnx"


def gate_preprocess(rgb: np.ndarray, size: int = GATE_SIZE) -> np.ndarray:
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - np.asarray(GATE_MEAN, np.float32)) / np.asarray(GATE_STD, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


class XrayGate:
    def __init__(self, json_path: str | Path, threads: int | None = None):
        self.json_path = Path(json_path)
        self.meta: dict[str, Any] = json.loads(self.json_path.read_text(encoding="utf-8"))
        thr = self.meta.get("threshold")
        self.threshold = float("nan") if thr is None else float(thr)
        soft = self.meta.get("soft_threshold")
        self.soft_threshold = None if soft is None else float(soft)
        self.size = int(self.meta.get("input_size", GATE_SIZE))
        self.onnx_path = self.json_path.parent / self.meta.get("onnx", GATE_ONNX)
        self.threads = threads
        self._sess = None

    @property
    def session(self):
        if self._sess is None:
            import onnxruntime as ort

            so = ort.SessionOptions()
            if self.threads:
                so.intra_op_num_threads = int(self.threads)
            self._sess = ort.InferenceSession(str(self.onnx_path), so, providers=["CPUExecutionProvider"])
        return self._sess

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {"image": np.ascontiguousarray(x, dtype=np.float32)})[0].reshape(-1)

    def p_not_xray(self, rgb: np.ndarray) -> float:
        return float(sigmoid(self.logits(gate_preprocess(rgb, self.size)))[0])

    def verdict_input(self, rgb: np.ndarray) -> dict:
        return {"p_not_xray": self.p_not_xray(rgb), "threshold": self.threshold, "soft_threshold": self.soft_threshold}


def find_xray_gate() -> Path | None:
    from mediscan.paths import get_paths

    p = Path(get_paths().models_root) / GATE_DIR / GATE_JSON
    if p.exists():
        meta = json.loads(p.read_text(encoding="utf-8"))
        if (p.parent / meta.get("onnx", GATE_ONNX)).exists():
            return p
    return None
