"""Логіка API без FastAPI: завантаження моделей, препроцесинг, рішення за порогами, звіт, Grad-CAM.

Зміни відносно старого BE/api.py (CLAUDE.md, розділ 9):
- No Finding «спрацьовує» лише якщо немає жодної ПАТОЛОГІЇ над порогом; Support Devices у цій
  перевірці не враховується (за CheXpert No Finding може співіснувати з пристроями);
- Grad-CAM-об'єкт кешується (раніше створювався на кожен запит), доступ серіалізовано lock-ом;
- NLP: словник з vocab.json, детерміноване greedy/beam-декодування замість multinomial (T=0.5);
- невалідне зображення / disease_id -> BadInput (HTTP 400), решта -> HTTP 500.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from mediscan import __version__
from mediscan.constants import DEVICES, LABELS, NO_FINDING, NUM_CLASSES, UKR_LABELS
from mediscan.data.transforms import get_transforms
from mediscan.utils.logging import get_logger

log = get_logger(__name__)


class BadInput(ValueError):
    """Помилка клієнта: битий файл, неправильний disease_id, завеликий upload (HTTP 400)."""


def decide(probs: np.ndarray, thresholds: dict[str, float]) -> list[dict[str, Any]]:
    """Рішення за порогами + правило No Finding. Порядок: виявлені зверху, далі за спаданням ймовірності."""
    pathology = any(
        float(probs[i]) >= float(thresholds.get(name, 0.5))
        for i, name in enumerate(LABELS)
        if name != NO_FINDING and name not in DEVICES
    )
    rows = []
    for i, name in enumerate(LABELS):
        prob, thr = float(probs[i]), float(thresholds.get(name, 0.5))
        detected = (prob >= thr and not pathology) if name == NO_FINDING else prob >= thr
        rows.append(
            {
                "id": i,
                "name_en": name,
                "name_uk": UKR_LABELS.get(name, name),
                "probability": prob,
                "threshold": thr,
                "is_detected": bool(detected),
            }
        )
    rows.sort(key=lambda r: (r["is_detected"], r["probability"]), reverse=True)
    return rows


@dataclass
class NLPComponents:
    model: Any
    vocab: Any
    sos_prefix: int = 1
    decoding: dict = field(
        default_factory=lambda: {"method": "greedy", "beam_size": 3, "max_len": 60, "no_repeat_ngram": 3}
    )


class MediScanService:
    def __init__(
        self,
        cv_model,
        arch: str,
        thresholds: dict,
        device,
        info: dict | None = None,
        nlp: NLPComponents | None = None,
        cam_method: str = "gradcam",
        thresholds_source: str = "champion.json",
        temperature=None,
        calibration=None,
    ):
        self.cv_model = cv_model.to(device).eval()
        self.arch = arch
        self.thresholds = thresholds
        self.device = device
        self.info = info or {}
        self.nlp = nlp
        self.cam_method = cam_method
        self.thresholds_source = thresholds_source
        # Калібрування чемпіона: p = sigmoid(a·logit + b) (temperature: a = 1/T, b = 0; Platt: a, b по класах).
        # Пороги в champion.json — на цій шкалі. `temperature=` лишено для сумісності (вектор T).
        from mediscan.evaluation.calibration import normalize_spec, spec_affine

        if calibration is None and temperature is not None:
            calibration = {"method": "per_class", "params": {"temperature": list(map(float, temperature))}}
        self.calibration = normalize_spec(calibration)
        aff = spec_affine(self.calibration) if self.calibration else None
        self._scale = None if aff is None else torch.as_tensor(aff[0], dtype=torch.float32)
        self._bias = None if aff is None else torch.as_tensor(aff[1], dtype=torch.float32)
        self.transform = get_transforms(is_train=False, is_xrv=arch == "xrv_densenet121")
        self._cam = None
        self._lock = threading.Lock()  # GradCAM-хуки й спільна модель не потокобезпечні

    # -------------------------------------------------------------- створення з чемпіона
    @classmethod
    def from_champion(cls, device=None, use_nlp: bool = True, cam_method: str = "gradcam") -> MediScanService:
        from mediscan.models.captioner import CustomMedicalCaptioner, Vocabulary
        from mediscan.models.registry import (
            champion_calibration,
            champion_thresholds,
            load_champion_model,
            nlp_config_path,
        )
        from mediscan.paths import get_paths
        from mediscan.utils.device import get_device

        device = device or get_device()
        model, info = load_champion_model(device)
        thresholds = champion_thresholds(info)
        if not thresholds:
            raise RuntimeError("У champion.json немає порогів: mediscan thresholds --champion")
        nlp = None
        if use_nlp:
            paths = get_paths()
            cfg_path = Path(nlp_config_path())
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            vocab = Vocabulary.load(cfg_path.parent / cfg.get("vocab_file", "vocab.json"))
            if len(vocab) != cfg["vocab_size"]:
                raise RuntimeError(f"vocab.json: {len(vocab)} токенів, а NLP-ваги — {cfg['vocab_size']}")
            cap = CustomMedicalCaptioner(
                cfg["embed_size"],
                cfg["hidden_size"],
                len(vocab),
                None,
                model_name=cfg["encoder_arch"],
                decoder=cfg.get("decoder", "lstm"),
            )
            cap.load_state_dict(
                torch.load(paths.root / cfg["weights"], map_location="cpu", weights_only=True), strict=True
            )
            nlp = NLPComponents(
                cap.to(device).eval(),
                vocab,
                int(cfg.get("sos_prefix", 1)),
                cfg.get("decoding") or NLPComponents(None, None).decoding,
            )
        log.info("API: чемпіон %s (%s) на %s; NLP %s", info["arch"], info["run"], device, "так" if nlp else "ні")
        return cls(
            model,
            info["arch"],
            thresholds,
            device,
            info,
            nlp,
            cam_method,
            thresholds_source=f"champion.json ({info['run']})",
            calibration=champion_calibration(info),
        )

    # -------------------------------------------------------------- операції
    def preprocess(self, image_bytes: bytes) -> torch.Tensor:
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR) if image_bytes else None
        if img is None:
            raise BadInput("Файл не є зображенням (JPEG/PNG)")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(image=rgb)["image"].unsqueeze(0).to(self.device)

    @torch.no_grad()
    def probabilities(self, x: torch.Tensor) -> np.ndarray:
        """Ймовірності CV-моделі (для ансамблю — середні логіти членів) з урахуванням калібрування чемпіона."""
        logits = self.cv_model(x).float()
        if self._scale is not None:
            logits = logits * self._scale.to(logits.device) + self._bias.to(logits.device)
        return torch.sigmoid(logits).cpu().numpy()

    def report(self, x: torch.Tensor) -> str:
        if self.nlp is None:
            return ""
        from mediscan.models.captioner import detokenize

        d = self.nlp.decoding
        words = self.nlp.model.generate(
            x,
            self.nlp.vocab,
            method=d.get("method", "greedy"),
            beam_size=d.get("beam_size", 3),
            max_len=d.get("max_len", 60),
            sos_prefix=self.nlp.sos_prefix,
            no_repeat_ngram=d.get("no_repeat_ngram", 3),
        )[0]
        return detokenize(words) if words else ""

    def analyze(self, image_bytes: bytes) -> dict:
        x = self.preprocess(image_bytes)
        with self._lock, torch.no_grad():
            probs = self.probabilities(x)[0]
            text = self.report(x)
        return {"status": "success", "global_report": text, "predictions": decide(probs, self.thresholds)}

    def heatmap(self, image_bytes: bytes, disease_id: int) -> bytes:
        if not 0 <= int(disease_id) < NUM_CLASSES:
            raise BadInput(f"disease_id має бути в межах 0..{NUM_CLASSES - 1}")
        from pytorch_grad_cam.utils.image import show_cam_on_image

        from mediscan.explain.gradcam import CamExplainer, denormalize

        x = self.preprocess(image_bytes)
        with self._lock:
            if self._cam is None:
                self._cam = CamExplainer(self.cv_model, method=self.cam_method)
            cam = self._cam(x, [int(disease_id)])[0]
        vis = show_cam_on_image(denormalize(x[0]), cam, use_rgb=True)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Не вдалося закодувати JPEG")
        return buf.tobytes()

    def health(self) -> dict:
        return {
            "status": "ok",
            "arch": self.arch,
            "run": str(self.info.get("run", "")),
            "device": str(self.device),
            "val_auroc": self.info.get("val_auroc"),
            "thresholds_source": self.thresholds_source,
            "nlp_loaded": self.nlp is not None,
            "nlp_decoding": self.nlp.decoding.get("method") if self.nlp else None,
            "cam_method": self.cam_method,
            "calibrated": self.calibration is not None,
            "calibration_method": self.calibration["method"] if self.calibration else None,
            "kind": self.info.get("kind", "single"),
            "members": [m["run"] for m in self.info.get("members") or []] or None,
            "version": __version__,
        }
