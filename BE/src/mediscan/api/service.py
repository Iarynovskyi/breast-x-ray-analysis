"""Логіка API без FastAPI: завантаження моделей, препроцесинг, рішення за порогами, звіт, Grad-CAM.

Зміни відносно старого BE/api.py (CLAUDE.md, розділ 9):
- No Finding «спрацьовує» лише якщо немає жодної ПАТОЛОГІЇ над порогом; Support Devices у цій
  перевірці не враховується (за CheXpert No Finding може співіснувати з пристроями);
- Grad-CAM-об'єкт кешується (раніше створювався на кожен запит), доступ серіалізовано lock-ом;
- NLP: словник з vocab.json, детерміноване greedy/beam-декодування замість multinomial (T=0.5);
- невалідне зображення / disease_id -> BadInput (HTTP 400), решта -> HTTP 500;
- захист входу (28.10, api/input_guard.py): input_warnings (якість), ood_score (детектор проєкцій / відстань фіч),
  unreliable. Передбачення НЕ блокуються, лише супроводжуються попередженнями.
- пороги (29.10): набір з champion.json -> thresholds_sets за api.threshold_method (дефолт f1); кожен клас має
  level (unlikely | possible | likely) з порогів f1 і spec90 (evaluation/thresholds.level_matrix);
  is_detected — як і раніше, за активним набором. Звіт NLP без речень-порівнянь (api.strip_comparisons).
- узгодженість звіту з класифікатором (api.report_consistency, evaluation/report_filter.py): речення, що стверджує
  клас з level = "unlikely", прибирається; усі прибрані речення — у removed_sentences [{sentence, reason, classes}].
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


def decide(
    probs: np.ndarray, thresholds: dict[str, float], level_sets: dict[str, dict[str, float]] | None = None
) -> list[dict[str, Any]]:
    """Рішення за порогами + правило No Finding. Порядок: виявлені зверху, далі за спаданням ймовірності.

    level_sets: набори {"f1": ..., "spec90": ...} -> поле level; без них level = None.
    """
    from mediscan.evaluation.thresholds import LEVELS, decision_matrix, level_matrix

    levels = None
    if level_sets and {"f1", "spec90"} <= set(level_sets):
        p2 = np.asarray(probs, dtype=np.float64)[None, :]
        levels = level_matrix(p2, level_sets, list(LABELS), pred=decision_matrix(p2, thresholds, list(LABELS)))[0]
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
                "level": None if levels is None else LEVELS[int(levels[i])],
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
        specs: list | None = None,
        nlp_spec=None,
        view_detector=None,
        input_guard: bool = True,
        threshold_sets: dict | None = None,
        threshold_method: str | None = None,
        strip_comparisons: bool = False,
        report_consistency: bool = False,
    ):
        self.cv_model = cv_model.to(device).eval()
        self.arch = arch
        self.thresholds = thresholds
        self.device = device
        self.info = info or {}
        self.nlp = nlp
        self.cam_method = cam_method
        self.thresholds_source = thresholds_source
        self.threshold_sets = threshold_sets or {}
        self.threshold_method = threshold_method
        self.strip_comparisons = strip_comparisons
        self.report_consistency = report_consistency
        # Калібрування чемпіона: p = sigmoid(a·logit + b) (temperature: a = 1/T, b = 0; Platt: a, b по класах).
        # Пороги в champion.json — на цій шкалі. `temperature=` лишено для сумісності (вектор T).
        from mediscan.evaluation.calibration import normalize_spec, spec_affine

        if calibration is None and temperature is not None:
            calibration = {"method": "per_class", "params": {"temperature": list(map(float, temperature))}}
        self.calibration = normalize_spec(calibration)
        aff = spec_affine(self.calibration) if self.calibration else None
        self._scale = None if aff is None else torch.as_tensor(aff[0], dtype=torch.float32)
        self._bias = None if aff is None else torch.as_tensor(aff[1], dtype=torch.float32)
        # Препроцесинг: КОЖНА CV-модель (член ансамблю) — зі своїм img_size / CLAHE (data/preprocess.py);
        # NLP-енкодер — зі своїм (за замовчуванням 256 px), незалежно від CV-чемпіона.
        from mediscan.data.preprocess import MultiSpecTransform, PreprocSpec, eval_transform, model_specs

        if specs is None:
            specs = model_specs(self.cv_model) if getattr(self.cv_model, "specs", None) else None
        self.specs = specs or [PreprocSpec(is_xrv=arch == "xrv_densenet121")]
        self.cv_transform = MultiSpecTransform(self.specs)
        self.nlp_transform = eval_transform(nlp_spec or PreprocSpec())
        self.transform = get_transforms(is_train=False, is_xrv=arch == "xrv_densenet121")  # сумісність (старий код)
        self._cam = None
        self._lock = threading.Lock()  # GradCAM-хуки й спільна модель не потокобезпечні
        # Захист входу: евристики якості завжди (якщо input_guard), детектор проєкцій — якщо є для цього енкодера.
        # Фічі енкодера (вхід голови classifier) знімаються хуком під час звичайного forward — без зайвого проходу.
        self.input_guard = input_guard
        self.view_detector = view_detector
        self._feats = None
        enc = self.cv_model.members[0] if hasattr(self.cv_model, "members") else self.cv_model
        head = getattr(enc, "classifier", None)
        if view_detector is not None and head is not None:
            head.register_forward_pre_hook(self._capture_features)

    def _capture_features(self, _module, inputs):
        self._feats = inputs[0].detach().float().cpu().numpy()

    # -------------------------------------------------------------- створення з чемпіона
    @classmethod
    def from_champion(
        cls,
        device=None,
        use_nlp: bool = True,
        cam_method: str = "gradcam",
        threshold_method: str = "f1",
        strip_comparisons: bool = False,
        report_consistency: bool = False,
    ) -> MediScanService:
        from mediscan.models.captioner import CustomMedicalCaptioner, Vocabulary
        from mediscan.models.registry import (
            champion_calibration,
            champion_specs,
            champion_threshold_sets,
            find_run_dir,
            load_champion_model,
            nlp_config_path,
        )
        from mediscan.paths import get_paths
        from mediscan.utils.device import get_device

        device = device or get_device()
        model, info = load_champion_model(device)
        sets = champion_threshold_sets(info)
        if not sets:
            raise RuntimeError("У champion.json немає порогів: mediscan thresholds --champion --method all")
        method = threshold_method if threshold_method in sets else "youden"
        if method != threshold_method:
            log.warning(
                "API: у champion.json немає набору порогів %r для %s — використовую youden "
                "(mediscan thresholds --champion --method all)",
                threshold_method,
                info["run"],
            )
        thresholds = sets[method]
        nlp = None
        nlp_spec = None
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
            if cfg.get("encoder_run"):  # препроцесинг NLP — як у CV-рану енкодера
                from mediscan.data.preprocess import spec_from_run

                try:
                    nlp_spec = spec_from_run(find_run_dir(cfg["encoder_run"]))
                except (FileNotFoundError, ValueError):
                    nlp_spec = None
            nlp = NLPComponents(
                cap.to(device).eval(),
                vocab,
                int(cfg.get("sos_prefix", 1)),
                cfg.get("decoding") or NLPComponents(None, None).decoding,
            )
        view_detector = None
        from mediscan.api.input_guard import ViewDetector, find_view_detector
        from mediscan.models.registry import is_ensemble

        enc_md5 = info["members"][0].get("weights_md5") if is_ensemble(info) else info.get("weights_md5")
        vd_path = find_view_detector(enc_md5)
        if vd_path is not None:
            view_detector = ViewDetector.load(vd_path)
            log.info("API: детектор проєкцій %s", vd_path)
        else:
            log.warning(
                "API: детектора проєкцій для енкодера чемпіона немає (mediscan train-view-detector) — "
                "лише евристики якості, ood_score = null"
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
            thresholds_source=f"champion.json ({info['run']}, {method})",
            calibration=champion_calibration(info),
            specs=champion_specs(info),
            nlp_spec=nlp_spec,
            view_detector=view_detector,
            threshold_sets=sets,
            threshold_method=method,
            strip_comparisons=strip_comparisons,
            report_consistency=report_consistency,
        )

    # -------------------------------------------------------------- операції
    @staticmethod
    def _decode(image_bytes: bytes) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR) if image_bytes else None
        if img is None:
            raise BadInput("Файл не є зображенням (JPEG/PNG)")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _cv_input(self, rgb: np.ndarray):
        from mediscan.data.preprocess import add_batch_dim, to_device

        return to_device(add_batch_dim(self.cv_transform(rgb)), self.device)

    def _nlp_input(self, rgb: np.ndarray) -> torch.Tensor:
        return self.nlp_transform(image=rgb)["image"].unsqueeze(0).to(self.device)

    def preprocess(self, image_bytes: bytes):
        """Вхід CV-моделі: тензор [1,3,H,W] або (ансамбль з різним препроцесингом) список тензорів по членах."""
        return self._cv_input(self._decode(image_bytes))

    def preprocess_nlp(self, image_bytes: bytes) -> torch.Tensor:
        """Вхід NLP-моделі (її енкодер має власний препроцесинг, зазвичай 256 px)."""
        return self._nlp_input(self._decode(image_bytes))

    @torch.no_grad()
    def probabilities(self, x: torch.Tensor) -> np.ndarray:
        """Ймовірності CV-моделі (для ансамблю — середні логіти членів) з урахуванням калібрування чемпіона."""
        logits = self.cv_model(x).float()
        if self._scale is not None:
            logits = logits * self._scale.to(logits.device) + self._bias.to(logits.device)
        return torch.sigmoid(logits).cpu().numpy()

    def report(self, x: torch.Tensor) -> str:
        """Звіт для CLI `caption`: лише фільтр порівнянь (рівнів класифікатора тут немає)."""
        return self.report_filtered(x)[0]

    def report_filtered(
        self, x: torch.Tensor, levels: dict[str, str | None] | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        """Звіт + прибрані речення: порівняння (strip_comparisons) і суперечності з levels (report_consistency)."""
        if self.nlp is None:
            return "", []
        from mediscan.evaluation.report_filter import postprocess_report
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
        if not words:
            return "", []
        return postprocess_report(
            detokenize(words),
            levels=levels,
            strip_comparisons=self.strip_comparisons,
            consistency=self.report_consistency,
        )

    def guard(self, rgb: np.ndarray, feats: np.ndarray | None) -> dict:
        """input_warnings / ood_score / unreliable (api/input_guard.py) для вже декодованого знімка."""
        from mediscan.api.input_guard import guard_verdict, quality_warnings

        if not self.input_guard:
            return {"input_warnings": [], "ood_score": None, "unreliable": False}
        warnings, _ = quality_warnings(rgb)
        ood = None
        if self.view_detector is not None and feats is not None:
            sc = self.view_detector.scores(feats)
            ood = {k: float(v[0]) for k, v in sc.items()}
        warnings, score, unreliable = guard_verdict(warnings, ood)
        return {"input_warnings": warnings, "ood_score": score, "unreliable": unreliable}

    def analyze(self, image_bytes: bytes) -> dict:
        rgb = self._decode(image_bytes)
        x = self._cv_input(rgb)
        with self._lock, torch.no_grad():
            self._feats = None
            probs = self.probabilities(x)[0]
            feats = self._feats
            rows = decide(probs, self.thresholds, self.threshold_sets)
            levels = {r["name_en"]: r["level"] for r in rows}
            text, removed = self.report_filtered(self._nlp_input(rgb), levels) if self.nlp is not None else ("", [])
        return {
            "status": "success",
            "global_report": text,
            "predictions": rows,
            "removed_sentences": removed,
            **self.guard(rgb, feats),
        }

    def heatmap(self, image_bytes: bytes, disease_id: int) -> bytes:
        if not 0 <= int(disease_id) < NUM_CLASSES:
            raise BadInput(f"disease_id має бути в межах 0..{NUM_CLASSES - 1}")
        from pytorch_grad_cam.utils.image import show_cam_on_image

        from mediscan.explain.gradcam import CamExplainer, denormalize

        x = self.preprocess(image_bytes)
        cam_model = self.cv_model
        if isinstance(x, list):  # ансамбль з різним препроцесингом: CAM першого члена на ЙОГО вході
            cam_model, x = self.cv_model.members[0], x[0]
        with self._lock:
            if self._cam is None:
                self._cam = CamExplainer(cam_model, method=self.cam_method)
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
            "threshold_method": self.threshold_method,
            "levels": {"f1", "spec90"} <= set(self.threshold_sets),
            "strip_comparisons": self.strip_comparisons,
            # фільтр діє лише за наявності рівнів (набори f1 + spec90 у champion.json)
            "report_consistency": self.report_consistency and {"f1", "spec90"} <= set(self.threshold_sets),
            "nlp_loaded": self.nlp is not None,
            "nlp_decoding": self.nlp.decoding.get("method") if self.nlp else None,
            "cam_method": self.cam_method,
            "calibrated": self.calibration is not None,
            "calibration_method": self.calibration["method"] if self.calibration else None,
            "kind": self.info.get("kind", "single"),
            "img_size": sorted({s.img_size for s in self.specs}),
            "members": [m["run"] for m in self.info.get("members") or []] or None,
            "input_guard": self.input_guard,
            "view_detector": (self.view_detector.meta.get("created_at") if self.view_detector else None),
            "version": __version__,
        }
