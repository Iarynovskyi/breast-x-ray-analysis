from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class DiseaseResultDTO(BaseModel):
    id: int
    name_en: str
    name_uk: str
    probability: float
    threshold: float
    is_detected: bool
    level: Literal["unlikely", "possible", "likely"] | None = None


class InputWarningDTO(BaseModel):
    code: str
    severity: str
    message: str


class RemovedSentenceDTO(BaseModel):
    sentence: str
    reason: str
    classes: list[str] = []


class AnalysisResponseDTO(BaseModel):
    status: str
    global_report: str
    predictions: list[DiseaseResultDTO]
    removed_sentences: list[RemovedSentenceDTO] = []
    input_warnings: list[InputWarningDTO] = []
    ood_score: float | None = None
    unreliable: bool = False


class HealthDTO(BaseModel):
    status: str
    arch: str
    run: str
    device: str
    val_auroc: float | None
    thresholds_source: str
    threshold_method: str | None = None
    levels: bool = False
    strip_comparisons: bool = False
    report_consistency: bool = False
    nlp_loaded: bool
    nlp_decoding: str | None
    cam_method: str
    calibrated: bool = False
    calibration_method: str | None = None
    kind: str = "single"
    img_size: list[int] | None = None
    members: list[str] | None = None
    input_guard: bool = True
    view_detector: str | None = None
    xray_gate: str | None = None
    version: str
