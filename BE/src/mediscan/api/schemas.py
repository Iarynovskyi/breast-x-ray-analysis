"""DTO API. Поля й типи /api/analyze НЕ змінювати: на них зав'язаний FE."""

from __future__ import annotations

from pydantic import BaseModel


class DiseaseResultDTO(BaseModel):
    id: int
    name_en: str
    name_uk: str
    probability: float
    threshold: float
    is_detected: bool


class AnalysisResponseDTO(BaseModel):
    status: str
    global_report: str
    predictions: list[DiseaseResultDTO]


class HealthDTO(BaseModel):
    status: str
    arch: str
    run: str
    device: str
    val_auroc: float | None
    thresholds_source: str
    nlp_loaded: bool
    nlp_decoding: str | None
    cam_method: str
    calibrated: bool = False
    calibration_method: str | None = None
    kind: str = "single"  # single | ensemble
    members: list[str] | None = None  # рани-члени ансамблю
    version: str
