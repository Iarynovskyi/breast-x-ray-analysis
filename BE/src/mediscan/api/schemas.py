"""DTO API. Наявні поля й типи /api/analyze НЕ змінювати: на них зав'язаний FE.

28.10: до AnalysisResponseDTO ДОДАНО (необов'язкові, з дефолтами — старий FE їх просто ігнорує):
- input_warnings: [{code, severity, message}] — попередження про якість/тип знімка (api/input_guard.py).
  code: low_resolution | too_small | too_dark | too_bright | low_contrast | blurry | colored | not_xray_color |
  not_frontal | unusual_image; severity: warning | severe; message — українською, для показу користувачу.
- ood_score: 0..1 або null — наскільки знімок схожий НЕ на фронтальну рентгенограму грудей (null, якщо детектор
  проєкцій не натреновано для поточного чемпіона).
- unreliable: true — результат ненадійний (ood_score ≥ 0.5 або є severe-попередження). Передбачення все одно
  повертаються; FE може показати банер «результат ненадійний» і список input_warnings.

29.10: до кожного елемента predictions ДОДАНО необов'язкове поле level: "unlikely" | "possible" | "likely" | null.
- likely — ймовірність вища за ОБИДВА пороги рану: F1-оптимальний і поріг зі специфічністю >= 90% на val;
- possible — вища лише за нижчий з них (два критерії не згодні: «сіра зона», варто подивитися уважніше);
- unlikely — нижча за обидва. null — у champion.json немає наборів f1/spec90 (mediscan thresholds --method all).
is_detected (сумісність з FE) рахується за активним набором порогів api.threshold_method (дефолт f1), threshold —
поріг цього набору. За дефолту: likely => is_detected, unlikely => не is_detected; possible — залежно від класу.
No Finding за наявності патології має level не вище possible (як і is_detected = false).

29.10b: ДОДАНО removed_sentences: [{sentence, reason, classes}] — речення, вирізані зі звіту NLP (global_report
їх уже не містить). reason: "comparison" — порівняння з попереднім знімком / «___» (api.strip_comparisons);
"inconsistent" — речення стверджує клас(и) `classes`, які класифікатор вважає unlikely (api.report_consistency).
Порожній список — нічого не вирізано. global_report може стати порожнім рядком, якщо вирізано все.
"""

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
    severity: str  # warning | severe
    message: str


class RemovedSentenceDTO(BaseModel):
    sentence: str
    reason: str  # comparison | inconsistent
    classes: list[str] = []  # для inconsistent — класи з level = unlikely, які речення стверджує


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
    threshold_method: str | None = None  # активний набір порогів (youden | f1 | spec90)
    levels: bool = False  # чи є набори f1 + spec90 для поля level
    strip_comparisons: bool = False  # звіт без речень-порівнянь з попереднім знімком
    report_consistency: bool = False  # фільтр узгодженості звіту з класифікатором активний
    nlp_loaded: bool
    nlp_decoding: str | None
    cam_method: str
    calibrated: bool = False
    calibration_method: str | None = None
    kind: str = "single"  # single | ensemble
    img_size: list[int] | None = None  # розміри входу моделей (ансамбль може мати різні)
    members: list[str] | None = None  # рани-члени ансамблю
    input_guard: bool = True  # евристики якості входу
    view_detector: str | None = None  # дата детектора проєкцій (None — не знайдено, ood_score = null)
    version: str
