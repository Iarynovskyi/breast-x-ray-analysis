"""FastAPI-застосунок. Запуск: `mediscan serve` (або uvicorn mediscan.api.app:app).

Ендпоінти (контракт для FE незмінний):
- POST /api/analyze  (multipart file)            -> AnalysisResponseDTO
- POST /api/heatmap  (multipart file, disease_id) -> image/jpeg
- GET  /api/health                               -> HealthDTO
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from mediscan.api.schemas import AnalysisResponseDTO, HealthDTO
from mediscan.api.service import BadInput, MediScanService
from mediscan.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_SETTINGS = {
    "host": "127.0.0.1",
    "port": 8000,
    "device": "auto",
    "max_upload_mb": 20,
    "cam_method": "gradcam",
    "nlp": True,
    "cors_origin_regex": r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    "threshold_method": "f1",  # youden | f1 | spec90 (набір з champion.json -> thresholds_sets)
    "strip_comparisons": True,  # вирізати зі звіту порівняння з попереднім знімком і «___»
    "report_consistency": True,  # вирізати речення, що стверджують клас з level = unlikely
}


def load_settings(path: str | Path | None = None) -> dict:
    from mediscan.config import read_yaml
    from mediscan.paths import project_root

    path = Path(path) if path else project_root() / "configs" / "api.yaml"
    settings = dict(DEFAULT_SETTINGS)
    if path.exists():
        settings.update((read_yaml(path) or {}).get("api") or {})
    return settings


def create_app(service: MediScanService | None = None, settings: dict | None = None) -> FastAPI:
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    state: dict = {"service": service}

    @asynccontextmanager
    async def lifespan(_app):
        if state["service"] is None:
            from mediscan.utils.device import get_device

            state["service"] = MediScanService.from_champion(
                get_device(settings["device"]),
                use_nlp=settings["nlp"],
                cam_method=settings["cam_method"],
                threshold_method=settings["threshold_method"],
                strip_comparisons=settings["strip_comparisons"],
                report_consistency=settings["report_consistency"],
            )
        yield

    app = FastAPI(title="MediScan AI API", lifespan=lifespan)
    # CORS: лише локальний FE; allow_credentials не вмикаємо (з "*" це несумісна комбінація)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=settings["cors_origin_regex"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    max_bytes = int(settings["max_upload_mb"]) * 1024 * 1024

    async def _read(file: UploadFile) -> bytes:
        data = await file.read()
        if len(data) > max_bytes:
            raise BadInput(f"Файл більший за {settings['max_upload_mb']} MB")
        return data

    def _svc() -> MediScanService:
        if state["service"] is None:
            raise HTTPException(status_code=503, detail="Модель ще не завантажена")
        return state["service"]

    @app.post("/api/analyze", response_model=AnalysisResponseDTO)
    async def analyze(file: UploadFile = File(...)):
        try:
            return _svc().analyze(await _read(file))
        except BadInput as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except HTTPException:
            raise
        except Exception as e:
            log.exception("analyze: внутрішня помилка")
            raise HTTPException(status_code=500, detail="Внутрішня помилка аналізу") from e

    @app.post("/api/heatmap")
    async def heatmap(file: UploadFile = File(...), disease_id: int = Form(...)):
        try:
            return Response(content=_svc().heatmap(await _read(file), disease_id), media_type="image/jpeg")
        except BadInput as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except HTTPException:
            raise
        except Exception as e:
            log.exception("heatmap: внутрішня помилка")
            raise HTTPException(status_code=500, detail="Внутрішня помилка Grad-CAM") from e

    @app.get("/api/health", response_model=HealthDTO)
    async def health():
        return _svc().health()

    app.state.settings = settings
    return app


app = create_app(settings=load_settings())
