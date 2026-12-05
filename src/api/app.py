"""FastAPI service exposing BondLens health, batch, and singleton valuation routes."""

from contextlib import asynccontextmanager
from math import isfinite
import os
import logging
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from src.api.limits import BodyLimit
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from src.inference.schemas import (
    BatchValuationRequest,
    BatchValuationResponse,
    BondValuationRequest,
    BundleHealth,
    ValuationResponse,
)
from src.inference.service import ValuationBundle, load_valuation_bundle


def _env_trusted() -> bool:
    return os.environ.get("BONDLENS_TRUST_LOCAL_ARTIFACTS", "").strip().lower() in ("1", "true", "yes")


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    return value


def create_app(
    *,
    uncertainty_dir: Path | None = None,
    point_dir: Path | None = None,
    trusted: bool | None = None,
    bundle: ValuationBundle | None = None,
    max_batch: int = 1000,
    max_body_bytes: int = 2_097_152,
) -> FastAPI:
    """Construct the FastAPI app; bundle loading and validation occur at startup."""

    if max_batch < 1 or max_body_bytes < 1:
        raise ValueError("Resource limits must be positive")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if bundle is not None:
            application.state.bundle = bundle
        else:
            resolved_uncertainty = Path(
                uncertainty_dir
                if uncertainty_dir is not None
                else os.environ.get("BONDLENS_UNCERTAINTY_DIR", "models/phase4")
            )
            resolved_point = Path(
                point_dir if point_dir is not None else os.environ.get("BONDLENS_POINT_DIR", "models/phase3/dcf")
            )
            resolved_trusted = _env_trusted() if trusted is None else trusted
            if not resolved_trusted:
                raise ValueError(
                    "Refusing to load local joblib artifacts without explicit trust; "
                    "set BONDLENS_TRUST_LOCAL_ARTIFACTS=1 or pass trusted=True"
                )
            application.state.bundle = load_valuation_bundle(
                resolved_uncertainty,
                resolved_point,
                trusted=True,
            )
        try:
            logging.getLogger(__name__).info("Verified valuation bundle ready")
            yield
        finally:
            application.state.bundle = None

    application = FastAPI(
        title="BondLens Valuation API",
        version="0.1.0",
        description="Point-in-time clean price and calibrated uncertainty service for illiquid USD corporate bonds.",
        lifespan=lifespan,
    )
    application.add_middleware(BodyLimit, max_bytes=max_body_bytes)

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{key: value for key, value in error.items() if key not in ("input", "ctx")} for error in exc.errors()]
        safe_errors = _json_safe(jsonable_encoder(errors))
        return JSONResponse(status_code=422, content={"detail": safe_errors, "code": "INVALID_REQUEST"})

    @application.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logging.getLogger(__name__).error("Valuation request failed (%s)", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Valuation unavailable", "code": "INTERNAL_ERROR"})

    def _bundle(request: Request) -> ValuationBundle:
        bundle = getattr(request.app.state, "bundle", None)
        if bundle is None:
            raise HTTPException(status_code=503, detail="Valuation bundle is not initialized")
        return bundle

    @application.get("/health", response_model=BundleHealth)
    def health(request: Request) -> BundleHealth:
        """Return startup-verified bundle provenance and readiness state."""
        return _bundle(request).health()

    @application.post("/v1/predict", response_model=BatchValuationResponse)
    def predict_batch(payload: BatchValuationRequest, request: Request) -> BatchValuationResponse:
        """Value an ordered batch of bonds; singleton callers submit a one-item list."""
        bundle = _bundle(request)
        if len(payload.items) > max_batch:
            raise HTTPException(status_code=413, detail=f"Batch limit is {max_batch} items")
        results = bundle.predict_batch(payload.items)
        return BatchValuationResponse(
            count=len(results),
            model_version=bundle.model_version,
            point_model=bundle.point_model,
            uncertainty_schema_version=bundle.uncertainty_schema_version,
            active_method=bundle.active_method,
            results=results,
        )

    @application.post("/v1/predict/single", response_model=ValuationResponse)
    def predict_single(payload: BondValuationRequest, request: Request) -> ValuationResponse:
        """Value one bond through the identical batch implementation."""
        return _bundle(request).predict_single(payload)

    return application


app = create_app()
