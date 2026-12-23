import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from credit_risk.api.schemas import Applicant, Prediction
from credit_risk.config import MODEL_DIR
from credit_risk.db.session import configured_audit
from credit_risk.inference.predict import Predictor
from credit_risk.inference.risk_bands import risk_band

logger = logging.getLogger(__name__)
MAX_BODY = 16_384


class RequestEnvelope:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id

        async def with_id(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"x-request-id", request_id.encode("ascii")))
            await send(message)

        if scope["method"] != "POST":
            await self.app(scope, receive, with_id)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if len(body) + len(message["body"]) > MAX_BODY:
                response = JSONResponse({"detail": "Request body too large"}, status_code=413)
                await response(scope, receive, with_id)
                return
            body.extend(message["body"])
            if not message.get("more_body"):
                break

        async def replay():
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, with_id)


def create_app(model_dir=None, repository=None, bands=None):
    thresholds = bands or (
        float(os.getenv("LOW_RISK_THRESHOLD", "0.10")),
        float(os.getenv("HIGH_RISK_THRESHOLD", "0.25")),
    )
    risk_band(0, *thresholds)

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        app.state.repository = repository
        path = model_dir or Path(os.getenv("MODEL_DIR", str(MODEL_DIR)))
        try:
            app.state.predictor = Predictor(path)
        except Exception as error:
            logger.warning("model_unavailable error_type=%s", type(error).__name__)
        if repository is None:
            try:
                app.state.repository = configured_audit()
            except (ValueError, SQLAlchemyError) as error:
                logger.warning("audit_unconfigured error_type=%s", type(error).__name__)
        try:
            yield
        finally:
            if repository is None and app.state.repository is not None:
                app.state.repository.close()

    app = FastAPI(title="Credit Card Default Risk", version="1.0", lifespan=lifespan)
    app.add_middleware(RequestEnvelope)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        safe_locations = {"body", "query", "path", *Applicant.model_fields}
        issues = [
            {
                "loc": [
                    part if isinstance(part, int) or part in safe_locations else "<unknown>"
                    for part in item["loc"]
                ],
                "type": item["type"],
            }
            for item in error.errors()
        ]
        return JSONResponse({"detail": issues}, status_code=422)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    def predictor():
        if app.state.predictor is None:
            raise HTTPException(503, "Model unavailable")
        return app.state.predictor

    def audit():
        if app.state.repository is None:
            raise HTTPException(503, "Audit storage unavailable")
        return app.state.repository

    @app.get("/ready")
    def ready():
        predictor()
        try:
            audit().check()
        except SQLAlchemyError as error:
            logger.warning("audit_unavailable error_type=%s", type(error).__name__)
            raise HTTPException(503, "Audit storage unavailable") from None
        return {"status": "ready"}

    @app.get("/api/v1/model")
    def metadata():
        data = predictor().metadata
        return {
            key: data[key]
            for key in ("model_version", "prediction_horizon", "dataset_kind", "selected_model", "evaluation")
        } | {"feature_schema": Applicant.model_json_schema(), "risk_thresholds": thresholds}

    def score(applicant, request, explain):
        start = perf_counter()
        prediction = predictor().predict(applicant.model_dump(), str(uuid4()), explain, thresholds)
        latency_ms = (perf_counter() - start) * 1000
        entry = {key: value for key, value in prediction.items() if key not in ("top_factors", "disclaimer")}
        try:
            audit().record(entry | {"latency_ms": latency_ms})
        except SQLAlchemyError as error:
            logger.warning(
                "audit_write_failed request_id=%s error_type=%s",
                request.state.request_id,
                type(error).__name__,
            )
            raise HTTPException(503, "Audit write failed") from None
        logger.info(
            "prediction_complete request_id=%s model_version=%s latency_ms=%.2f",
            request.state.request_id,
            prediction["model_version"],
            latency_ms,
        )
        return prediction

    @app.post("/api/v1/predict", response_model=Prediction)
    def predict(applicant: Applicant, request: Request):
        return score(applicant, request, False)

    @app.post("/api/v1/explain", response_model=Prediction)
    def explain(applicant: Applicant, request: Request):
        return score(applicant, request, True)

    return app


app = create_app()
