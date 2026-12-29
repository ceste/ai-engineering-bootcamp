"""HTTP API for the support ticket triage application."""
import os

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict

# from ticket_triage.rule_classifier import RuleBasedClassifier
from ticket_triage.engine_factory import create_classifier

from ticket_triage.schemas import (
    TicketInput,
    TicketContext,
    TriageResult,
)

from ticket_triage.observability import (
    audit_event,
    trace_context,
)

from ticket_triage.classifier import TicketClassifier
from ticket_triage.hybrid import HybridClassifier
from ticket_triage.rule_classifier import RuleBasedClassifier

import time

from uuid import uuid4
from fastapi import Request

from ticket_triage.observability import audit_event

# Request and response contracts

class TriageRequest(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    ticket: TicketInput
    context: TicketContext


class HealthResponse(BaseModel):

    status: Literal["ok"]


# Application initialization

app = FastAPI(
    title="Support Ticket Triage API",
    version="0.1.0",
)

# @app.middleware("http")
# async def trace_request(request: Request, call_next):

#     trace_id = uuid4().hex

#     request.state.trace_id = trace_id

#     started = time.perf_counter()

#     try:
#         response = await call_next(request)

#     except Exception as exc:

#         audit_event(
#             "http_request_failed",
#             trace_id=trace_id,
#             error_type=type(exc).__name__,
#         )

#         raise

#     response.headers["X-Trace-ID"] = trace_id

#     audit_event(
#         "http_request_completed",
#         trace_id=trace_id,
#         method=request.method,
#         path=request.url.path,
#         http_status=response.status_code,
#         latency_ms=round(
#             (time.perf_counter() - started) * 1000,
#             2,
#         ),
#     )

#     return response

@app.middleware("http")
async def trace_request(request: Request, call_next):

    trace_id = uuid4().hex
    request.state.trace_id = trace_id

    token = trace_context.set(trace_id)

    started = time.perf_counter()

    try:
        response = await call_next(request)

        response.headers["X-Trace-ID"] = trace_id

        audit_event(
            "http_request_completed",
            trace_id=trace_id,
            method=request.method,
            path=request.url.path,
            http_status=response.status_code,
            latency_ms=round(
                (time.perf_counter() - started) * 1000,
                2,
            ),
        )

        return response

    except Exception as exc:

        audit_event(
            "http_request_failed",
            trace_id=trace_id,
            error_type=type(exc).__name__,
        )

        raise

    finally:
        trace_context.reset(token)

# classifier = RuleBasedClassifier()
classifier = create_classifier(
    engine=os.getenv("TRIAGE_ENGINE", "rule"),
    model=os.getenv(
        "TRIAGE_MODEL",
        "qwen3:4b-instruct",
    ),
    prompt_version=os.getenv(
        "TRIAGE_PROMPT_VERSION",
        "v2.2.0",
    ),
)

# Endpoints

@app.get("/healthz", response_model=HealthResponse)
def health_check() -> HealthResponse:

    return HealthResponse(status="ok")


# @app.post("/v1/triage", response_model=TriageResult)
# def classify_ticket(request: TriageRequest) -> TriageResult:

#     return classifier.classify(
#         request.ticket,
#         request.context,
#     )

@app.post("/v1/triage", response_model=TriageResult)
def classify_ticket(
    request: Request,
    payload: TriageRequest,
) -> TriageResult:

    result = classifier.classify(
        payload.ticket,
        payload.context,
    )

    audit_event(
        "triage_completed",
        trace_id=request.state.trace_id,
        classifier=type(classifier).__name__,
        status=result.status.value,
        attempts=result.attempts,
        latency_seconds=result.latency_seconds,
        requires_human_escalation=(
            result.requires_human_escalation
        ),
        corrections_count=len(result.corrections),
        errors_count=len(result.errors),
    )

    return result

@app.get("/v1/metadata")
def get_metadata():

    if isinstance(classifier, RuleBasedClassifier):
        return {
            "engine": "rule",
            "classifier": type(classifier).__name__,
            "model": None,
            "prompt_version": None,
        }

    if isinstance(classifier, HybridClassifier):
        engine = "hybrid"
        llm = classifier.classifier

    elif isinstance(classifier, TicketClassifier):
        engine = "llm"
        llm = classifier

    else:
        raise RuntimeError("Unknown classifier backend")

    return {
        "engine": engine,
        "classifier": type(classifier).__name__,
        "model": llm.client.model,
        "prompt_version": llm.prompt_version,
        "prompt_hash": llm.prompt.template_hash,
        "config_hash": llm.config.config_hash,
        "temperature": llm.temperature,
        "max_tokens": llm.max_tokens,
        "max_attempts": llm.max_attempts,
    }