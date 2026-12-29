import json
import logging

from datetime import datetime, timezone


import time

from contextvars import ContextVar
from contextlib import contextmanager

trace_context = ContextVar(
    "trace_id",
    default=None,
)

logger = logging.getLogger("uvicorn.error.ticket_triage")


def audit_event(event: str, **fields):

    record = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "event": event,
        **fields,
    }

    logger.info(json.dumps(record))


def audit_trace_event(event: str, **fields):

    trace_id = trace_context.get()

    if trace_id is not None:
        audit_event(
            event,
            trace_id=trace_id,
            **fields,
        )


@contextmanager
def trace_model_attempt(attempt: int):

    started = time.perf_counter()

    audit_trace_event(
        "llm_attempt_started",
        attempt=attempt,
    )

    try:
        yield

    except Exception as exc:

        audit_trace_event(
            "llm_attempt_failed",
            attempt=attempt,
            error_type=type(exc).__name__,
            latency_seconds=time.perf_counter() - started,
        )

        raise

    else:

        audit_trace_event(
            "llm_attempt_completed",
            attempt=attempt,
            latency_seconds=time.perf_counter() - started,
        )