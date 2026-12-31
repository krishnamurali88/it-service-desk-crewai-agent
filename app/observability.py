"""Observability: JSON logs with trace correlation, Prometheus metrics, OpenTelemetry traces."""

import json
import logging
import sys
import time

from opentelemetry import trace
from prometheus_client import Counter, Gauge, Histogram

from .config import Settings

log = logging.getLogger(__name__)

# ---- Prometheus metrics (scraped from /metrics) ---------------------------------

REQUESTS = Counter("itsd_chat_requests_total", "Chat requests", ["outcome"])
REQUEST_LATENCY = Histogram(
    "itsd_chat_duration_seconds", "End-to-end chat latency",
    buckets=(1, 2, 5, 10, 20, 30, 60, 120),
)
IN_FLIGHT = Gauge("itsd_chat_in_flight", "Chat requests currently being processed")
TOOL_CALLS = Counter("itsd_tool_calls_total", "Agent tool calls", ["tool", "outcome"])
TOOL_LATENCY = Histogram(
    "itsd_tool_duration_seconds", "Tool call latency", ["tool"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
TICKETS = Counter("itsd_tickets_created_total", "Tickets created", ["priority", "backend"])
LLM_TOKENS = Counter("itsd_llm_tokens_total", "LLM tokens consumed", ["model", "type"])
KB_INDEX_CHUNKS = Gauge("itsd_kb_index_chunks", "Chunks in the loaded knowledge base index")


def record_tool(tool: str, outcome: str, started: float) -> None:
    TOOL_CALLS.labels(tool, outcome).inc()
    TOOL_LATENCY.labels(tool).observe(time.perf_counter() - started)


# ---- Logging ---------------------------------------------------------------------

class JsonFormatter(logging.Formatter):
    """One JSON object per line, carrying the active trace/span ids for log-trace correlation."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            entry["trace_id"] = format(ctx.trace_id, "032x")
            entry["span_id"] = format(ctx.span_id, "016x")
        for key in ("session_id", "ticket_id", "outcome"):
            if hasattr(record, key):
                entry[key] = getattr(record, key)
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup_logging(settings: Settings) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(settings.log_level)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)  # /metrics + probes are noisy


# ---- Tracing ---------------------------------------------------------------------

def setup_tracing(settings: Settings) -> None:
    """Configure OTLP export and auto-instrument CrewAI, LangChain and LiteLLM (LLM calls)."""
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": settings.service_name,
                "deployment.environment": settings.environment,
            }
        )
    )
    if settings.otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        log.info("OTLP trace export enabled -> %s", settings.otlp_endpoint)
    else:
        log.info("OTEL_EXPORTER_OTLP_ENDPOINT not set; spans are created but not exported")
    trace.set_tracer_provider(provider)

    # Each instrumentor is optional: a version mismatch must never stop the service.
    instrumentors = [
        ("openinference.instrumentation.crewai", "CrewAIInstrumentor"),
        ("openinference.instrumentation.langchain", "LangChainInstrumentor"),
        ("openinference.instrumentation.litellm", "LiteLLMInstrumentor"),
    ]
    for module_name, class_name in instrumentors:
        try:
            module = __import__(module_name, fromlist=[class_name])
            getattr(module, class_name)().instrument(tracer_provider=provider)
        except Exception:
            log.warning("Could not enable %s", class_name, exc_info=True)


def instrument_app(app) -> None:
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,readyz,metrics")
    except Exception:
        log.warning("Could not instrument FastAPI", exc_info=True)


def tracer() -> trace.Tracer:
    return trace.get_tracer("it-service-desk")
