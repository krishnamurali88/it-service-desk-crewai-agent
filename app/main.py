"""FastAPI service: /chat plus health probes and Prometheus metrics."""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config import get_settings
from . import observability as obs

# CrewAI's own telemetry would call home; observability here is ours.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")

settings = get_settings()
obs.setup_logging(settings)
obs.setup_tracing(settings)
log = logging.getLogger("app")

from .crew import DeskCrew  # noqa: E402  (after tracing so instrumentors see crewai imports)
from .knowledge_base import KnowledgeBase  # noqa: E402
from .memory import ConversationMemory  # noqa: E402
from .ticketing import TicketService  # noqa: E402

kb = KnowledgeBase(settings)
memory = ConversationMemory(settings)
desk = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global desk
    if not os.environ.get(settings.api_key_env):
        log.warning("%s is not set; LLM calls will fail", settings.api_key_env)
    kb.load()
    desk = DeskCrew(settings, kb, TicketService(settings))
    log.info("Ready: model=%s ticket_backend=%s", settings.model_id, settings.ticket_backend)
    yield


app = FastAPI(title="IT Service Desk (CrewAI)", lifespan=lifespan)
obs.instrument_app(app)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    user_id: str = ""


class ChatResponse(BaseModel):
    status: str
    response: str
    session_id: str
    # Diagnostics consumed by evals/run_evals.py; the UI ignores them.
    tool_calls: list[dict] = []
    usage: dict = {}
    # Diagnostics consumed by evals/run_evals.py; the UI ignores them.
    tool_calls: list[dict] = []
    usage: dict = {}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # Sync endpoint: FastAPI runs it in a worker thread, so the blocking crew does not stall the loop.
    session_id = req.session_id or str(uuid.uuid4())
    obs.IN_FLIGHT.inc()
    started = time.perf_counter()
    outcome = "success"
    try:
        result = desk.run(req.message, memory.history(session_id), session_id, req.user_id)
        if not result.response:
            outcome = "empty"
            raise HTTPException(502, "The agent returned an empty response")
        memory.append(session_id, req.message, result.response)
        return ChatResponse(status="success", response=result.response, session_id=session_id,
                            tool_calls=result.tool_calls, usage=result.usage)
    except HTTPException:
        raise
    except Exception:
        outcome = "error"
        log.exception("Chat failed", extra={"session_id": session_id})
        raise HTTPException(500, "The agent failed to process the request")
    finally:
        obs.IN_FLIGHT.dec()
        obs.REQUESTS.labels(outcome).inc()
        obs.REQUEST_LATENCY.observe(time.perf_counter() - started)
        log.info("chat finished", extra={"session_id": session_id, "outcome": outcome})


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz(response: Response) -> dict:
    ready = kb.ready and desk is not None and memory.ping()
    if not ready:
        response.status_code = 503
    return {"status": "ready" if ready else "not_ready"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
