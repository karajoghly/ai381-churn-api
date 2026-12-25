"""HTTP API of the agent: POST /ask, GET /health, GET /metrics."""

import logging
import os
import time
from contextlib import asynccontextmanager

import httpx
import mlflow
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.agent.agent import Agent

logger = logging.getLogger("churn-agent")

TOKENS = Counter("llm_tokens_total", "LLM tokens used by the agent", ["type"])
LATENCY = Histogram(
    "agent_request_duration_seconds",
    "End-to-end latency of /ask",
    buckets=(0.05, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 240),
)
REQUESTS = Counter("agent_requests_total", "Questions by final status", ["status"])
GUARDRAILS = Counter("agent_guardrail_total", "Guardrail hits", ["reason"])
for _type in ("input", "output"):
    TOKENS.labels(_type)  # panels show 0 instead of "No data" before the first question

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if uri := os.getenv("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(uri)
        try:
            mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "lab6-agent"))
        except Exception:
            logger.exception("MLflow is not reachable: tracing is off")
            mlflow.tracing.disable()
    else:
        mlflow.tracing.disable()
    _state["agent"] = Agent()
    yield
    _state.clear()


app = FastAPI(title="Churn RAG agent", lifespan=lifespan)


class Question(BaseModel):
    # The guardrail gives a friendly refusal above 600 characters. This is a hard stop.
    question: str = Field(min_length=1, max_length=20_000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": _state["agent"].llm.model}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/ask")
def ask(body: Question) -> dict:
    start = time.perf_counter()
    try:
        result = _state["agent"].ask(body.question)
    except httpx.HTTPError as exc:
        REQUESTS.labels("llm_error").inc()
        logger.error("LLM call failed: %s", type(exc).__name__)
        raise HTTPException(503, "The language model is not available") from exc
    finally:
        LATENCY.observe(time.perf_counter() - start)
    REQUESTS.labels(result.status).inc()
    TOKENS.labels("input").inc(result.input_tokens)
    TOKENS.labels("output").inc(result.output_tokens)
    if result.guardrail:
        GUARDRAILS.labels(result.guardrail).inc()
    if result.pii_redacted:
        GUARDRAILS.labels("pii_redacted").inc()
    return result.to_dict()
