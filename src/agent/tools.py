"""The agent's only tool: POST /predict on the churn API from Labs 2 and 3."""

import os
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.agent.text import normalize, numbers
from src.features import CONTRACT_VALUES, INTERNET_SERVICE_VALUES


class ChurnArgs(BaseModel):
    """Same limits as the API, checked before the call."""

    model_config = ConfigDict(extra="forbid")

    tenure_months: int = Field(ge=0, le=600, description="Months as a customer")
    monthly_fee: float = Field(ge=0, le=10_000, description="Monthly fee in JOD")
    contract: Literal[CONTRACT_VALUES] = Field(
        description="عقد شهري = month-to-month, عقد سنة = one-year, عقد سنتين = two-year"
    )
    internet_service: Literal[INTERNET_SERVICE_VALUES] = Field(
        description="فايبر = fiber, بدون إنترنت = none"
    )
    support_calls: int = Field(ge=0, le=100, description="Number of support calls")


TOOL_NAME = "predict_churn"
TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Predict the churn probability of ONE customer. Use it only when the "
        "user gives the customer's tenure, monthly fee, contract, internet service and "
        "support calls.",
        "parameters": ChurnArgs.model_json_schema(),
    },
}

_WORDS = {
    "contract": {
        "month-to-month": [
            "month-to-month",
            "month to month",
            "عقد شهري",
            "عقده شهري",
        ],
        "one-year": ["one-year", "one year", "1-year", "1 year", "12-month", "سنه", "سنوي"],
        "two-year": ["two-year", "two year", "2-year", "2 year", "24-month", "سنتين", "سنتان"],
    },
    "internet_service": {
        "fiber": ["fiber", "fibre", "فايبر", "الياف"],
        "dsl": ["dsl"],
        "none": ["no internet", "without internet", "none", "بدون انترنت", "بلا انترنت"],
    },
}


def ungrounded(args: ChurnArgs, question: str) -> list[str]:
    """Fields the LLM filled in although the user never gave them.

    A small model likes to complete missing arguments with invented values, and the
    prediction would then look real. Zero can be written in words ("no calls").
    """
    text, given = normalize(question), numbers(question)
    missing = [
        name
        for name in ("tenure_months", "monthly_fee", "support_calls")
        if float(getattr(args, name)) not in given
        and not (name == "support_calls" and args.support_calls == 0 and _no_calls(text))
        and not (name == "tenure_months" and args.tenure_months / 12 in given)
    ]
    for name, values in _WORDS.items():
        if not any(word in text for word in values[getattr(args, name)]):
            missing.append(name)
    return missing


def _no_calls(text: str) -> bool:
    return any(w in text for w in ("no support call", "never called", "لم يتصل", "بدون مكالمات"))


def looks_like_prediction(question: str) -> bool:
    """At least two numbers, plus a contract or an internet service."""
    text = normalize(question)
    words = [w for values in _WORDS.values() for ws in values.values() for w in ws]
    return len(numbers(question)) >= 2 and any(w in text for w in words)


def call_predict(args: ChurnArgs, base_url: str | None = None) -> dict:
    url = (base_url or os.getenv("CHURN_API_URL", "http://localhost:8000")).rstrip("/")
    response = httpx.post(f"{url}/predict", json=args.model_dump(), timeout=15)
    response.raise_for_status()
    result = response.json()
    percent = round(result["churn_probability"] * 100, 1)
    return {
        "churn_probability_percent": percent,
        "risk": "high" if percent >= 50 else "low",
        "model_version": result["model_version"],
    }
