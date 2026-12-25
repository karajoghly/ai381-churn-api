"""A tiny OpenAI-compatible server for tests. It is NOT a language model.

It copies the most relevant sentence of the context, or fills in the churn tool with
regular expressions. It checks the plumbing only: its scores say nothing about quality.

    uvicorn tests.fake_llm:app --port 8001
"""

import json
import re

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from src.agent.text import normalize

app = FastAPI()


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}", normalize(text)))


def _tool_args(text: str) -> dict:
    t = normalize(text)

    def num(pattern: str) -> float:
        match = re.search(pattern, t)
        return float(match.group(1)) if match else 0

    contract = "two-year" if "two-year" in t else "one-year" if "one-year" in t else None
    return {
        "tenure_months": int(num(r"(\d+) (?:months|اشهر)")),
        "monthly_fee": num(r"([\d.]+) (?:jod|دينار)"),
        "contract": contract or "month-to-month",
        "internet_service": "dsl" if "dsl" in t else "fiber",
        "support_calls": int(num(r"(\d+) (?:support call|مرات)")),
    }


def _reply(body: dict) -> dict:
    last = body["messages"][-1]
    if "response_format" in body:
        return {"content": '{"correctness": 2, "faithfulness": 2, "language": 1}'}
    if last["role"] == "tool":
        data = json.loads(last["content"])
        return {"content": f"The churn risk is {data['churn_probability_percent']}%."}
    context, _, question = last["content"].partition("</context>")
    if body.get("tools") and len(re.findall(r"\d+", question)) >= 3:
        call = {"name": "predict_churn", "arguments": json.dumps(_tool_args(question))}
        return {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": call}]}
    lines = [ln[2:] for ln in context.splitlines() if ln.startswith("- ")]
    if not lines or not question:
        return {"content": "I do not know."}
    return {"content": max(lines, key=lambda ln: len(_words(ln) & _words(question)))}


@app.get("/health")
def health():
    return {}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    message = {"role": "assistant", **_reply(body)}
    usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    if not body.get("stream"):
        return {"choices": [{"index": 0, "message": message}], "usage": usage}

    def events():
        for word in message["content"].split()[:20]:
            yield f"data: {json.dumps({'choices': [{'delta': {'content': word + ' '}}]})}\n\n"
        yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\ndata: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
