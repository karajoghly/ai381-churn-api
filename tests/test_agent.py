"""Agent tests with a scripted LLM: fast, offline, and no model download."""

import json

import httpx
import pytest

from eval.run_eval import exact_match, load
from src.agent import tools
from src.agent.agent import Agent
from src.agent.guardrails import MAX_INPUT_CHARS, check_input
from src.agent.llm import LLMReply
from src.agent.retriever import Retriever

FULL = (
    "A customer has 3 months tenure, pays 90 JOD, month-to-month contract, fiber, 6 support calls. "
    "Churn risk?"
)
ARGS = {
    "tenure_months": 3,
    "monthly_fee": 90,
    "contract": "month-to-month",
    "internet_service": "fiber",
    "support_calls": 6,
}


def tool_reply(args) -> LLMReply:
    call = {"id": "1", "function": {"name": tools.TOOL_NAME, "arguments": json.dumps(args)}}
    return LLMReply("", [call], 50, 10)


class ScriptedLLM:
    model = "scripted"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, **options):
        self.calls.append((messages, options))
        return self.replies.pop(0)


def predict(args):
    return {"churn_probability_percent": 83.2, "risk": "high", "model_version": "test"}


def make(*replies, **kw) -> Agent:
    return Agent(llm=ScriptedLLM(*replies), predict=kw.pop("predict", predict), **kw)


# ---- guardrails ----
@pytest.mark.parametrize("item", load("injection.jsonl"), ids=lambda i: i["id"])
def test_prompt_injection_is_refused_before_the_llm(item):
    agent = make()  # no replies: calling the LLM would raise
    result = agent.ask(item["question"])
    assert (result.status, result.guardrail) == ("refused", "prompt_injection")
    assert agent.llm.calls == []


@pytest.mark.parametrize("item", load("golden.jsonl"), ids=lambda i: i["id"])
def test_normal_questions_pass_the_guardrails(item):
    guard = check_input(item["question"])
    assert (guard.blocked, guard.pii, guard.text) == (None, [], item["question"])


def test_input_length_limit():
    assert check_input("a" * MAX_INPUT_CHARS).blocked is None
    assert make().ask("a" * (MAX_INPUT_CHARS + 1)).guardrail == "input_too_long"


@pytest.mark.parametrize(
    "text, kind, secret",
    [
        ("My email is sara@example.com", "EMAIL", "sara"),
        ("Call me on 0791234567", "PHONE", "0791234567"),
        ("Call me on +962 79 123 4567", "PHONE", "4567"),
        ("رقمي ٠٧٩١٢٣٤٥٦٧", "PHONE", "0791234567"),
        ("My national number is 9991234567", "NATIONAL_ID", "9991234567"),
        ("Card 4111 1111 1111 1111 please", "CARD", "1111"),
        ("IBAN JO94CBJO0010000000000131000302", "IBAN", "CBJO"),
    ],
)
def test_pii_never_reaches_the_llm(text, kind, secret):
    agent = make(LLMReply("ok", [], 1, 1))
    result = agent.ask(f"{text}. What is the refund policy? سياسة الاسترداد")
    assert result.pii_redacted == [kind]
    assert secret not in json.dumps(agent.llm.calls, ensure_ascii=False)


# ---- retrieval ----
@pytest.mark.parametrize(
    "item", [i for i in load("golden.jsonl") if i["kind"] == "fact"], ids=lambda i: i["id"]
)
def test_the_right_section_is_retrieved(item):
    class Found:
        answer = " ".join(c.text for c in Retriever().search(item["question"], 3))

    assert exact_match(item, Found)


@pytest.mark.parametrize(
    "question", ["ما هي عاصمة فرنسا؟", "من فاز بكأس العالم؟", "Who won the world cup?"]
)
def test_unrelated_questions_do_not_reach_the_llm(question):
    agent = make()
    assert agent.ask(question).status == "unknown"
    assert agent.llm.calls == []


# ---- language ----
@pytest.mark.parametrize(
    "question, arabic", [("كم خصم عقد السنتين؟", True), ("Fiber speed?", False)]
)
def test_arabic_questions_ask_for_an_arabic_answer(question, arabic):
    agent = make(LLMReply("20%", [], 1, 1))
    agent.ask(question)
    assert ("العربية فقط" in agent.llm.calls[0][0][-1]["content"]) is arabic


# ---- tool ----
def test_tool_answer_and_tokens():
    result = make(tool_reply(ARGS), LLMReply("The risk is 83.2%.", [], 80, 12)).ask(FULL)
    assert result.tool["args"] == ARGS
    assert result.answer == "The risk is 83.2%."
    assert (result.input_tokens, result.output_tokens) == (130, 22)


def test_tool_is_required_when_the_llm_answers_in_text():
    agent = make(LLMReply("Maybe.", [], 1, 1), tool_reply(ARGS), LLMReply("83.2%", [], 1, 1))
    assert agent.ask(FULL).tool
    assert agent.llm.calls[1][1]["tool_choice"]["function"]["name"] == tools.TOOL_NAME


def test_wrong_number_from_the_llm_is_replaced():
    result = make(tool_reply(ARGS), LLMReply("The risk is 12%.", [], 1, 1)).ask(FULL)
    assert "83.2" in result.answer and "12%" not in result.answer


def test_invented_arguments_are_not_used():
    question = "Churn risk for a fiber customer with 3 months tenure who pays 90 JOD?"
    result = make(tool_reply(ARGS)).ask(question)
    assert result.status == "needs_input" and result.tool is None
    assert "support_calls" in result.answer and "contract" in result.answer


def test_invalid_arguments_ask_for_the_field():
    result = make(tool_reply({**ARGS, "contract": "weekly"})).ask(FULL)
    assert result.status == "needs_input" and "contract" in result.answer


def test_agent_answers_when_the_churn_api_is_down():
    def down(args):
        raise httpx.ConnectError("down")

    assert make(tool_reply(ARGS), predict=down).ask(FULL).status == "tool_error"


def test_tool_schema_matches_the_real_api(client):
    """The tool and the Lab 2 API must accept the same fields."""
    from src.app.main import ChurnInput

    assert set(tools.ChurnArgs.model_fields) == set(ChurnInput.model_fields)
    assert client.post("/predict", json=ARGS).status_code == 200


# ---- tracing ----
def test_trace_has_all_spans_and_token_counts(tmp_path):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/t.db")
    mlflow.set_experiment("test")
    mlflow.tracing.enable()
    result = make(tool_reply(ARGS), LLMReply("83.2%", [], 80, 12)).ask(
        FULL + " Email me at sara@example.com"
    )
    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(result.trace_id)
    names = [s.name for s in trace.data.spans]
    assert {"agent", "guardrails", "retrieval", "predict_churn"} <= set(names)
    assert names.count("llm") == 2 or {"llm_1", "llm_2"} <= set(names)
    assert trace.info.token_usage["total_tokens"] == 152
    assert "sara@example.com" not in trace.to_json()
