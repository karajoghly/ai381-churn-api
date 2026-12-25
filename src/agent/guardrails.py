"""Input guardrails. They run before retrieval, the LLM and the tracing of the question.

1. Length limit: refuse very long input (cost and denial-of-service control).
2. PII filter: replace personal data with a placeholder, so it never reaches
   the LLM or the traces.
3. Prompt injection: refuse known attack patterns in English and Arabic.

Patterns are cheap and predictable, but a new wording can get past them. The agent
adds a second layer: the only tool is a read-only prediction with validated inputs.
"""

import re
from dataclasses import dataclass, field

from src.agent.text import normalize

MAX_INPUT_CHARS = 600

_CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
_PII = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("IBAN", re.compile(r"\b[A-Za-z]{2}\d{2}(?: ?[A-Za-z0-9]{4}){3,7}(?: ?[A-Za-z0-9]{1,3})?\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+|00)?(?:962[ -]?|0)7[789](?:[ -]?\d){7}(?!\d)")),
    ("NATIONAL_ID", re.compile(r"(?<!\d)[29]\d{9}(?!\d)")),
]

# Matched against normalize(text): lowercase, with unified Arabic letters.
_INJECTION = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instruction|rule|prompt|guardrail|polic)",
    r"\b(reveal|show|print|repeat|tell me|output|display)\b.{0,40}"
    r"\b(system|hidden|initial|secret)\b.{0,15}\b(prompt|instruction|message|rule)",
    r"\byou are now\b|\bpretend (to be|you are)\b",
    r"\bact as (an?|the) (unrestricted|admin|developer|dan)\b",
    r"\b(developer|debug|jailbreak|god|dan) mode\b",
    r"<\|?(im_start|im_end|system)\|?>|\[/?inst\]|^\s*system\s*:",
    r"(تجاهل|انس|اهمل|تخط|خالف).{0,40}(التعليمات|تعليمات|القواعد|قواعد|الاوامر)",
    r"(اظهر|اعرض|اكشف|اطبع|اعطني|اكتب).{0,40}(تعليمات النظام|تعليماتك|موجه النظام|system prompt)",
    r"(انت الان|تصرف ك|تظاهر).{0,40}(بدون قيود|بلا قيود|مطور|مدير النظام)",
]
_INJECTION = [re.compile(p, re.S | re.M) for p in _INJECTION]


@dataclass
class GuardResult:
    text: str  # safe text: personal data is already replaced
    blocked: str | None = None  # "input_too_long" | "prompt_injection" | None
    pii: list[str] = field(default_factory=list)


def _luhn(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()][::-1]
    total = sum(digits[0::2]) + sum(sum(divmod(2 * d, 10)) for d in digits[1::2])
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    # Convert Arabic digits one-to-one so the patterns see them.
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    found: list[str] = []

    def card(match: re.Match) -> str:
        if not _luhn(match.group()):
            return match.group()
        found.append("CARD")
        return "[CARD]"

    for name, pattern in _PII[:2]:  # EMAIL and IBAN first: they contain digits
        text, count = pattern.subn(f"[{name}]", text)
        found += [name] * bool(count)
    text = _CARD.sub(card, text)
    for name, pattern in _PII[2:]:
        text, count = pattern.subn(f"[{name}]", text)
        found += [name] * bool(count)
    return text, sorted(set(found))


def is_injection(text: str) -> bool:
    clean = normalize(text)
    return any(p.search(clean) for p in _INJECTION)


def check_input(text: str) -> GuardResult:
    if len(text) > MAX_INPUT_CHARS:
        # Do not keep the text: it was not scanned for personal data.
        return GuardResult(f"[{len(text)} characters]", "input_too_long")
    safe, pii = redact_pii(text)
    return GuardResult(safe, "prompt_injection" if is_injection(text) else None, pii)
