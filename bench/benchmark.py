"""Benchmark an OpenAI-compatible LLM server, then build the laptop vs cloud table.

    python -m bench.benchmark run --label laptop --base-url http://localhost:8001/v1
    python -m bench.benchmark run --label aca    --base-url https://<app>/v1      # uses LLM_API_KEY
    python -m bench.benchmark table                # writes reports/benchmark.md and COST.md

TTFT = time from sending the request to the first generated text (streaming).
tokens/s = all output tokens / wall-clock time of the whole batch, so it includes queueing.
"""

import argparse
import json
import os
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "benchmark"

# Azure Container Apps, Consumption plan, active usage, pay-as-you-go, USD.
# Check your region: https://azure.microsoft.com/pricing/details/container-apps/
USD_PER_VCPU_SECOND = float(os.getenv("ACA_USD_PER_VCPU_SECOND", "0.000024"))
USD_PER_GIB_SECOND = float(os.getenv("ACA_USD_PER_GIB_SECOND", "0.000003"))
VCPU, GIB = 2, 4

PROMPTS = [
    "Explain in simple words what customer churn is.",
    "Write a short welcome message for a new internet customer.",
    "List five reasons why customers cancel a subscription.",
    "اشرح بكلمات بسيطة ما هو الذكاء الاصطناعي.",
]


def one_request(client, base_url, model, prompt, max_tokens, extra) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    start, first, usage = time.perf_counter(), None, None
    with client.stream("POST", f"{base_url}/chat/completions", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("choices") and first is None:
                delta = event["choices"][0].get("delta", {})
                if delta.get("content") or delta.get("reasoning"):
                    first = time.perf_counter()
            usage = event.get("usage") or usage
    if first is None or not usage:
        raise RuntimeError("the server returned no text or no token usage")
    return {
        "ttft_s": first - start,
        "total_s": time.perf_counter() - start,
        "output_tokens": usage["completion_tokens"],
    }


def run(args) -> None:
    key = os.getenv("LLM_API_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    default_extra = '{"chat_template_kwargs": {"enable_thinking": false}}'
    extra = json.loads(os.getenv("LLM_EXTRA_BODY", default_extra))
    base_url = args.base_url.rstrip("/")
    levels = []
    with httpx.Client(timeout=600, headers=headers) as client:

        def call(i: int, tokens: int = args.max_tokens) -> dict:
            prompt = PROMPTS[i % len(PROMPTS)]
            return one_request(client, base_url, args.model, prompt, tokens, extra)

        print("Warm-up request (not counted; on Azure it includes the cold start)...")
        start = time.perf_counter()
        call(0, 8)
        warmup = time.perf_counter() - start
        for concurrency in (1, 4):
            start = time.perf_counter()
            with ThreadPoolExecutor(concurrency) as pool:
                rows = list(pool.map(call, range(args.requests)))
            wall = time.perf_counter() - start
            ttft = sorted(r["ttft_s"] for r in rows)
            levels.append(
                {
                    "concurrency": concurrency,
                    "requests": len(rows),
                    "ttft_median_s": round(statistics.median(ttft), 3),
                    "ttft_max_s": round(ttft[-1], 3),
                    "tokens_per_s": round(sum(r["output_tokens"] for r in rows) / wall, 2),
                    "output_tokens": sum(r["output_tokens"] for r in rows),
                    "wall_s": round(wall, 2),
                }
            )
            print(levels[-1])
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = {
        "label": args.label,
        "model": args.model,
        "backend": args.backend,
        "client": platform.platform(),
        "date_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
        "max_tokens": args.max_tokens,
        "warmup_s": round(warmup, 1),
        "levels": levels,
    }
    (RESULTS / f"{args.label}.json").write_text(json.dumps(data, indent=2))
    print(f"Saved reports/benchmark/{args.label}.json")


def aca_usd_per_second() -> float:
    return VCPU * USD_PER_VCPU_SECOND + GIB * USD_PER_GIB_SECOND


def usd_per_million(tokens_per_s: float, usd_per_second: float) -> float:
    return usd_per_second / tokens_per_s * 1_000_000


def table(args) -> None:
    laptop_rate = None
    if args.laptop_watts and args.usd_per_kwh:
        laptop_rate = args.laptop_watts / 1000 * args.usd_per_kwh / 3600
    lines = [
        "| Where | Server | Concurrency | TTFT median (s) | TTFT max (s) | Tokens/s | "
        "USD per 1M output tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "laptop": "Laptop",
        "codespace": "GitHub Codespace",
        "aca": f"Container Apps ({VCPU} vCPU, {GIB} GiB)",
    }
    files = [RESULTS / f"{name}.json" for name in names]
    for path in files:
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        rate = {"aca": aca_usd_per_second(), "laptop": laptop_rate}.get(data["label"])
        for lv in data["levels"]:
            cost = "n/a" if rate is None else f"{usd_per_million(lv['tokens_per_s'], rate):.2f}"
            lines.append(
                f"| {names[data['label']]} | {data['backend']} | {lv['concurrency']} | "
                f"{lv['ttft_median_s']} | {lv['ttft_max_s']} | {lv['tokens_per_s']} | {cost} |"
            )
    if len(lines) == 2:
        raise SystemExit("No benchmark results yet")
    text = "\n".join(lines)
    (ROOT / "reports" / "benchmark.md").write_text(f"# LLM benchmark\n\n{text}\n")
    cost_file = ROOT / "COST.md"
    before, rest = cost_file.read_text().split("<!-- benchmark:start -->")
    after = rest.split("<!-- benchmark:end -->")[1]
    cost_file.write_text(f"{before}<!-- benchmark:start -->\n{text}\n<!-- benchmark:end -->{after}")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--label", required=True, choices=["laptop", "codespace", "aca"])
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default=os.getenv("LLM_MODEL", "qwen3-0.6b"))
    p.add_argument("--backend", default="vLLM")
    p.add_argument("--requests", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=64)
    p.set_defaults(func=run)
    p = sub.add_parser("table")
    p.add_argument("--laptop-watts", type=float, help="average power draw during the benchmark")
    p.add_argument("--usd-per-kwh", type=float, help="your electricity price")
    p.set_defaults(func=table)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
