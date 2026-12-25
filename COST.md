# Cost

Only the LLM runs on Azure (Container Apps, Consumption plan). The agent, the churn API,
MLflow, Prometheus and Grafana run on the laptop.

## LLM: laptop vs Container Apps

<!-- benchmark:start -->
Not measured yet. Run both benchmarks (see LAB6.md), then `python -m bench.benchmark table`.
<!-- benchmark:end -->

## How the cost per million tokens is calculated

```
USD per second = 2 vCPU x 0.000024 + 4 GiB x 0.000003 = 0.00006     (0.216 USD per hour)
USD per 1M output tokens = USD per second / (tokens per second) x 1,000,000
```

- Prices: pay-as-you-go, active usage, USD. They depend on the region, so check the
  [pricing page](https://azure.microsoft.com/pricing/details/container-apps/) and set
  `ACA_USD_PER_VCPU_SECOND` and `ACA_USD_PER_GIB_SECOND` if yours are different.
- We pay for time, not for tokens. A slow or idle replica makes each token more expensive,
  and more tokens per second from parallel requests makes each token cheaper.
- The figure assumes a busy replica. Cold starts and the wait before scaling to zero are
  billed too, so real low traffic costs more per token than the table shows.
- Laptop cost is electricity only: `--laptop-watts` and `--usd-per-kwh` in the table command.

## Free grant and limits

The first 180,000 vCPU-seconds and 360,000 GiB-seconds of each month are free per
subscription. With 2 vCPUs and 4 GiB both run out at the same point: 90,000 seconds, or
**25 hours** of a running replica per month.

| Case | Running hours per month | Billed hours | USD per month |
|---|---:|---:|---:|
| Lab use, scale to zero | up to 25 | 0 | 0.00 |
| 2 hours per day | 60 | 35 | 7.56 |
| Always on (min replicas = 1, always busy) | 730 | 705 | 152.28 |

What keeps the cost down: scale to zero, at most 1 replica, an API key on the endpoint,
a 600-character input limit, a cap on output tokens, and Qwen3 thinking turned off.

Delete everything after grading: `az group delete -n rg-ai381-lab6`
