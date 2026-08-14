# Cold Long Context Stress Addendum

Generated: 2026-08-14T12:46:58

| Case | OK | Wall s | Prompt tokens | Cached tokens | Notes |
|---|---:|---:|---:|---:|---|
| cold_8k | True | 1.344 | 16348 | 0 | latency=1.315s status=200 |
| cold_16k | False | 0.117 |  |  | latency=0.089s status=500 |
| cold_25k | False | 0.152 |  |  | latency=0.123s status=500 |
| cold_29k | False | 0.174 |  |  | latency=0.146s status=500 |
| cold_admission_5x_29k | True | 0.750 | 0 | 0 | ok 0/5; statuses=[500, 500, 500, 500, 500]; latencies=0.44,0.16,0.43,0.70,0.70 |

## Interpretation

- These prompts deliberately differ from the first token, so cached prompt tokens should remain zero for the cold curve.
- This separates real cold prefill cost from the previous prefix-cache-positive experiment.
- The 5x cold near-max case tests whether the 24GB KV budget admits or rejects/queues workloads near the reported full-length capacity boundary.

Raw JSON: `/root/autodl-tmp/fd_advanced/results/cold_long_context_stress_20260814T124658Z.json`
