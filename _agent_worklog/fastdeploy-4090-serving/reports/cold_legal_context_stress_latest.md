# Cold Legal Long Context Stress

Generated: 2026-08-14T12:49:26

| Case | OK | Wall s | Prompt tokens | Cached tokens | Notes |
|---|---:|---:|---:|---:|---|
| cold_8k | True | 0.685 | 7947 | 0 | latency=0.654s status=200 |
| cold_16k | True | 1.167 | 16108 | 0 | latency=1.139s status=200 |
| cold_24k | True | 1.871 | 24148 | 0 | latency=1.852s status=200 |
| cold_30k | True | 2.469 | 30178 | 0 | latency=2.436s status=200 |
| cold_admission_4x_28k | True | 8.337 | 27746 | 0 | ok 4/4; statuses=[200, 200, 200, 200]; latencies=8.29,4.27,6.08,8.30 |
| cold_admission_5x_28k | True | 10.474 | 27746 | 0 | ok 5/5; statuses=[200, 200, 200, 200, 200]; latencies=4.34,6.13,10.37,8.51,10.44 |

## Interpretation

- This is the corrected cold-prefill curve after calibrating actual tokenizer length from the failed max-context probes.
- Each prompt starts with a unique tag, so prompt-cache hits should be zero unless the engine reuses unrelated substrings, which would be unexpected.
- 4x and 5x near-max admission compare behavior around the engine-reported full-length capacity boundary.

Raw JSON: `/root/autodl-tmp/fd_advanced/results/cold_legal_context_stress_20260814T124926Z.json`
