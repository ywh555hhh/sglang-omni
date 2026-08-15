# Speculative Decoding Decision Table

| Workload | Best same-concurrency variant | Speedup vs baseline | Latency tradeoff | Acceptance behavior | Recommendation |
| --- | --- | --- | --- | --- | --- |
| code | ngram k=4 c=1 | 0.994x | p95 E2E worse (2.828s vs 2.811s) | acceptance_rate unavailable in current telemetry | avoid by default |
| rag | ngram k=4 c=16 | 1.073x | p95 E2E improved (4.577s vs 4.816s) | acceptance_rate unavailable in current telemetry | enable for this measured shape |
| qa | ngram k=4 c=1 | 1.029x | p95 E2E improved (2.703s vs 2.759s) | acceptance_rate unavailable in current telemetry | only test first |

## Notes

- Speedup is compared against the baseline row with the same workload and concurrency.
- Acceptance rate is marked unknown because it was not exposed in vLLM response metadata or captured server metrics; do not infer it from throughput.
- MTP generic `method=mtp` failed validation in vLLM 0.10.2 for Qwen3-4B, so the measured speculative variants are ngram/prompt-lookup fallback rows.
- This table is specific to RTX 4090, Qwen3-4B, vLLM 0.10.2, and the prompts in this run.
