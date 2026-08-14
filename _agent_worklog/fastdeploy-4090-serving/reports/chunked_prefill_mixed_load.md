# Chunked Prefill Mixed-Load E2E Test

- Prefix cache disabled to isolate chunked prefill scheduling.
- Each trial fires a ~30K-token long request, waits 50ms, then fires a short request.
- Raw JSON: `/root/autodl-tmp/fd_prefix_chunk_ab/results/chunked_prefill_mixed_load.json`.

| Variant | Trial | long_latency_s | long_prompt_tokens | short_latency_s | short_prompt_tokens | short_ok |
|---|---:|---:|---:|---:|---:|---:|
| chunk_on | 1 | 1.8975 | 24014 | 1.848 | 23 | True |
| chunk_on | 2 | 1.8623 | 24014 | 1.8138 | 23 | True |
| chunk_on | 3 | 1.856 | 24014 | 1.7981 | 23 | True |
| chunk_off | 1 | 1.8998 | 24014 | 1.8506 | 23 | True |
| chunk_off | 2 | 1.862 | 24014 | 1.8134 | 23 | True |
| chunk_off | 3 | 1.8531 | 24014 | 1.794 | 23 | True |

## Summary
- `chunk_on` avg_short_latency_s=1.82, avg_long_latency_s=1.8719, startup_s=104.16, log=`/root/autodl-tmp/fd_prefix_chunk_ab/logs/mixed_chunk_on.log`
- `chunk_off` avg_short_latency_s=1.8193, avg_long_latency_s=1.8716, startup_s=106.06, log=`/root/autodl-tmp/fd_prefix_chunk_ab/logs/mixed_chunk_off.log`

## Interpretation
- This tests the intended serving value of chunked prefill: whether long prefill work lets shorter requests enter sooner under mixed load.
