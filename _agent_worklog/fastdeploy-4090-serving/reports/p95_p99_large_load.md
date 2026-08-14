# P95/P99 Large-Load Tail Latency Benchmarks

- Raw JSON: `/root/autodl-tmp/fd_prefix_chunk_ab/results/p95_p99_large_load.json`.
- Environment: FastDeploy WINT4 ERNIE-4.5-21B-A3B-Paddle on RTX 4090.
- Prefix tail test: 30K shared prefix; prefix ON uses 100 repeated hot-prefix requests, prefix OFF uses 60 cold-style requests.
- Chunked tail test: prefix cache disabled; one long request plus 8/16/24 concurrent short requests for 10 trials each.

## Prefix Cache Tail Latency
| Variant | n | ok_n | p50_s | p95_s | p99_s | max_s | avg_cached_tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefix_on | 100 | 100 | 0.2268 | 0.2483 | 0.2557 | 0.259 | 28800.0 |
| prefix_off | 60 | 60 | 2.3526 | 2.3759 | 2.3899 | 2.3999 | 0.0 |

## Chunked Prefill Mixed-Load Short-Request Tail Latency
| Variant | short_n | samples | p50_s | p95_s | p99_s | max_s | fail_n |
|---|---:|---:|---:|---:|---:|---:|---:|
| chunk_on | 8 | 80 | 2.258 | 2.3186 | 2.3321 | 2.3359 | 0 |
| chunk_on | 16 | 160 | 2.3659 | 2.5207 | 2.542 | 2.5508 | 0 |
| chunk_on | 24 | 240 | 2.4603 | 2.6883 | 2.7163 | 2.7485 | 0 |
| chunk_on | all | 480 | 2.3678 | 2.6709 | 2.7035 | 2.7485 | 0 |
| chunk_off | 8 | 80 | 2.2633 | 2.3309 | 2.345 | 2.3493 | 0 |
| chunk_off | 16 | 160 | 2.3495 | 2.4932 | 2.5004 | 2.5024 | 0 |
| chunk_off | 24 | 240 | 2.4413 | 2.6677 | 2.6817 | 2.6932 | 0 |
| chunk_off | all | 480 | 2.3534 | 2.642 | 2.6763 | 2.6932 | 0 |

## Interpretation
- P95/P99 turns the Prefix Cache result from a single best-case speedup into a tail-latency story under repeated hot-prefix traffic.
- The mixed-load chunked-prefill table is the stronger fairness test: if chunking helps admission, short-request p95/p99 should improve under 8/16/24-way insertion while a long prefill is running.
- If the chunk ON/OFF tails remain close, that is still useful evidence: on this single 4090 and request shape, chunked prefill is mechanism-correct but not a visible tail-latency win.
