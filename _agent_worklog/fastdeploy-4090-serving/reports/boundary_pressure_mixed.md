# Prefix Boundary, KV Pressure, and Chunked Prefill High-Concurrency Experiments

- Raw JSON: `/root/autodl-tmp/fd_prefix_chunk_ab/results/boundary_pressure_mixed.json`.
- Environment: FastDeploy WINT4 ERNIE-4.5-21B-A3B-Paddle on RTX 4090.

## 1. Prefix Cache Hit Boundary
| Label | case | ok | latency_s | prompt_tokens | cached_tokens | 64-token aligned | notes |
|---|---|---:|---:|---:|---:|---:|---|
| exact_same_first | exact_same | True | 1.4496 | 17115 | 0 | True |  |
| exact_same_second | exact_same | True | 0.2296 | 17115 | 17088 | True |  |
| same_prefix_suffix_A | suffix_change | True | 0.2656 | 17112 | 17088 | True |  |
| same_prefix_suffix_B | suffix_change | True | 0.237 | 17112 | 17088 | True |  |
| mid_change_warm | mid_change | True | 0.9389 | 17120 | 6592 | True |  |
| mid_change_probe | mid_change | True | 0.9388 | 17121 | 6656 | True | mid-prefix mutation should reduce reuse to prefix before changed token |
| boundary_96_warm | block_boundary | True | 0.0889 | 1840 | 1792 | True |  |
| boundary_96_probe | block_boundary | True | 0.0818 | 1840 | 1792 | True | cached_tokens should move in block-size increments |
| boundary_100_warm | block_boundary | True | 0.0864 | 1917 | 1856 | True |  |
| boundary_100_probe | block_boundary | True | 0.0853 | 1917 | 1856 | True | cached_tokens should move in block-size increments |
| boundary_104_warm | block_boundary | True | 0.1314 | 1993 | 1920 | True |  |
| boundary_104_probe | block_boundary | True | 0.08 | 1993 | 1984 | True | cached_tokens should move in block-size increments |
| boundary_108_warm | block_boundary | True | 0.0869 | 2069 | 2048 | True |  |
| boundary_108_probe | block_boundary | True | 0.0903 | 2069 | 2048 | True | cached_tokens should move in block-size increments |

## 2. KV Cache Pressure / Eviction
| Step | phase | ok | latency_s | prompt_tokens | cached_tokens |
|---|---|---:|---:|---:|---:|
| target_warm | target | True | 0.8069 | 8412 | 0 |
| target_immediate_hit | target | True | 0.1146 | 8414 | 8384 |
| flood_unique_01 | flood | True | 0.7858 | 11611 | 0 |
| flood_unique_08 | flood | True | 0.839 | 11611 | 0 |
| flood_unique_16 | flood | True | 0.8206 | 11611 | 0 |
| flood_unique_24 | flood | True | 0.8745 | 11611 | 0 |
| target_after_pressure | target_after_pressure | True | 0.6456 | 8414 | 0 |

## 3. Chunked Prefill High-Concurrency Mixed Load
| Variant | short_n | trials | avg_short_latency_s | p95_short_latency_s(avg) | avg_long_latency_s |
|---|---:|---:|---:|---:|---:|
| chunk_on | 8 | 3 | 2.1954 | 2.2295 | 2.1918 |
| chunk_on | 16 | 3 | 2.2825 | 2.398 | 2.1755 |
| chunk_off | 8 | 3 | 2.2178 | 2.2507 | 2.2106 |
| chunk_off | 16 | 3 | 2.2863 | 2.4042 | 2.18 |

## Interpretation
- Prefix boundary cases validate that reuse follows token-prefix/block behavior: suffix changes preserve most cached tokens; mid-prefix mutation sharply limits reuse; cached token counts are block aligned.
- KV pressure tests whether cached prefixes survive after many unique tenant-like prompts. If target cached_tokens drops after flood, that is the capacity-planning story.
- High-concurrency mixed load is the fairer Chunked Prefill test: it checks short-request latency while a long prefill is in flight, rather than single-request E2E speed.
