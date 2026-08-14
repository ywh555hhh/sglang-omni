# Long Context Stress Addendum

Generated: 2026-08-14T12:45:07

| Case | OK | Wall s | Prompt tokens | Cached tokens | Notes |
|---|---:|---:|---:|---:|---|
| prefill_curve_约8K | True | 0.736 | 7708 | 0 | latency=0.703s status=200 |
| prefill_curve_约16K | True | 0.819 | 15389 | 7680 | latency=0.791s status=200 |
| prefill_curve_约25K | True | 0.907 | 23069 | 15360 | latency=0.877s status=200 |
| prefill_curve_约30K | True | 0.733 | 27549 | 23040 | latency=0.703s status=200 |
| long_prefix_first_25k | True | 0.368 | 23054 | 23040 | latency=0.349s status=200 |
| long_prefix_second_25k | True | 0.376 | 23058 | 23040 | latency=0.350s status=200 |
| stream_ttft_25k | True | 0.314 |  |  | TTFT=0.162s total=0.281s chunks=18 |
| admission_5x_near_max | True | 0.602 | 26904 | 26880 | ok 5/5; latencies=0.42,0.42,0.53,0.46,0.56 |

## Interpretation

- This curve intentionally shows prefix-cache-positive long-context behavior after the first cold 8K request; later rows reuse progressively larger prefixes.
- The paired 25K prefix cases verify whether prefix caching still works when the prompt is large enough to matter.
- The 5x near-max admission case is cache-positive, not cold; use it to show cached-prefix throughput, and compare against the cold legal admission report for KV-budget pressure.

Raw JSON: `/root/autodl-tmp/fd_advanced/results/long_context_stress_20260814T124507Z.json`
