# Prefix Cache + Chunked Prefill 2x2 Multiscale E2E Benchmark

## Setup
- GPU: RTX 4090 24GB; model: ERNIE-4.5-21B-A3B-Paddle; quantization: WINT4.
- Variants: prefix cache ON/OFF x chunked prefill ON/OFF.
- Input scales use returned `prompt_tokens`. Each scale sends first pass and second pass with shared long prefix.
- Raw JSON: `/root/autodl-tmp/fd_prefix_chunk_ab/results/prefix_chunk_2x2_multiscale.json`.
- Implementation code map: `/root/autodl-tmp/fd_prefix_chunk_ab/reports/implementation_code_map.md`.

## Full E2E Table
| Variant | Scale | Pass | ok | latency_s | prompt_tokens | cached_tokens | completion_tokens |
|---|---:|---|---:|---:|---:|---:|---:|
| prefix_on_chunk_on | ~2K | first | True | 0.7197 | 2515 | 0 | 4 |
| prefix_on_chunk_on | ~2K | second | True | 0.0859 | 2515 | 2496 | 4 |
| prefix_on_chunk_on | ~8K | first | True | 0.5981 | 10015 | 2496 | 4 |
| prefix_on_chunk_on | ~8K | second | True | 0.1801 | 10015 | 9984 | 4 |
| prefix_on_chunk_on | ~19K | first | True | 1.1522 | 22515 | 9984 | 4 |
| prefix_on_chunk_on | ~19K | second | True | 0.2152 | 22515 | 22464 | 4 |
| prefix_on_chunk_on | ~25K | first | True | 0.9261 | 30015 | 22464 | 4 |
| prefix_on_chunk_on | ~25K | second | True | 0.2708 | 30015 | 29952 | 4 |
| prefix_on_chunk_off | ~2K | first | True | 0.2294 | 2515 | 0 | 4 |
| prefix_on_chunk_off | ~2K | second | True | 0.0755 | 2515 | 2496 | 4 |
| prefix_on_chunk_off | ~8K | first | True | 0.5405 | 10015 | 2496 | 4 |
| prefix_on_chunk_off | ~8K | second | True | 0.1102 | 10015 | 9984 | 4 |
| prefix_on_chunk_off | ~19K | first | True | 1.1324 | 22515 | 9984 | 4 |
| prefix_on_chunk_off | ~19K | second | True | 0.2122 | 22515 | 22464 | 4 |
| prefix_on_chunk_off | ~25K | first | True | 0.9388 | 30015 | 22464 | 4 |
| prefix_on_chunk_off | ~25K | second | True | 0.2713 | 30015 | 29952 | 4 |
| prefix_off_chunk_on | ~2K | first | True | 0.2422 | 2515 | 0 | 4 |
| prefix_off_chunk_on | ~2K | second | True | 0.1936 | 2515 | 0 | 4 |
| prefix_off_chunk_on | ~8K | first | True | 1.0373 | 10015 | 0 | 4 |
| prefix_off_chunk_on | ~8K | second | True | 0.6838 | 10015 | 0 | 4 |
| prefix_off_chunk_on | ~19K | first | True | 1.7127 | 22515 | 0 | 4 |
| prefix_off_chunk_on | ~19K | second | True | 1.7096 | 22515 | 0 | 4 |
| prefix_off_chunk_on | ~25K | first | True | 2.4819 | 30015 | 0 | 4 |
| prefix_off_chunk_on | ~25K | second | True | 2.4732 | 30015 | 0 | 4 |
| prefix_off_chunk_off | ~2K | first | True | 0.2584 | 2515 | 0 | 4 |
| prefix_off_chunk_off | ~2K | second | True | 0.1932 | 2515 | 0 | 4 |
| prefix_off_chunk_off | ~8K | first | True | 0.6881 | 10015 | 0 | 4 |
| prefix_off_chunk_off | ~8K | second | True | 0.7256 | 10015 | 0 | 4 |
| prefix_off_chunk_off | ~19K | first | True | 1.7339 | 22515 | 0 | 4 |
| prefix_off_chunk_off | ~19K | second | True | 1.7162 | 22515 | 0 | 4 |
| prefix_off_chunk_off | ~25K | first | True | 2.4788 | 30015 | 0 | 4 |
| prefix_off_chunk_off | ~25K | second | True | 2.4805 | 30015 | 0 | 4 |

## Prefix Cache Effect: second-pass acceleration
| Scale | chunk ON speedup vs prefix OFF | chunk OFF speedup vs prefix OFF | prefix ON second latency chunk ON | prefix ON second latency chunk OFF | cached_tokens chunk ON | cached_tokens chunk OFF |
|---:|---:|---:|---:|---:|---:|---:|
| ~2K | 2.25x | 2.56x | 0.0859 | 0.0755 | 2496 | 2496 |
| ~8K | 3.8x | 6.58x | 0.1801 | 0.1102 | 9984 | 9984 |
| ~19K | 7.94x | 8.09x | 0.2152 | 0.2122 | 22464 | 22464 |
| ~25K | 9.13x | 9.14x | 0.2708 | 0.2713 | 29952 | 29952 |

## Chunked Prefill Effect: first-pass cold prefill
| Scale | prefix OFF chunk ON latency | prefix OFF chunk OFF latency | chunk ON/OFF speedup | prefix ON chunk ON first | prefix ON chunk OFF first |
|---:|---:|---:|---:|---:|---:|
| ~2K | 0.2422 | 0.2584 | 1.07x | 0.7197 | 0.2294 |
| ~8K | 1.0373 | 0.6881 | 0.66x | 0.5981 | 0.5405 |
| ~19K | 1.7127 | 1.7339 | 1.01x | 1.1522 | 1.1324 |
| ~25K | 2.4819 | 2.4788 | 1.0x | 0.9261 | 0.9388 |

## Startup / Evidence
- `prefix_on_chunk_on` startup_ok=True startup_s=102.11 gpu_after_start=`NVIDIA GeForce RTX 4090, 22528, 24564, 0, 55.54` script=`/root/autodl-tmp/fd_prefix_chunk_ab/scripts/run_prefix_on_chunk_on.sh` log=`/root/autodl-tmp/fd_prefix_chunk_ab/logs/prefix_on_chunk_on.log`
- `prefix_on_chunk_off` startup_ok=True startup_s=106.31 gpu_after_start=`NVIDIA GeForce RTX 4090, 22528, 24564, 0, 55.74` script=`/root/autodl-tmp/fd_prefix_chunk_ab/scripts/run_prefix_on_chunk_off.sh` log=`/root/autodl-tmp/fd_prefix_chunk_ab/logs/prefix_on_chunk_off.log`
- `prefix_off_chunk_on` startup_ok=True startup_s=104.18 gpu_after_start=`NVIDIA GeForce RTX 4090, 22528, 24564, 0, 55.72` script=`/root/autodl-tmp/fd_prefix_chunk_ab/scripts/run_prefix_off_chunk_on.sh` log=`/root/autodl-tmp/fd_prefix_chunk_ab/logs/prefix_off_chunk_on.log`
- `prefix_off_chunk_off` startup_ok=True startup_s=102.32 gpu_after_start=`NVIDIA GeForce RTX 4090, 22528, 24564, 0, 56.08` script=`/root/autodl-tmp/fd_prefix_chunk_ab/scripts/run_prefix_off_chunk_off.sh` log=`/root/autodl-tmp/fd_prefix_chunk_ab/logs/prefix_off_chunk_off.log`

## Engineering Interpretation
- Prefix Cache matches repeated prompt prefixes to cached KV blocks and returns `num_cached_tokens`, avoiding recomputation of most prefill tokens on the second pass.
- Chunked Prefill changes scheduling/admission for long prompts by splitting long prefill work into partial chunks; single-request E2E may be neutral or worse, while mixed-load fairness/admission is the serving motivation.
- The 2x2 matrix separates effects: Prefix Cache dominates second-pass latency; Chunked Prefill primarily affects cold long-prefill scheduling and mixed workloads.
