# ERNIE-4.5-21B-A3B / FastDeploy Advanced Inference Study

Generated: 2026-08-14T12:51:13

## What Was Built

- Live OpenAI-compatible FastDeploy service: `ernie-21b-a3b-wint4` at `http://127.0.0.1:8288/v1`, max context `32768`.
- Model: `baidu/ERNIE-4.5-21B-A3B-Paddle`, served from local data-disk cache, 9/9 safetensor shards verified.
- Runtime envelope: single RTX 4090 24GB, WINT4 quantization, prefix caching, chunked prefill, `max_model_len=32768`, `max_num_seqs=16`, `kv_cache_ratio=0.75`.

## Engine Evidence

| Signal | Evidence |
|---|---|
| Flash attention | `The current platform supports Flash Attention V3` |
| DeepGEMM | `use FastDeploy DeepGEMM` |
| Append attention | `Using APPEND ATTN backend` |
| KV blocks | `Detected 2207 gpu blocks and 0 cpu blocks in cache (block size: 64)` |
| Full-length capacity | `FastDeploy will be serving 4 running requests if each sequence reaches its maximum length: 32768` |
| Load time | `Worker processes are launched with 89.99057817459106 seconds` |

## Cold Prefill Curve

| Case | Prompt tokens | Cached tokens | Latency | Status |
|---|---:|---:|---:|---:|
| cold_8k | 7947 | 0 | 0.654s | 200 |
| cold_16k | 16108 | 0 | 1.139s | 200 |
| cold_24k | 24148 | 0 | 1.852s | 200 |
| cold_30k | 30178 | 0 | 2.436s | 200 |

## Prefix Cache Evidence

| Case | Prompt tokens | Cached tokens | Latency / TTFT |
|---|---:|---:|---:|
| 4.2K prefix second pass | 4219 | 4160 | 0.703s |
| 25K prefix second pass | 23058 | 23040 | 0.350s |
| 25K streaming after cache |  |  | TTFT 0.162s |

## Admission / KV Budget Pressure

| Case | Prompt tokens each | Cached tokens | OK | Wall | Latencies |
|---|---:|---:|---:|---:|---|
| Cached 5x near-max | 26904 | 26880 | 5/5 | 0.602s | 0.42, 0.42, 0.53, 0.46, 0.56 |
| Cold 4x 27.7K | 27746 | 0 | 4/4 | 8.336s | 8.29, 4.27, 6.08, 8.30 |
| Cold 5x 27.7K | 27746 | 0 | 5/5 | 10.474s | 4.34, 6.13, 10.37, 8.51, 10.44 |

## Boundary / Failure Evidence

- A deliberately oversized cold prompt hit FastDeploy validation at `input_ids_len (32767) + min_tokens(1) >= max_model_len(32768)`, proving the service enforces the advertised 32K context boundary instead of silently truncating.
- The cold 30K legal request succeeded with `30178` prompt tokens, `cached_tokens=0`, and `2.436s` latency.
- Cold 5x 27.7K admission did not fail, but tail latency expanded to ~10.4s versus cached 5x near-max at ~0.6s, cleanly separating cold prefill/KV pressure from cache-hit throughput.

## Resume-Grade Framing

- This is not a toy demo: the artifact covers large-model single-GPU deployment, resumable model acquisition under flaky network, quantized serving, engine log validation, cold/cached long-context benchmarking, and KV/admission boundary analysis.
- Strong claim to make: “Deployed and characterized ERNIE-4.5-21B-A3B on a single RTX 4090 with FastDeploy WINT4, validating 30K-token cold prefill, 25K-token prefix-cache reuse, and 5-way near-max admission behavior under a 24GB KV cache budget.”

## Artifacts

- `/root/autodl-tmp/fd_advanced/scripts/run_ernie21b_wint4_local_full32k.sh`
- `/root/autodl-tmp/fd_advanced/scripts/advanced_probe.py`
- `/root/autodl-tmp/fd_advanced/scripts/long_context_stress.py`
- `/root/autodl-tmp/fd_advanced/scripts/cold_legal_context_stress.py`
- `/root/autodl-tmp/fd_advanced/results/advanced_probe_latest.json`
- `/root/autodl-tmp/fd_advanced/results/long_context_stress_latest.json`
- `/root/autodl-tmp/fd_advanced/results/cold_legal_context_stress_latest.json`
- `/root/autodl-tmp/fd_advanced/logs/ernie21b_full32k_tmux.log`
