# FastDeploy 4090 Long-Context Serving Worklog

Date: 2026-08-15

This archive preserves the FastDeploy experiments run during the session on a
single NVIDIA RTX 4090 server. It is meant to be a durable, resume-safe evidence
bundle: reports and JSON results are included, but model weights, caches,
passwords, remote logs with operational noise, and large runtime directories are
not.

## Scope

- Runtime: Paddle FastDeploy on one RTX 4090 24GB machine.
- Primary model: `baidu/ERNIE-4.5-21B-A3B-Paddle`, served from the remote data
  disk cache.
- Main serving envelope: WINT4 quantization, OpenAI-compatible API,
  `max_model_len=32768`, prefix caching, chunked prefill, Prometheus metrics.
- Follow-up hardware probe: a separate Ascend 910B2C 64GB HBM machine was
  inspected, but no FastDeploy workload was run on it.

## Completed Work Lines

### 1. FastDeploy / ERNIE 21B-A3B 32K Bring-Up

- Brought up FastDeploy serving for ERNIE-4.5-21B-A3B on one RTX 4090.
- Verified engine signals: Flash Attention V3, FastDeploy DeepGEMM,
  APPEND_ATTN, 64-token KV blocks, 32K context validation, metrics endpoint.
- Characterized cold prefill at roughly 8K / 16K / 24K / 30K prompt tokens.
- Preserved admission/KV pressure evidence for near-max 27K-token concurrent
  requests.

Key report:

- `reports/final_advanced_research_summary.md`

### 2. v2.3/v2.4 Representative Feature Ablation

The exact old binary A/B was not available from the active Paddle stable pip
index, which only exposed `fastdeploy-gpu==2.5.0`; the remote host also had no
Docker. The archived A/B is therefore a representative optimization-path
ablation, not a strict old-wheel benchmark.

- v2.3-style path: Prefix Cache / KV block reuse.
- v2.4-style path: logprob / token-scoring envelope.
- Prefix cache showed a clean second-pass improvement.
- Logprob serving could start in an 8K envelope and expose `allow_logprobs`,
  but the tested logprob request paths timed out or returned unsupported
  prompt-logprob errors.

Key report:

- `reports/v23_v24_ab_4090.md`

### 3. Prefix Cache + Chunked Prefill 2x2 Multiscale Benchmark

Ran prefix cache ON/OFF x chunked prefill ON/OFF across returned prompt-token
scales of approximately 2.5K, 10K, 22.5K, and 30K.

Headline result:

- At `30015` prompt tokens, prefix cache hit `29952` cached tokens.
- Second-pass E2E dropped from roughly `2.48s` without prefix cache to roughly
  `0.27s` with prefix cache.
- This is about a `9.1x` acceleration for the hot-prefix request shape.

Chunked prefill result:

- Single-request E2E was mostly neutral under this workload.
- The result is recorded as mechanism-correct but workload-dependent, not as a
  visible single-request speedup.

Key reports:

- `reports/prefix_chunk_2x2_multiscale.md`
- `reports/implementation_code_map.md`

### 4. Prefix Cache Boundary, Pressure, and Tail-Latency Probes

Additional experiments were run to make the story less cherry-picked:

- Exact same prompt and same-prefix/different-suffix requests kept most cached
  tokens.
- Mid-prefix mutation sharply reduced reuse, as expected from a token-prefix
  radix/tree/block-table mechanism.
- Cached token counts were 64-token block aligned.
- KV pressure with 24 unique tenant-like prefixes evicted the earlier target
  prefix: the target went from `8384` cached tokens immediately after warm-up to
  `0` cached tokens after pressure.
- Repeated hot-prefix traffic showed a tail-latency story: prefix ON
  `p95=0.2483s`, prefix OFF `p95=2.3759s`.

Key reports:

- `reports/boundary_pressure_mixed.md`
- `reports/p95_p99_large_load.md`

### 5. Chunked Prefill Mixed-Load Fairness Attempts

Chunked prefill was tested in progressively stronger mixed-load settings:

- One long request + one short request.
- One long request + 8 or 16 short requests.
- One long request + 8 / 16 / 24 short requests for larger p95/p99 tables.

Result:

- On this single RTX 4090 and request shape, chunked prefill did not show a
  material short-request tail-latency win.
- The safe claim is that the code path and scheduling knobs were identified and
  tested, while visible benefit likely needs different workload pressure,
  multi-tenant traffic, or a deployment topology where long prefill monopolizes
  admission more strongly.

Key reports:

- `reports/chunked_prefill_mixed_load.md`
- `reports/p95_p99_large_load.md`

## Key Implementation Paths

The installed-package code map is archived in
`reports/implementation_code_map.md`. The most important paths are:

- CLI/config:
  - `fastdeploy/engine/args_utils.py`
  - `fastdeploy/config.py`
- Prefix cache:
  - `fastdeploy/engine/resource_manager.py`
  - `fastdeploy/cache_manager/prefix_cache_manager.py`
  - `fastdeploy/output/token_processor.py`
  - `fastdeploy/metrics/metrics.py`
- Chunked prefill:
  - `fastdeploy/scheduler/splitwise_scheduler.py`
  - `fastdeploy/worker/gpu_model_runner.py`

## Resume-Safe Claim

Safe version:

> Reproduced FastDeploy long-context serving optimizations on a single RTX
> 4090 with ERNIE-4.5-21B-A3B WINT4. Validated 32K-context serving, prefix-cache
> KV block reuse, cache-hit boundaries, eviction under cache pressure, and mixed
> workload chunked-prefill behavior. On a 30K-token hot-prefix workload,
> prefix-cache reuse hit 29,952 cached tokens and reduced E2E latency from about
> 2.48s to about 0.27s (~9.1x). Chunked prefill was mechanism-tested but showed
> no material tail-latency gain under the single-4090 request shapes tested.

Avoid claiming:

- Exact FastDeploy v2.3 wheel versus v2.4 wheel benchmark.
- Production serving readiness.
- Multi-GPU PD split, EP/MoE load balancing, RDMA KV transfer, or VL serving
  validation.
- Logprob serving success on this model/envelope; the observed result was a
  boundary/failure case.

## Artifact Map

Reports live under `reports/`; raw JSON snapshots live under `results/`.

Notable report files:

- `reports/final_advanced_research_summary.md`
- `reports/v23_v24_ab_4090.md`
- `reports/prefix_chunk_2x2_multiscale.md`
- `reports/boundary_pressure_mixed.md`
- `reports/p95_p99_large_load.md`
- `reports/implementation_code_map.md`
- `reports/jan_apr_feature_tests_final.md`

Notable result files:

- `results/prefix_chunk_2x2_multiscale.json`
- `results/boundary_pressure_mixed.json`
- `results/p95_p99_large_load.json`
- `results/v23_v24_ab_4090.json`
- `results/jan_apr_feature_tests_logprob8k.json`

## Reproduction Notes

Original remote paths on the RTX 4090 machine:

- `/root/autodl-tmp/fd_advanced`
- `/root/autodl-tmp/fd_ab_v23_v24`
- `/root/autodl-tmp/fd_prefix_chunk_ab`
- `/root/autodl-tmp/models/fastdeploy/baidu/ERNIE-4.5-21B-A3B-Paddle`

The raw model weights and runtime caches are intentionally not archived here.

## Separate Ascend Probe

A second machine was inspected and identified as an Ascend environment:

- NPU: Ascend 910B2C, 64GB HBM.
- Driver/npu-smi: `26.0.rc1`.
- CANN toolkit: `9.0.0`.
- Python: `3.12.13`.
- `torch-npu`: `2.10.0`, with one visible NPU.

No FastDeploy CUDA experiment was run on the Ascend machine; it is a candidate
for separate Ascend/CANN/ATB work, not part of the RTX 4090 FastDeploy evidence
claim.
