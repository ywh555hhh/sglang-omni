# Ascend 910B2C Inference Stack Validation Worklog

Date: 2026-08-15

## Scope

This archive preserves a single-card Ascend 910B2C validation run for the SGLang-Omni research workspace. The goal was to validate the Ascend inference path and engineering friction, not to claim a hardware head-to-head against RTX 4090 or production readiness.

The executed plan is preserved at `plans/ascend910b_todo_plan.md`.

## Completed Work

- Captured the remote environment fingerprint, including OS, kernel, NPU state, CANN-related environment variables, PyTorch, torch-npu, and vLLM/vLLM-Ascend package state.
- Downloaded and validated `Qwen/Qwen3-4B` under `/root/autodl-tmp`, using single-worker resumable Hugging Face download. One large shard hit read timeouts and resumed successfully.
- Ran torch-npu offline autoregressive generation on Qwen3-4B with repeat factors `16 / 64 / 256 / 512 / 1024`, each generating 128 new tokens.
- Started a clean venv under `/root/autodl-tmp/venvs/vllm_ascend` and confirmed `vllm 0.21.0` plus `vllm_ascend` import successfully.
- Started vLLM-Ascend OpenAI-compatible serving for Qwen3-4B with `max_model_len=8192`, captured the server log, and saved `/v1/models`.
- Ran short requests, long-context, and shared-prefix workloads through the OpenAI-compatible endpoint.
- Stopped the remote server after benchmarks and verified the NPU had no running process.

## Result Summary

| Model | Runtime | Starts | Serves | Max context tested | Notes |
| --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-4B | torch-npu offline generate | yes | n/a | 30,721 input tokens | Repeat factors `16 / 64 / 256 / 512 / 1024`; all recorded runs succeeded. |
| Qwen/Qwen3-4B | vLLM-Ascend OpenAI server | yes | yes | 8,000 input tokens | Server used `max_model_len=8192`; 16K and 32K requests were rejected by the model context limit. |

Short-request workload:

- Concurrency 1: `100/100` success, about `103.31` completion tokens/s, TTFT p95 about `0.0237s`.
- Concurrency 2: `100/100` success, about `204.45` completion tokens/s, TTFT p95 about `0.0290s`.
- Concurrency 4: `100/100` success, about `388.18` completion tokens/s, TTFT p95 about `0.0359s`.

Long-context workload:

- 1K, 4K, and 8K input-token targets succeeded at concurrency 1 and 2.
- 16K and 32K targets failed with HTTP 400 because the server was launched with `max_model_len=8192`.

Shared-prefix workload:

- Concurrency 2: `20/20` success, about `166.81` completion tokens/s.
- Concurrency 4: `20/20` success, about `286.40` completion tokens/s.
- Server logs exposed prefix-cache hit-rate metrics, but this archive does not claim a CUDA-parity feature comparison.

## Claim Boundary

Safe external claims:

- Validated Qwen3-4B torch-npu offline generation on a single Ascend 910B2C card.
- Brought up vLLM-Ascend OpenAI-compatible serving for Qwen3-4B with CANN 9.0.0 / torch-npu 2.10.0 / vLLM 0.21.0-era stack.
- Preserved workload JSONL for short requests, long context up to the configured 8K server envelope, and shared-prefix traffic.
- Recorded installation, startup, context-limit, and cache-location friction as part of the experiment.

Do not claim:

- Production serving readiness.
- Strict RTX 4090 versus Ascend 910B2C performance comparison.
- Reproduction of DeepSeek/Kimi/MiniMax sparse attention kernels.
- Stable 16K/32K vLLM-Ascend serving in this run; those requests were rejected by the configured 8192-token server limit.

## Artifact Map

- `artifacts/results_910b/env_910b.txt`: environment fingerprint.
- `artifacts/results_910b/torch_npu_qwen_qwen3-4b_repeat_sweep.jsonl`: torch-npu generation measurements.
- `artifacts/results_910b/torch_npu_download_and_model_notes.jsonl`: model validation and download notes.
- `artifacts/results_910b/vllm_ascend_install_notes.md`: venv and import notes.
- `artifacts/results_910b/server_vllm_ascend_qwen3_4b.log`: vLLM-Ascend server log.
- `artifacts/results_910b/models_vllm_ascend.json`: `/v1/models` response.
- `artifacts/results_910b/vllm_ascend_qwen3_4b_short_requests.jsonl`: short request workload results.
- `artifacts/results_910b/vllm_ascend_qwen3_4b_long_context.jsonl`: long-context workload results.
- `artifacts/results_910b/vllm_ascend_qwen3_4b_shared_prefix.jsonl`: shared-prefix workload results.
- `artifacts/results_910b/vllm_ascend_qwen3_4b_health.jsonl`: endpoint health snapshots.
- `artifacts/results_910b/npu_monitor_*.log`: lightweight NPU monitor logs.
- `artifacts/results_910b/compatibility_table.md`: generated compatibility and workload summary.
- `SHA256SUMS`: checksums for archived result files.

Excluded from Git archive:

- Remote model files, venvs, package caches, and download caches.
- Transient stdout containing temporary Hugging Face signed download URLs.
- SSH credentials and access details.

## Resume Commands

On the remote machine used for the run, artifacts were originally written under `/root/autodl-tmp/results_910b`. The final local archive is this directory:

```bash
_agent_worklog/ascend910b-validation/
```

To inspect the benchmark summary:

```bash
sed -n '1,220p' _agent_worklog/ascend910b-validation/artifacts/results_910b/compatibility_table.md
```

To verify archived files:

```bash
cd _agent_worklog/ascend910b-validation
shasum -a 256 -c SHA256SUMS
```
