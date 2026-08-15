# Ascend 910B Serving Envelope TODO Plan

## Goal

Use the single Ascend 910B2C 64GB HBM machine to answer one narrow question:

> Does large HBM capacity automatically imply long-context serving capability?

The expected blog claim is not "910B is faster/slower than 4090." The claim is:

> Long-context ability is an envelope jointly determined by HBM capacity, model configuration, serving engine limits, KV allocation, runtime support, and API validation. On this machine, torch-npu offline generation reached about 30K input tokens, while vLLM-Ascend OpenAI serving was bounded by an 8K server envelope in the current run.

## Machine Snapshot

- NPU: Ascend 910B2C.
- HBM: 65536 MB.
- Driver: 26.0.rc1.
- CANN: 9.0.0.
- torch-npu: 2.10.0.
- vLLM-Ascend previously validated: vLLM 0.21.0 import OK, vLLM-Ascend import OK.
- Existing evidence branch: `chore/ascend910b-worklog-20260815`.
- Existing artifact root in repo: `_agent_worklog/ascend910b-validation/`.

## Scope Control

- This is an Ascend serving-envelope study, not a 4090-vs-910B hardware ranking.
- Do not claim production readiness.
- Do not claim 16K/32K vLLM-Ascend serving succeeded unless it actually starts and serves at those context lengths.
- Do not modify system CANN under `/usr/local/Ascend`.
- Do not install Paddle/FastDeploy.
- Treat failed startup, context-limit rejection, operator gaps, cache placement, and system-disk pressure as valid findings.

## Storage And Session Rules

- All long-running jobs must run inside `tmux`.
- All models, venvs, datasets, caches, logs, JSONL, CSV, profiler output, and temporary files must live under `/root/autodl-tmp`.
- Do not use the system disk for Hugging Face, ModelScope, vLLM cache, or large logs.
- If a tool insists on writing under `/root/.cache`, replace that cache directory with a symlink into `/root/autodl-tmp`.
- Network failures are expected. Try Hugging Face and ModelScope in both directions. For large files, use single-worker resumable download.

## Existing Evidence To Reuse

Use existing artifacts first:

- `_agent_worklog/ascend910b-validation/artifacts/results_910b/env_910b.txt`
- `_agent_worklog/ascend910b-validation/artifacts/results_910b/compatibility_table.md`
- `_agent_worklog/ascend910b-validation/artifacts/results_910b/torch_npu_qwen_qwen3-4b_repeat_sweep.jsonl`
- `_agent_worklog/ascend910b-validation/artifacts/results_910b/vllm_ascend_qwen3_4b_short_requests.jsonl`
- `_agent_worklog/ascend910b-validation/artifacts/results_910b/vllm_ascend_qwen3_4b_long_context.jsonl`
- `_agent_worklog/ascend910b-validation/artifacts/results_910b/vllm_ascend_qwen3_4b_shared_prefix.jsonl`
- `_agent_worklog/ascend910b-validation/artifacts/results_910b/server_vllm_ascend_qwen3_4b.log`

Known existing result:

- torch-npu offline generate: Qwen3-4B reached about 30,721 input tokens with 128 output tokens.
- vLLM-Ascend OpenAI serving: Qwen3-4B served 1K/4K/8K input requests with `max_model_len=8192`.
- vLLM-Ascend rejected 16K/32K requests under the 8K server envelope.

## Experiment A: Evidence Audit

Purpose:

- Verify the previous artifacts are complete enough to support the article.
- Build a compact table separating offline generate and serving envelope.

Actions:

1. Read `compatibility_table.md`.
2. Parse torch-npu JSONL and summarize by input token count:
   - repeat factor
   - input tokens
   - output tokens
   - latency p50/p95
   - output tokens/s p50
   - HBM before/after, if available
3. Parse vLLM-Ascend long-context JSONL:
   - target input tokens
   - success count
   - error count
   - TTFT p95
   - E2E p95
   - completion tokens/s
   - rejection message for 16K/32K
4. Save:
   - `/root/autodl-tmp/serving_envelope_910b/results/envelope_summary.csv`
   - `/root/autodl-tmp/serving_envelope_910b/results/envelope_notes.md`

## Experiment B: vLLM-Ascend 8K Envelope Recheck

Purpose:

- Confirm the OpenAI server result is reproducible today.

Server startup:

```bash
tmux new -s vllm_ascend_8k
cd /root/autodl-tmp
source /root/autodl-tmp/venvs/vllm-ascend/bin/activate
export ASCEND_RT_VISIBLE_DEVICES=0
export HF_HOME=/root/autodl-tmp/hf_home
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf_cache
export MODELSCOPE_CACHE=/root/autodl-tmp/modelscope_cache

python -m vllm.entrypoints.openai.api_server \
  --model /root/autodl-tmp/models/Qwen__Qwen3-4B \
  --served-model-name qwen3-4b-ascend-8k \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --trust-remote-code \
  2>&1 | tee /root/autodl-tmp/serving_envelope_910b/logs/server_8k.log
```

Before benchmarking:

```bash
curl -s http://127.0.0.1:8000/v1/models \
  | tee /root/autodl-tmp/serving_envelope_910b/results/models_8k.json
```

Workload:

- 512 input / 256 output, concurrency 1/2/4, 50 requests each.
- 1K/4K/8K input / 128 output, concurrency 1/2, 5 requests each.
- 16K and 32K input / 128 output, concurrency 1, 1 request each, expected rejection under 8K envelope.

Monitor:

```bash
tmux new -s npu_monitor_910b
while true; do
  date +%s
  npu-smi info
  sleep 2
done > /root/autodl-tmp/serving_envelope_910b/logs/npu_monitor_8k.log
```

## Experiment C: Optional 16K Server Attempt

Purpose:

- Test whether the previous 8K limit was purely startup configuration or a deeper runtime envelope.

Only run this after B succeeds.

Startup variant:

```bash
tmux new -s vllm_ascend_16k
cd /root/autodl-tmp
source /root/autodl-tmp/venvs/vllm-ascend/bin/activate
export ASCEND_RT_VISIBLE_DEVICES=0
export HF_HOME=/root/autodl-tmp/hf_home
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf_cache
export MODELSCOPE_CACHE=/root/autodl-tmp/modelscope_cache

python -m vllm.entrypoints.openai.api_server \
  --model /root/autodl-tmp/models/Qwen__Qwen3-4B \
  --served-model-name qwen3-4b-ascend-16k \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 16384 \
  --trust-remote-code \
  2>&1 | tee /root/autodl-tmp/serving_envelope_910b/logs/server_16k_attempt.log
```

Record one of three outcomes:

- Starts and serves 16K: update article conclusion.
- Starts but OOMs or fails on request: serving engine starts, runtime request envelope fails.
- Fails at startup: startup envelope fails.

Do not spend more than 45 minutes on this optional step.

## Experiment D: Offline vs Serving Comparison

Purpose:

- Make the blog point precise: offline `generate()` and OpenAI serving are different envelopes.

Compare:

- torch-npu offline generate at about 30K input.
- vLLM-Ascend serving at 8K.
- Optional vLLM-Ascend 16K attempt.

Output table columns:

- path
- runtime
- model
- max tested input tokens
- output tokens
- success/failure
- HBM footprint
- observability
- user-facing implication

## Evidence Requirements

Save all of these under `/root/autodl-tmp/serving_envelope_910b`:

- `env.txt`
- `pip_freeze.txt`
- `models_*.json`
- `server_*.log`
- `npu_monitor_*.log`
- request JSONL files
- summarized CSV
- `notes.md`

Also archive a small copy into the repo worklog:

- `_agent_worklog/ascend910b-serving-envelope/README.md`
- `_agent_worklog/ascend910b-serving-envelope/results/envelope_summary.csv`
- `_agent_worklog/ascend910b-serving-envelope/results/notes.md`
- `_agent_worklog/ascend910b-serving-envelope/SHA256SUMS`

## Blog-Safe Claims

Safe:

- "On this 910B2C setup, 64GB HBM did not automatically translate into 32K OpenAI serving."
- "torch-npu offline generation and vLLM-Ascend serving exposed different context envelopes."
- "The limiting factor was not only memory capacity; server config, runtime cache allocation, and validation limits also shaped the usable envelope."

Unsafe:

- "910B cannot serve long context."
- "910B is slower/faster than 4090."
- "vLLM-Ascend does not support 16K/32K in general."
- "64GB HBM is useless."

## Final Deliverables

- `envelope_summary.csv`.
- `envelope_notes.md`.
- `server_8k.log`.
- Optional `server_16k_attempt.log`.
- A short blog outline with one figure: offline max context vs serving max context.
