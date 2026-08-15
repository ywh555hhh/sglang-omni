# RTX 4090 Speculative Decoding TODO Plan

## Goal

Use a single RTX 4090 24GB machine to answer one narrow question:

> When is speculative decoding / MTP actually worth enabling?

The expected blog claim is not "MTP is always faster." The claim is:

> Speculative decoding is workload-dependent. Speedup depends on acceptance rate, draft overhead, output shape, concurrency, and whether the workload repeats predictable patterns such as code or RAG text.

## Machine Snapshot

- GPU: NVIDIA GeForce RTX 4090, 24GB VRAM.
- Driver: 570.124.06.
- CUDA runtime: 12.8.
- Known vLLM-compatible stack from previous run:
  - `vllm==0.10.2`
  - `torch==2.8.0+cu128`
  - `transformers==4.55.4`
  - `tokenizers==0.21.4`
  - `numpy==2.2.6`
  - `setuptools==79.0.1`
- Previous venv: `/root/autodl-tmp/venvs/vllm-qwen3-cu12`.
- Previous artifact root: `/root/autodl-tmp/rtx4090_three_engine`.

## Scope Control

- This is a workload study, not a framework leaderboard.
- Prefer vLLM first. Only test SGLang if it is already working within the time box.
- Do not chase huge models before the small/medium model matrix is complete.
- Do not claim the result applies to all Qwen versions or all 4090 deployments.
- Do not mix model ability evaluation with serving performance evaluation.

## Storage And Session Rules

- All long-running jobs must run inside `tmux`.
- All models, venvs, datasets, caches, logs, JSONL, CSV, and temporary downloads must live under `/root/autodl-tmp`.
- Do not fill the system disk.
- Network failures are expected. Try Hugging Face and ModelScope in both directions. Use single-worker resumable download for large files.
- Always confirm `/v1/models` before running a benchmark.

## Model Strategy

Choose the first model that supports MTP/speculative decoding in your vLLM stack and fits the 4090.

Preferred:

1. Qwen3.6/Qwen3.5 family model with MTP support, quantized if needed.
2. Qwen3-4B or Qwen3-8B with ngram/prompt-lookup speculative decoding if MTP weight support is unavailable.
3. A smaller target + draft model pair only if vLLM MTP is unavailable and ngram/suffix mode is not useful.

Do a smoke test before the matrix:

- normal decode serves.
- speculative mode starts.
- `usage` fields return.
- server logs expose speculative metrics, acceptance metrics, or at least speculative config.

## Workload Design

### Workload A: Code Completion

Hypothesis:

- Predictable local syntax and repeated tokens should make speculative decoding more useful.

Prompt shape:

- 1K to 4K input tokens.
- 256 to 512 output tokens.
- Use Python/Rust functions, partial class definitions, repeated boilerplate, and docstring-to-code prompts.

### Workload B: RAG / Summary With Repeated Source Text

Hypothesis:

- Some outputs quote or paraphrase input, so ngram/prompt-lookup modes may help. MTP may help less if output is abstractive.

Prompt shape:

- 4K to 8K input tokens.
- 256 output tokens.
- Include repeated document fragments and ask for bullet summaries, extraction, or JSON fields.

### Workload C: Open-Ended QA / Creative Answer

Hypothesis:

- Less predictable continuation may reduce acceptance rate; speculative overhead may not pay off.

Prompt shape:

- 512 to 2K input tokens.
- 256 output tokens.
- General explanation, opinion, planning, and open-ended reasoning prompts.

## Experiment Matrix

Baseline:

- normal decode, no speculative decoding.

Speculative variants:

- `num_speculative_tokens=1`
- `num_speculative_tokens=2`
- `num_speculative_tokens=3`
- `num_speculative_tokens=4`

Concurrency:

- 1
- 4
- 8
- 16

Requests:

- 50 per point for smoke/first pass.
- 200 per point for final rows if the run is stable.

Metrics:

- success/failure count.
- TTFT p50/p95/p99.
- TPOT / ITL p50/p95/p99.
- E2E latency p50/p95/p99.
- output tokens/s.
- request/s.
- peak VRAM.
- power draw if available.
- acceptance rate if exposed by logs or response metadata.
- generated output length and stop reason.

## Server Variants

Baseline:

```bash
tmux new -s vllm_spec_base
cd /root/autodl-tmp
source /root/autodl-tmp/venvs/vllm-qwen3-cu12/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/root/autodl-tmp/hf_home
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf_cache
export MODELSCOPE_CACHE=/root/autodl-tmp/modelscope_cache

vllm serve "$MODEL" \
  --served-model-name spec-base \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.88 \
  --trust-remote-code \
  2>&1 | tee /root/autodl-tmp/spec_decode_4090/logs/server_base.log
```

MTP speculative variant:

```bash
tmux new -s vllm_spec_mtp_k${K}
cd /root/autodl-tmp
source /root/autodl-tmp/venvs/vllm-qwen3-cu12/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/root/autodl-tmp/hf_home
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf_cache
export MODELSCOPE_CACHE=/root/autodl-tmp/modelscope_cache

vllm serve "$MODEL" \
  --served-model-name spec-mtp-k${K} \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.88 \
  --trust-remote-code \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${K}}" \
  2>&1 | tee /root/autodl-tmp/spec_decode_4090/logs/server_mtp_k${K}.log
```

Fallback ngram variant:

```bash
vllm serve "$MODEL" \
  --served-model-name spec-ngram-k${K} \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.88 \
  --trust-remote-code \
  --speculative-config "{\"method\":\"ngram\",\"num_speculative_tokens\":${K}}" \
  2>&1 | tee /root/autodl-tmp/spec_decode_4090/logs/server_ngram_k${K}.log
```

If neither MTP nor ngram is accepted by the installed vLLM, record the exact error and stop. Do not spend the whole night fighting version drift.

## Service Hygiene

Before every variant:

```bash
pkill -f 'vllm serve' || true
pkill -f 'vllm.entrypoints.openai.api_server' || true
fuser -k 8000/tcp || true
tmux kill-session -t vllm_spec_base 2>/dev/null || true
tmux kill-session -t vllm_spec_mtp_k1 2>/dev/null || true
tmux kill-session -t vllm_spec_mtp_k2 2>/dev/null || true
tmux kill-session -t vllm_spec_mtp_k3 2>/dev/null || true
tmux kill-session -t vllm_spec_mtp_k4 2>/dev/null || true
```

After startup:

```bash
curl -s http://127.0.0.1:8000/v1/models \
  | tee /root/autodl-tmp/spec_decode_4090/results/models_${VARIANT}.json
```

Do not benchmark until the expected served model id appears.

## GPU Monitoring

```bash
tmux new -s gpu_monitor_spec
while true; do
  date +%s
  nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used \
    --format=csv,noheader,nounits
  sleep 1
done > /root/autodl-tmp/spec_decode_4090/logs/gpu_power_${VARIANT}_${CASE}.csv
```

## Analysis Plan

Create these tables:

### `spec_summary.csv`

Columns:

- model
- method
- num_speculative_tokens
- workload
- concurrency
- requests
- successes
- failures
- output_tok_s
- req_s
- ttft_p95_s
- tpot_p95_s
- e2e_p95_s
- acceptance_rate
- peak_vram_mib

### `spec_decision_table.md`

Rows:

- code completion
- RAG extraction/summary
- open-ended QA

Columns:

- best K
- speedup vs baseline
- latency tradeoff
- acceptance behavior
- recommendation: enable / avoid / only test first

### `spec_errors.md`

Record:

- unsupported config
- model architecture mismatch
- CUDA/wheel mismatch
- server startup failures
- acceptance metric unavailable

## Acceptance Rate Collection

Try these sources in order:

1. Server logs.
2. Response metadata fields such as speculative metrics, if exposed.
3. vLLM metrics endpoint, if available.
4. If unavailable, mark `acceptance_rate=unknown` and avoid claims about acceptance rate.

Do not infer acceptance rate from throughput alone.

## Blog-Safe Claims

Safe:

- "On this workload, speculative decoding helped/hurt under this model and vLLM version."
- "The optimal `num_speculative_tokens` changed across code, RAG, and open-ended QA."
- "Higher K was not automatically better."
- "Acceptance observability is part of whether this is production-friendly."

Unsafe:

- "MTP is always faster."
- "Speculative decoding is useless."
- "4090 results predict H100/B200 serving behavior."
- "This proves SGLang/vLLM global superiority."

## Stop Conditions

- If the selected model cannot serve baseline in 30 minutes, switch to a smaller model.
- If MTP is unsupported after one focused retry, switch to ngram/prompt-lookup or record the failure.
- If speculative mode starts but all workloads fail, stop and preserve logs.
- If a run is polluted by stale service, discard and rerun after `/v1/models` confirmation.

## Final Deliverables

- `/root/autodl-tmp/spec_decode_4090/results/spec_summary.csv`
- `/root/autodl-tmp/spec_decode_4090/results/spec_decision_table.md`
- `/root/autodl-tmp/spec_decode_4090/results/spec_errors.md`
- `/root/autodl-tmp/spec_decode_4090/raw_json/`
- `/root/autodl-tmp/spec_decode_4090/logs/`
- repo archive:
  - `_agent_worklog/rtx4090-speculative-decoding/README.md`
  - `_agent_worklog/rtx4090-speculative-decoding/results/spec_summary.csv`
  - `_agent_worklog/rtx4090-speculative-decoding/results/spec_decision_table.md`
  - `_agent_worklog/rtx4090-speculative-decoding/SHA256SUMS`
