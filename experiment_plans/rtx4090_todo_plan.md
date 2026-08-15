# RTX 4090 TODO Plan

## Goal

Run a controlled single-GPU serving benchmark on the RTX 4090 across SGLang, vLLM, and FastDeploy. The goal is not to rank model intelligence, but to measure engine behavior under realistic single-card bottlenecks: short-request concurrency, long-context prefill, shared-prefix reuse, KV pressure, and tail latency.

## Machine Snapshot

- GPU: NVIDIA GeForce RTX 4090, 24GB VRAM.
- Driver: 570.124.06.
- CUDA runtime: 12.8.
- OS: Ubuntu 24.04.1 LTS.
- Python baseline: 3.12.3.
- Current working FastDeploy env: `/root/autodl-tmp/venvs/paddle-fd`.
- FastDeploy activation helper: `/root/autodl-tmp/activate_paddle_fd.sh`.
- Known FastDeploy stack: `fastdeploy-gpu==2.5.0`, `paddlepaddle-gpu==3.3.1`.

## Scope Control

- Compare SGLang, vLLM, and FastDeploy on the same model and workload shape.
- Use Qwen3-4B as the main model; use Qwen3-0.6B or Qwen3-1.7B only for smoke tests.
- Do not use 14B/32B tonight unless the 4B matrix is complete.
- Do not claim reproduction of H100/B200 cluster features, NVLink, EP, or P/D disaggregation.
- Treat speculative decoding as a follow-up unless the base A/B/C matrix finishes early.

## Environment Lessons To Preserve

- Long-running jobs must run inside `tmux`; do not leave servers or benchmarks tied to an interactive shell.
- Put models, datasets, logs, benchmark outputs, venvs, and temporary downloads under `/root/autodl-tmp`; do not fill the system disk.
- Network instability is expected. If Hugging Face download fails, try ModelScope; if ModelScope fails or returns 404, switch back to Hugging Face.
- For large Hugging Face files, prefer single-worker resume downloads: `snapshot_download(..., resume_download=True, max_workers=1)`.
- A model directory existing does not mean the model is complete. Check for `config.json`, tokenizer files, weight files, file sizes, and non-empty directories before serving.
- Qwen3 downloaded as HF/ModelScope safetensors must be smoke-tested with the target runtime before assuming FastDeploy compatibility.
- ERNIE-0.3B local tokenizer may fail with `Tokenizer class Ernie4_5_Tokenizer does not exist`; do not rely on local tokenizer counts when service-side `usage.prompt_tokens` and `usage.cached_tokens` are available.
- FastDeploy v2.3/v2.4 cannot be strictly replayed from the current Paddle stable pip source if only `fastdeploy-gpu==2.5.0` is exposed. Frame the work as reproducing the v2.4-related optimization paths on the available 2.5.0 runtime.
- CUDA/driver are not the main blocker; package/runtime alignment and service contamination are.

## Fixed FastDeploy Runtime Conventions

- Activate with `/root/autodl-tmp/activate_paddle_fd.sh`.
- Use `fastdeploy serve ...` as the known-good entrypoint.
- Set these environment variables before serving:
  - `HF_HOME`
  - `HUGGINGFACE_HUB_CACHE`
  - `MODELSCOPE_CACHE`
  - `FD_SAMPLING_CLASS=rejection`
  - `FLAGS_use_cuda_managed_memory=false`
- Prefer scripts under `/root/autodl-tmp/fd_multimodel/scripts/*.sh` once stabilized.

## Mandatory Service Hygiene

Before every engine or variant switch:

```bash
pkill -f 'fastdeploy serve' || true
pkill -f 'vllm serve' || true
pkill -f 'sglang.launch_server' || true
fuser -k 8000/tcp 8188/tcp 8288/tcp 30000/tcp || true
tmux kill-session -t fd 2>/dev/null || true
tmux kill-session -t vllm 2>/dev/null || true
tmux kill-session -t sglang 2>/dev/null || true
```

After every server start:

```bash
curl -s http://127.0.0.1:$PORT/v1/models | tee results/models_${ENGINE}_${VARIANT}.json
```

Do not start a benchmark until `/v1/models` returns the expected served model id. This prevents old services from being mistaken for the new variant, especially prefix-on vs prefix-off.

## Experiment Matrix

### A. Short-Request Concurrency

- Purpose: baseline decode throughput and scheduler behavior.
- Workload: 512 input tokens / 256 output tokens.
- Concurrency: 1, 4, 8, 16, 32.
- Prompts: at least 200 per point.
- Metrics: throughput, TTFT p50/p95/p99, TPOT, E2E latency, peak VRAM, failures.

### B. Long-Context Prefill

- Purpose: show why DSA/KDA/MSA/long-context infra exists.
- Workload: 1K, 4K, 8K, 16K input / 128 output.
- Concurrency: 1, 4, 8.
- Metrics: TTFT growth curve, E2E p95/p99, peak VRAM, OOM boundary, server logs.

### C. Shared Prefix / Prefix Cache

- Purpose: test stable-prefix reuse vs prefix perturbation.
- Workload:
  - 4K and 8K stable shared prefix + 128-token question + 128 output.
  - Perturbed-prefix control with request id or timestamp inserted early in the prefix.
- Concurrency: 8, 16.
- Metrics: cold TTFT, warm TTFT, `usage.cached_tokens` if exposed, p95/p99, failures.
- Important: Qwen3-4B at `max_model_len=32768` used about 22GB and exposed roughly 1215 x 64-token GPU blocks in FastDeploy logs. At full length it may only serve around 2 concurrent requests, so keep high-concurrency runs for shorter contexts.

### D. Chunked Prefill

- Purpose: verify mechanism and evaluate mixed-load benefit.
- Variants: chunked prefill on/off.
- Workload:
  - Background long requests: 12K or 16K input / 128 output.
  - Foreground short requests: 512 input / 128 output.
- Metrics: short-request TTFT p95/p99, long-request E2E latency, throughput, failures.
- Note: single request, short output, and low concurrency may not show meaningful E2E gain. Position this as mixed-load tail-latency work, not a single-request speedup claim.

## Benchmark Client Preference

- Prefer one unified OpenAI-compatible client across all engines.
- Use `sglang.bench_serving` if installed and stable because it supports random and generated shared-prefix datasets.
- Otherwise use a local Python OpenAI streaming benchmark and record raw JSON.

## Evidence Requirements

For every run, save:

- Server launch command.
- Full server log.
- `/v1/models` response.
- Package versions:

```bash
python -V
pip freeze | grep -E 'vllm|sglang|fastdeploy|paddle|torch|flashinfer|triton'
```

- GPU monitor:

```bash
while true; do
  date +%s
  nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used \
    --format=csv,noheader,nounits
  sleep 1
done > results/gpu_power_${ENGINE}_${CASE}.csv
```

## Stop Conditions

- If one engine cannot install or serve within 30 minutes, record the failure and move on.
- If a benchmark is polluted by a stale service, discard it and rerun after confirming `/v1/models`.
- If all 25 cold baseline requests fail because readiness raced a stale service, rerun manually and mark the manual rerun as authoritative.
- Do not tune endlessly. Tonight's target is comparable evidence, not maximum leaderboard numbers.

## Deliverables

- `env_matrix.csv`: engine, version, install source, status.
- `short_concurrency.csv`: engine, concurrency, throughput, TTFT/TPOT, peak VRAM.
- `long_context.csv`: engine, input length, concurrency, TTFT, E2E, failures.
- `shared_prefix.csv`: engine, prefix length, stable vs perturbed, cached tokens, TTFT.
- `notes.md`: install issues, model source issues, service hygiene issues, surprising defaults.
