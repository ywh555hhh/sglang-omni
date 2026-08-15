# Ascend 910B TODO Plan

## Goal

Use the single Ascend 910B2C card as an Ascend inference-stack validation machine. The goal is not to directly rank it against the RTX 4090, but to test whether the same workload phenomena are observable on the NPU path: long-context cost, serving availability, model compatibility, prefix reuse if supported, and engineering friction.

## Machine Snapshot

- NPU: Ascend 910B2C.
- Visible devices: 1.
- Container logical NPU ID: 12.
- HBM: 65536 MB.
- Current idle HBM use: about 3431 / 65536 MB.
- Driver package: 26.0.rc1.
- `npu-smi`: 26.0.rc1.
- CANN Toolkit: 9.0.0 at `/usr/local/Ascend/cann-9.0.0`.
- `ascendhal_version`: 7.35.23.
- ATB: configured at `/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1`.
- OS: openEuler 24.03 LTS-SP3.
- Kernel: 5.15.0-113-generic.
- CPU: 128 vCPU.
- System memory: 64 GiB.
- Python: 3.12.13.
- PyTorch: `2.10.0+cpu`.
- torch-npu: `2.10.0`.
- MindSpore: not installed.
- Paddle / FastDeploy: not installed.

## Scope Control

- Primary path: torch-npu offline baseline, then vLLM-Ascend OpenAI-compatible server if version compatibility allows.
- Do not install Paddle/FastDeploy on this machine tonight.
- Do not change system CANN under `/usr/local/Ascend`.
- Do not claim a hardware head-to-head against the RTX 4090.
- Do not claim reproduction of DeepSeek/Kimi/MiniMax sparse attention kernels.
- Treat failed installs and unsupported operators as valid engineering findings.

## Environment Lessons To Preserve

- Long-running jobs must run inside `tmux`; do not leave servers or benchmarks tied to an interactive shell.
- Put models, datasets, logs, benchmark outputs, venvs, and temporary downloads under `/root/autodl-tmp`; do not fill the system disk.
- Network instability is expected. Try Hugging Face and ModelScope in both directions; some models are available on one source but missing or incomplete on the other.
- Use single-worker resume downloads for large files when direct download breaks.
- A model directory must be validated before inference. Check config, tokenizer, weight file count, and file sizes.
- Local tokenizer loading may fail for some vendor-specific models. Prefer server-side `usage.prompt_tokens` and logs when available.
- Ascend version compatibility is part of the experiment. CANN, torch-npu, vLLM-Ascend, NNAL/ATB, and Python versions must be recorded together.
- If a feature works on CUDA but is missing on Ascend, record it as feature coverage, not as a failed benchmark.

## P0: Environment Fingerprint

Run first and save output:

```bash
mkdir -p ~/ai-infra-night/results_910b
cd ~/ai-infra-night

{
  date
  uname -a
  cat /etc/os-release
  npu-smi info
  python3 -V
  python3 - <<'PY'
import torch
print("torch", torch.__version__)
try:
    import torch_npu
    print("torch_npu", torch_npu.__version__)
    print("device_count", torch.npu.device_count())
    print("current_device", torch.npu.current_device())
except Exception as e:
    print("torch_npu_error", repr(e))
PY
  env | grep -E "ASCEND|ATB|CANN|NPU|HCCL" | sort
  pip freeze | grep -E "torch|npu|transformers|vllm|ascend|accelerate|safetensors"
} | tee results_910b/env_910b.txt
```

## P1: torch-npu Offline Baseline

Purpose:

- Prove the NPU can run autoregressive generation.
- Establish a fallback even if vLLM-Ascend does not start.
- Get a long-context latency curve on 64GB HBM.

Preferred model order:

1. `Qwen/Qwen3-4B`
2. `Qwen/Qwen2.5-7B-Instruct`
3. Smaller Qwen3 model if compatibility fails.

Workload sweep:

- Repeat factors: 16, 64, 256, 512, 1024.
- Output length: 128 new tokens.
- Runs per point: 3 to 5.

Record:

- Input tokens.
- Output tokens.
- End-to-end latency.
- Output tokens/s.
- HBM before and after.
- Any operator or model-class errors.

## P2: vLLM-Ascend OpenAI Server

Purpose:

- Test whether the Ascend serving stack can expose an OpenAI-compatible endpoint for the same model family.
- Make 910B results comparable at the workload level with 4090 results.

Rules:

- Create a clean venv, do not pollute the system Python.
- Pin to a vLLM-Ascend version compatible with CANN 9.0.0 and torch-npu 2.10.0 if possible.
- Record exact install source, wheel names, and import errors.
- If install/startup takes more than 60 minutes, stop and preserve logs.

Sanity import:

```bash
python - <<'PY'
import torch
import torch_npu
print("torch", torch.__version__)
print("torch_npu", torch_npu.__version__)
print("npu count", torch.npu.device_count())

try:
    import vllm
    print("vllm", vllm.__version__)
except Exception as e:
    print("vllm import error", repr(e))

try:
    import vllm_ascend
    print("vllm_ascend ok")
except Exception as e:
    print("vllm_ascend import error", repr(e))
PY
```

Server smoke test:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0

python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-4B \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --trust-remote-code \
  2>&1 | tee results_910b/server_vllm_ascend_qwen3_4b.log
```

After startup:

```bash
curl -s http://127.0.0.1:8000/v1/models | tee results_910b/models_vllm_ascend.json
```

Do not benchmark until the served model id is confirmed.

## P3: Serving Workloads If vLLM-Ascend Starts

### Short Requests

- Workload: 512 input / 256 output.
- Concurrency: 1, 2, 4.
- Prompts: 100.
- Metrics: throughput, TTFT, TPOT, E2E latency, errors.

### Long Context

- Workload: 1K, 4K, 8K, 16K, 32K input / 128 output.
- Concurrency: 1, then 2 if stable.
- Metrics: TTFT curve, E2E p95/p99, HBM use, errors, max stable context.

### Shared Prefix

- Workload: 4K shared prefix + 128-token question + 128 output.
- Concurrency: 2, then 4 if stable.
- Metrics: cold/warm TTFT, cache-related usage fields if exposed, p95/p99.
- If prefix cache support or observability is unclear, mark it as "support status unknown" rather than claiming a speedup.

## Monitoring

Use lightweight monitoring for every run:

```bash
while true; do
  date +%s
  npu-smi info
  sleep 2
done > results_910b/npu_monitor_${CASE}.log
```

If `msprof` is available, save it for a second pass. Tonight's first pass is compatibility and workload shape, not low-level profiling.

## Service Hygiene

Before switching models or server variants:

```bash
pkill -f 'vllm.entrypoints.openai.api_server' || true
pkill -f 'vllm' || true
fuser -k 8000/tcp || true
```

After restart, always confirm:

```bash
curl -s http://127.0.0.1:8000/v1/models
npu-smi info
```

## Stop Conditions

- If torch-npu offline generate fails on Qwen3-4B, try Qwen2.5-7B or a smaller Qwen3 model before abandoning the baseline.
- If vLLM-Ascend install or import fails, save exact errors and stop after one focused retry.
- If server starts but requests fail, save request/response JSON and server logs.
- Do not spend the night forcing feature parity with CUDA. Missing feature coverage is a valid finding.

## Deliverables

- `results_910b/env_910b.txt`.
- `results_910b/torch_npu_qwen*_repeat*.jsonl`.
- `results_910b/server_vllm_ascend_qwen3_4b.log`.
- `results_910b/models_vllm_ascend.json`.
- `results_910b/vllm_ascend_qwen3_4b_*.jsonl` if server benchmarking succeeds.
- `results_910b/vllm_ascend_install_notes.md` if install/startup fails.
- A short compatibility table: model, runtime, starts, serves, max context tested, known blockers.
