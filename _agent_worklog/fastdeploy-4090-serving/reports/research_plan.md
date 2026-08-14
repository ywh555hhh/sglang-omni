# Advanced Research Plan: ERNIE-4.5-21B-A3B WINT4 on RTX 4090

## Claim to Validate

Can a single RTX 4090 run a 21B-A3B ERNIE MoE Paddle model through FastDeploy with WINT4 and advanced serving features enabled?

## Technical Levers

- WINT4 quantization to fit a 21B-A3B model in 24GB VRAM.
- Prefix caching for repeated prompt prefixes.
- Chunked prefill to mix prefill and decode work and reduce peak pressure.
- CUDA Graph default path where compatible, observed from engine logs.
- Rejection sampling path via `FD_SAMPLING_CLASS=rejection` where supported.

## Measurements

- Model download/load success or exact failure mode.
- GPU memory at loaded steady state.
- `/v1/models` and `/v1/chat/completions` functional checks.
- Concurrent short/long-output throughput.
- Prefix reuse latency trend.
- Engine log evidence: attention backend, quantization, KV block count, max running requests.
