# Ascend 910B2C Compatibility Summary

| Model | Runtime | Starts | Serves | Max context tested | Known blockers / notes |
|---|---:|---:|---:|---:|---|
| Qwen/Qwen3-4B | torch-npu offline generate | yes | n/a | 30721 input tokens | Repeat factors [16, 64, 256, 512, 1024]; 128 output tokens; all recorded runs ok. |
| Qwen/Qwen3-4B | vLLM-Ascend OpenAI server | yes | yes | 8000 input tokens | Server launched with max_model_len=8192; [16000, 32000] rejected by context limit; prefix cache metrics visible in server logs. |

## Workload Summary

- short_requests c=1: ok=100/100, completion_tokens_per_s=103.31, ttft_p95_s=0.0237, e2e_p95_s=2.4321
- short_requests c=2: ok=100/100, completion_tokens_per_s=204.45, ttft_p95_s=0.0290, e2e_p95_s=2.4936
- short_requests c=4: ok=100/100, completion_tokens_per_s=388.18, ttft_p95_s=0.0359, e2e_p95_s=2.6209
- long_context target=1024 c=1: ok=3/3, completion_tokens_per_s=82.57, ttft_p95_s=0.046384572982788086, e2e_p95_s=1.2922213077545166
- long_context target=1024 c=2: ok=3/3, completion_tokens_per_s=128.82, ttft_p95_s=0.03844714164733887, e2e_p95_s=1.2965855598449707
- long_context target=4096 c=1: ok=3/3, completion_tokens_per_s=63.18, ttft_p95_s=1.1957595348358154, e2e_p95_s=2.523653268814087
- long_context target=4096 c=2: ok=3/3, completion_tokens_per_s=119.19, ttft_p95_s=0.040019989013671875, e2e_p95_s=1.4473509788513184
- long_context target=8000 c=1: ok=3/3, completion_tokens_per_s=71.51, ttft_p95_s=0.24722886085510254, e2e_p95_s=1.630361557006836
- long_context target=8000 c=2: ok=3/3, completion_tokens_per_s=109.58, ttft_p95_s=0.054723501205444336, e2e_p95_s=1.6453726291656494
- long_context target=16000 c=1: ok=0/1, completion_tokens_per_s=n/a, ttft_p95_s=None, e2e_p95_s=None
- long_context target=32000 c=1: ok=0/1, completion_tokens_per_s=n/a, ttft_p95_s=None, e2e_p95_s=None
- shared_prefix c=2: ok=20/20, completion_tokens_per_s=166.81, ttft_p95_s=0.0422, e2e_p95_s=1.4524
- shared_prefix c=4: ok=20/20, completion_tokens_per_s=286.40, ttft_p95_s=0.0602, e2e_p95_s=1.6348

## Artifact Notes

- All experiment artifacts are under /root/autodl-tmp/results_910b; model and venv are under /root/autodl-tmp.
- /root/.cache/vllm was replaced with a symlink into /root/autodl-tmp/vllm_cache after the first server smoke start.
- Hugging Face download hit read timeouts on one shard but resumed and completed with single-worker snapshot download.
