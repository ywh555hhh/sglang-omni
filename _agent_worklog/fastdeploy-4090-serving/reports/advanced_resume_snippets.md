# Resume Snippets: ERNIE-4.5-21B-A3B on RTX 4090

## Strong bullets

- Deployed Baidu ERNIE-4.5-21B-A3B on a single RTX 4090 using Paddle FastDeploy with WINT4 quantization, 32K context, prefix caching, chunked prefill, and OpenAI-compatible serving.
- Built a resilient model bring-up workflow for flaky HF transfers: recovered from chunked download failure with low-concurrency resumable snapshot download, verified 9/9 safetensor shards, and served from a local data-disk cache.
- Characterized a 24GB VRAM serving envelope: FastDeploy reported Detected 2207 gpu blocks and 0 cpu blocks in cache (block size: 64); FastDeploy will be serving 4 running requests if each sequence reaches its maximum length: 32768; runtime held ~22.45GB under probe load.
- Validated advanced inference features with measurement: repeated 4.2K-token prefix hit 4160 cached prompt tokens, streaming TTFT measured 0.041s, and 4-way concurrent chat probes completed successfully.
- Captured kernel/backend evidence from engine logs: Flash Attention V3 support, FastDeploy DeepGEMM, and APPEND_ATTN backend on Ada SM89.

## Short project title

Single-GPU ERNIE-4.5-21B-A3B FastDeploy Bring-up and KV Cache Envelope Study

## Honest scope note

This was an inference-infrastructure bring-up and measurement project, not model training or kernel implementation. The strongest angle is production-style deployment, failure isolation, memory-envelope tuning, and feature verification under real service traffic.


## Updated strongest bullet

- Deployed and characterized ERNIE-4.5-21B-A3B on a single RTX 4090 with Paddle FastDeploy WINT4, validating 30178-token cold prefill (`cached_tokens=0`), 25K-token prefix-cache reuse (`cached_tokens=23040`), and 5-way 27.7K-token cold admission under a 24GB KV cache budget.
