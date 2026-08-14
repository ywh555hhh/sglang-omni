# ERNIE-4.5-21B-A3B FastDeploy / RTX 4090 Advanced Bring-up

Generated: 2026-08-14T12:43:30

## Executive Summary

- Deployed `baidu/ERNIE-4.5-21B-A3B-Paddle` from a fully local data-disk cache on a single RTX 4090 24GB.
- Serving config: `FastDeploy`, `WINT4`, `max_model_len=32768`, `max_num_seqs=16`, `gpu_memory_utilization=0.92`, `kv_cache_ratio=0.75`, prefix caching enabled, chunked prefill enabled.
- OpenAI-compatible model endpoint is live as `ernie-21b-a3b-wint4` with advertised `max_model_len=32768`.
- This is materially harder than the 0.3B canary: 9 safetensor shards, ~40GB local model cache, MoE-family config, high VRAM pressure, KV-block capacity boundary, and real prefix-cache evidence.

## Deployment Evidence

| Evidence | Observed |
|---|---:|
| Model root | `/root/autodl-tmp/models/fastdeploy/baidu/ERNIE-4.5-21B-A3B-Paddle` |
| Weight shards | 9 / 9 safetensors downloaded |
| Active envelope | full32k |
| GPU after service load | `NVIDIA GeForce RTX 4090, 22450, 24564, 0, 20.24` |
| GPU after probes | `NVIDIA GeForce RTX 4090, 22450, 24564, 95, 204.44` |
| Engine load time | `Worker processes are launched with 89.99057817459106 seconds` |
| KV cache blocks | `Detected 2207 gpu blocks and 0 cpu blocks in cache (block size: 64)` |
| Full-length request capacity | `FastDeploy will be serving 4 running requests if each sequence reaches its maximum length: 32768` |
| Attention/backend evidence | `The current platform supports Flash Attention V3`; `use FastDeploy DeepGEMM`; `Using APPEND ATTN backend` |

## Probe Results

| Probe | Result |
|---|---:|
| MoE reasoning chat | 1.038s, 128 completion tokens |
| Streaming TTFT | 0.041s TTFT, 0.659s total, 98 chunks |
| Long-prefix first pass | 0.901s, prompt 4218 tokens, cached 0 |
| Long-prefix second pass | 0.703s, prompt 4219 tokens, cached 4160 |
| Concurrency 1 | ok 1/1, wall 0.327s |
| Concurrency 2 | ok 2/2, wall 0.331s |
| Concurrency 4 | ok 4/4, wall 0.573s |

## Engineering Notes

- Network failure was isolated from model validity: the first FastDeploy repo-path launch failed during a chunked HF transfer, then a low-concurrency resumable `snapshot_download` completed the local cache.
- Local-path serving avoided repeated downloader entrypoints and made startup deterministic.
- The initially written supervisor proved the full32k envelope was viable, but its healthcheck exit sent SIGHUP to the background gunicorn tree; the final service is therefore owned directly by tmux via `exec fastdeploy serve`.
- Prefix caching is not just enabled by flag: the second 4.2K-token prompt reported `cached_tokens=4160`, validating observable cache reuse.
- 32K context is viable on this 24GB 4090, but the engine reports only 4 full-length running requests at max length; that is the useful KV budget boundary for the case study.

## Artifacts

- Serve script: `/root/autodl-tmp/fd_advanced/scripts/run_ernie21b_wint4_local_full32k.sh`
- Probe script: `/root/autodl-tmp/fd_advanced/scripts/advanced_probe.py`
- Raw probe JSON: `/root/autodl-tmp/fd_advanced/results/advanced_probe_latest.json`
- Engine log: `/root/autodl-tmp/fd_advanced/logs/ernie21b_full32k_tmux.log`
- Envelope status: `/root/autodl-tmp/fd_advanced/reports/envelope_status.tsv`
