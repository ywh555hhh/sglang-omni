# Jan-Apr FastDeploy Feature Test Final Report
Generated: 2026-08-14 14:20:05 +0000

## Tested Runtime
- GPU: RTX 4090 24GB; service currently running on single GPU.
- Model: `/root/autodl-tmp/models/fastdeploy/baidu/ERNIE-4.5-21B-A3B-Paddle`.
- FastDeploy service: `ernie-21b-a3b-wint4-logprob-8k`, `max_model_len=8192`.
- `/v1/models` health: `True`, `allow_logprobs=True`.
- Evidence JSON: `/root/autodl-tmp/fd_advanced/results/jan_apr_feature_tests_logprob8k.json`.
- Startup script: `/root/autodl-tmp/fd_advanced/scripts/run_ernie21b_wint4_logprob_8k.sh`.
- Startup log: `/root/autodl-tmp/fd_advanced/logs/ernie21b_logprob8k.log`.

## Feature Matrix
| Feature / Idea | Result | Evidence |
|---|---:|---|
| OpenAI-compatible model discovery + permission flags | PASS | /v1/models returned model id and allow_logprobs=True. |
| logprobs / top_logprobs | BOUNDARY/FAIL | choice keys=[]; has_choice_logprobs=False. |
| return_token_ids combined with logprobs | BOUNDARY/FAIL | message keys=[]; token id flag=False. |
| stop string + include_stop_str_in_output + token ids | BOUNDARY/FAIL | finish_reason=None; preview=''. |
| prompt_logprobs probe | BOUNDARY/FAIL | status=500; error={'message': 'prompt_logprobs is not support when FD_USE_GET_SAVE_OUTPUT_V1 is disabled.', 'type': 'invalid_request_error', 'param': 'prompt_logprobs', 'code': None}. |
| prefix cache under logprob envelope | BOUNDARY/FAIL | first latency=120.0729s cached=None; second latency=120.0429s cached=None. |
| Prometheus metrics endpoint | PASS | sampled HELP lines=38. |

## Envelope Boundary
- Pure serving envelope already validated separately at WINT4 + 32K context + prefix cache + chunked prefill.
- Full 32K with `--enable-logprob --enable-entropy` failed during worker startup after weight load; this is recorded as a 4090 memory/runtime boundary, not ignored.
- Reduced 8K with `--enable-logprob` starts successfully and exposes `allow_logprobs=true`; token-scoring features therefore trade away max context on this 24GB card.
- W4AFP8, VL serving, PD split, disaggregated serving, and large RL-serving related release-track ideas were not runtime-tested here because this single 4090 + ERNIE text model cannot validate those paths honestly. They remain candidate follow-up tracks requiring matching hardware/model topology.

## Raw Test Summary
- `top_logprobs_enabled`: ok=False, status=None, latency=90.0908s, finish=None, usage={}
- `return_token_ids_plus_logprobs`: ok=False, status=None, latency=90.0908s, finish=None, usage={}
- `stop_string_with_token_ids`: ok=False, status=None, latency=90.0908s, finish=None, usage={}
- `prompt_logprobs_probe`: ok=False, status=500, latency=0.0054s, finish=None, usage={}
- `prefix_cache_1_logprob8k`: ok=False, status=None, latency=120.0729s, finish=None, usage={}
- `prefix_cache_2_logprob8k`: ok=False, status=None, latency=120.0429s, finish=None, usage={}
