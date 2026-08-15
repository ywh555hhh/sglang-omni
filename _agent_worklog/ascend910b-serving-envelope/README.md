# Ascend 910B2C Serving Envelope Worklog

Date: 2026-08-15

## Scope

This worklog archives a focused serving-envelope study for a single Ascend 910B2C card. The blog question is:

> Does 64GB HBM automatically imply long-context OpenAI serving capability?

The answer supported by this run is narrower and safer:

> HBM capacity is necessary but not sufficient. On this setup, offline torch-npu generation reached about 30K input tokens, an 8K vLLM-Ascend server reproduced the prior 8K serving envelope and rejected 16K/32K under that configuration, and a bounded 16K vLLM-Ascend follow-up started and served a 16K-class probe. A 32K serving configuration was not established by HBM alone.

This is not a 910B2C-vs-4090 ranking and not a production-readiness claim.

## Execution Summary

- Reused prior 910B evidence from `_agent_worklog/ascend910b-validation/` and `/root/autodl-tmp/results_910b`.
- Ran the new remote plan from `ascend910b_serving_envelope_todo_plan.md`.
- Kept all remote models, venvs, caches, logs, JSONL, CSV, and temporary files under `/root/autodl-tmp`.
- Used tmux for the remote orchestrator and both serving phases.
- Left `/usr/local/Ascend` untouched and did not install Paddle/FastDeploy.
- Confirmed the remote NPU was idle after the run.

## Key Results

| Path | Server/config | Max successful serving target | Over-envelope behavior |
| --- | --- | ---: | --- |
| torch-npu offline generate | direct `generate()` | about 30,721 input tokens | not an OpenAI serving path |
| vLLM-Ascend recheck | `max_model_len=8192` | 8,000 input tokens | 16K/32K requests rejected by API validation |
| vLLM-Ascend follow-up | `max_model_len=16384` | 16,000 input tokens | 32K serving was not established in this run |

Short 8K-server recheck:

- 512 input / 256 output, concurrency 1/2/4, 50 requests each.
- All short-request groups succeeded.

Long-context 8K-server recheck:

- 1K/4K/8K input targets succeeded at concurrency 1 and 2.
- 16K/32K targets produced expected validation rejections under the 8192-token server limit.

Optional 16K follow-up:

- Server started with `max_model_len=16384`.
- 8K, 12K, and 16K target probes succeeded with 128 output tokens.

## Blog-Safe Claims

Safe:

- 64GB HBM did not by itself establish 32K OpenAI serving on this setup.
- Offline generation and OpenAI-compatible serving exposed different usable context envelopes.
- The envelope moved when the server configuration moved from 8K to 16K, showing the limit was not raw HBM capacity alone.
- vLLM-Ascend runtime/server/API behavior, KV allocation, and `max_model_len` shaped the usable context envelope.

Unsafe:

- Do not claim Ascend 910B2C cannot serve 32K in general.
- Do not claim 910B2C is faster or slower than 4090.
- Do not claim production serving readiness.
- Do not claim reproduction of specialized sparse-attention kernels.

## Artifact Map

- `results/envelope_summary.csv`: compact table for offline-vs-serving comparison.
- `results/envelope_notes.md` and `results/notes.md`: blog-safe notes and outline.
- `results/recheck_8k_requests.jsonl`: 8K-server request results.
- `results/probe_16k_requests.jsonl`: 16K-server probe results.
- `results/models_8k.json` and `results/models_16k.json`: `/v1/models` responses.
- `results/server_8k_status.json` and `results/server_16k_status.json`: startup/probe status.
- `logs/server_8k.log` and `logs/server_16k_attempt.log`: server logs.
- `logs/npu_monitor_8k.log` and `logs/npu_monitor_16k.log`: lightweight NPU monitor logs.
- `env.txt` and `pip_freeze.txt`: environment and package evidence.
- `scripts/`: reproducibility scripts used for the remote run.
- `SHA256SUMS`: checksums for archived files.

## Resume Commands

Inspect the core summary:

```bash
sed -n '1,120p' _agent_worklog/ascend910b-serving-envelope/results/envelope_summary.csv
sed -n '1,180p' _agent_worklog/ascend910b-serving-envelope/results/envelope_notes.md
```

Verify archived checksums:

```bash
cd _agent_worklog/ascend910b-serving-envelope
shasum -a 256 -c SHA256SUMS
```
