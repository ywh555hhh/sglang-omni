# Ascend 910B2C Serving Envelope Notes

Date: 2026-08-15 04:12:45 UTC

## Core Claim

On this Ascend 910B2C setup, 64GB HBM did not automatically translate into 32K OpenAI serving. Offline torch-npu generation and vLLM-Ascend OpenAI serving exposed different context envelopes.

## Evidence

- Prior torch-npu offline generate succeeded up to about 30721 input tokens with Qwen/Qwen3-4B and 128 generated tokens.
- Prior vLLM-Ascend 8K serving artifacts showed 1K/4K/8K requests succeeded, while 16K/32K were rejected by the configured 8192-token server limit.
- Recheck 8K successful long-context targets: [1024, 4096, 8000].
- Recheck 8K expected rejection count for over-envelope requests: 2.
- Optional 16K server probe successful targets: [8000, 12000, 16000].
- Optional 16K server startup status: `{"status":"ready_and_probed","server_pid":76061,"finished_at":1786766968}`.
- Maximum successful vLLM-Ascend OpenAI serving target observed in this run: 16000 input tokens.

## Blog-Safe Interpretation

- HBM capacity is necessary but not sufficient for long-context serving.
- Usable serving context is shaped by server `max_model_len`, runtime KV allocation, graph/cache behavior, API validation, and engine support.
- The previous 8K envelope was a server-configuration envelope, not a hardware proof. In the bounded follow-up, a 16K server started and served a 16K-class probe.
- The blog-safe conclusion should therefore be: HBM capacity alone did not establish 32K serving; changing serving configuration changed the usable envelope, and the envelope still depended on runtime/server/API behavior.

## Non-Claims

- This is not a 910B2C-vs-4090 performance ranking.
- This does not prove Ascend cannot serve 32K in general.
- This does not prove 32K serving readiness; a 32K-serving configuration was not established in this run.
- This does not claim production readiness.
- This does not reproduce specialized sparse-attention kernels.

## One-Figure Blog Outline

Figure: side-by-side bars for `torch-npu offline generate max observed input tokens`, `8K server max successful input tokens`, and `16K server max successful input tokens`.

Draft outline:

1. Motivation: why HBM capacity alone is an incomplete mental model.
2. Setup: Ascend 910B2C, CANN 9.0.0, torch-npu 2.10.0, Qwen3-4B, vLLM-Ascend.
3. Offline path: torch-npu generate reaches about 30K input tokens.
4. Serving path: OpenAI server 8K envelope recheck and over-envelope validation errors.
5. 16K follow-up: startup and request probe succeeded, updating the conclusion from "8K only" to "configuration/runtime envelope."
6. Remaining gap: 32K OpenAI serving was not established by 64GB HBM alone.
7. Takeaway: long-context serving is an envelope, not a memory-size scalar.

## Key Files

- `results/envelope_summary.csv`
- `results/recheck_8k_requests.jsonl`
- `results/probe_16k_requests.jsonl`
- `results/models_8k.json`
- `results/models_16k.json`
- `logs/server_8k.log`
- `logs/server_16k_attempt.log`
- `logs/npu_monitor_8k.log`
- `logs/npu_monitor_16k.log`
