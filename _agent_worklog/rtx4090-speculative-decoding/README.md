# RTX 4090 Speculative Decoding Worklog

Date: 2026-08-15

This archive preserves the RTX 4090 / Qwen3-4B speculative decoding experiment for the question: "Speculative Decoding / MTP is not universal; when is it worth enabling?"

## Scope

- Hardware: single RTX 4090 24GB.
- Model: `Qwen/Qwen3-4B`, local path `/root/autodl-tmp/models/fastdeploy/Qwen/Qwen3-4B`.
- Engine measured: vLLM OpenAI-compatible server.
- vLLM stack: `vllm==0.10.2`, `torch==2.8.0`, `transformers==4.55.4`, `tokenizers==0.21.4`, `numpy==2.2.6`, `setuptools==79.0.1`.
- Remote experiment root: `/root/autodl-tmp/spec_decode_4090`.
- Local archive: `_agent_worklog/rtx4090-speculative-decoding`.

All remote models, virtualenvs, caches, logs, raw JSON, and result files were kept under `/root/autodl-tmp`.

## What Was Measured

Authoritative result table:

- `results/spec_summary.csv`

Decision and boundary files:

- `results/spec_decision_table.md`
- `results/spec_errors.md`

Raw evidence:

- `raw_json/`
- `logs/`

The final valid matrix contains 60 benchmark rows and 0 benchmark failures:

- baseline: `code`, `rag`, `qa` x concurrency `1 / 4 / 8 / 16` = 12 rows
- ngram speculative fallback k=1/2/3/4: each `code`, `rag`, `qa` x concurrency `1 / 4 / 8 / 16` = 48 rows
- raw benchmark JSON files: 60

Each variant startup path cleaned the old service and port, then validated `/v1/models` before running benchmark rows.

## Main Result

The useful result is not "speculative decoding always helps." It is the opposite: this run gives a measured boundary for when the overhead is worth paying.

| Workload | Best same-concurrency variant | Speedup vs baseline | Latency tradeoff | Recommendation |
| --- | --- | --- | --- | --- |
| code | ngram k=4 c=1 | 0.994x | p95 E2E worse: 2.828s vs 2.811s | avoid by default |
| rag | ngram k=4 c=16 | 1.073x | p95 E2E improved: 4.577s vs 4.816s | enable for this measured shape |
| qa | ngram k=4 c=1 | 1.029x | p95 E2E improved: 2.703s vs 2.759s | only test first |

Interpretation:

- Repeated or extractive RAG-shaped prompts benefited modestly from ngram/prompt-lookup speculative decoding.
- Code completion did not benefit in this setup; the best measured ngram point was slightly slower than baseline.
- Open-ended QA showed only a small gain, too small to treat as a general default.

## MTP Boundary

Generic MTP was attempted with:

```json
{"method":"mtp","num_speculative_tokens":1}
```

It failed vLLM 0.10.2 speculative config validation for this Qwen3-4B setup. The accepted methods in the error did not include generic `mtp`; they included specialized methods such as `deepseek_mtp`, `ernie_mtp`, and `qwen3_next_mtp`.

Therefore, this archive did not measure MTP throughput. It measured baseline vLLM and the ngram/prompt-lookup fallback. The MTP startup failure is preserved in `results/spec_errors.md`.

## Claim Boundary

Safe claims:

- On this RTX 4090 / Qwen3-4B / vLLM 0.10.2 setup, speculative decoding is workload-dependent.
- ngram/prompt-lookup speculative decoding was most useful on repeated RAG-shaped text and only modestly useful there.
- The experiment produced a negative/guardrail result for code completion: enabling speculative decoding by default was not supported.
- Generic MTP was not usable through the attempted vLLM config and should not be described as measured.

Non-claims:

- Do not claim MTP speedup from this run.
- Do not generalize these numbers to H100/B200, multi-GPU serving, other model families, or production traffic.
- Do not infer acceptance rate from throughput; it was unavailable in the captured telemetry.
- Do not treat the ngram fallback as equivalent to model-assisted draft decoding.

## Reproduction Notes

Remote environment root:

```bash
cd /root/autodl-tmp/spec_decode_4090
```

Main local scripts:

```bash
experiment_plans/rtx4090_runner/run_spec_decode_matrix.sh
experiment_plans/rtx4090_runner/bench_spec_decode.py
experiment_plans/rtx4090_runner/postprocess_spec_decode.py
```

Important remote paths:

```bash
/root/autodl-tmp/spec_decode_4090/results/spec_summary.csv
/root/autodl-tmp/spec_decode_4090/results/spec_decision_table.md
/root/autodl-tmp/spec_decode_4090/results/spec_errors.md
/root/autodl-tmp/spec_decode_4090/raw_json/
/root/autodl-tmp/spec_decode_4090/logs/
```

The authoritative CSV excludes an early polluted ngram retry caused by a shell loop variable leak in the runner hygiene function. The bug was fixed and the valid ngram matrix was rerun; the discarded rows are documented in `results/spec_errors.md`.
