# RTX 4090 Qwen3-4B Serving Baseline

Date: 2026-08-15

## Scope

This archive preserves a single-GPU RTX 4090 serving benchmark session for Qwen3-4B across FastDeploy, vLLM, and SGLang bring-up attempts. The benchmark used OpenAI-compatible serving endpoints, explicit service hygiene before engine or variant switches, `/v1/models` confirmation before benchmark runs, tmux for long tasks, and `/root/autodl-tmp` for remote models, environments, logs, benchmark outputs, and temporary downloads.

The completed performance data is a FastDeploy vs vLLM baseline on the same RTX 4090 and Qwen3-4B workload shapes. SGLang is archived as an environment and package-compatibility failure, not as a measured serving datapoint.

## What Was Completed

- Built a unified OpenAI-compatible streaming benchmark client at `experiment_plans/rtx4090_runner/bench_openai.py`.
- Built an experiment runner at `experiment_plans/rtx4090_runner/run_matrix.sh` covering setup, service cleanup, server launch, `/v1/models` verification, GPU sampling, raw JSON capture, and CSV aggregation.
- Completed FastDeploy and vLLM benchmark matrices on Qwen3-4B:
  - short concurrency: 512 target input tokens, 256 target output tokens, concurrency 1/4/8/16/32, 200 requests per point;
  - long context: 1K/4K/8K/16K target input tokens, 128 target output tokens, concurrency 1/4/8;
  - shared prefix: 4K/8K shared prefix, stable vs perturbed controls, concurrency 8/16.
- Preserved the primary result CSVs locally in `results/` and raw remote artifacts under `/root/autodl-tmp/rtx4090_three_engine/`.

## Result Inventory

- `results/env_matrix.csv`: FastDeploy OK, vLLM OK after CUDA 12 compatibility pins, SGLang install failed before benchmark rows.
- `results/short_concurrency.csv`: 10 benchmark rows, 5 FastDeploy + 5 vLLM, failures 0.
- `results/long_context.csv`: 24 benchmark rows, 12 FastDeploy + 12 vLLM, failures 0.
- `results/shared_prefix.csv`: 16 benchmark rows, 8 FastDeploy + 8 vLLM, failures 0.
- Remote raw JSON: `/root/autodl-tmp/rtx4090_three_engine/raw_json/`, 50 files.
- Remote logs: `/root/autodl-tmp/rtx4090_three_engine/logs/`, 58 files.

## Useful Numerical Anchors

- Short-request concurrency at concurrency 32:
  - FastDeploy: 7.78 req/s, 1849.85 output tok/s, TTFT p95 0.255s, E2E p95 4.198s.
  - vLLM: 9.17 req/s, 2122.12 output tok/s, TTFT p95 0.045s, E2E p95 3.610s.
- Long-context 16K input at concurrency 8:
  - FastDeploy: 1.52 req/s, TTFT p95 0.226s, E2E p95 2.327s.
  - vLLM: 1.55 req/s, TTFT p95 0.118s, E2E p95 2.269s.
- Shared-prefix runs recorded service-side cached-token evidence where exposed. FastDeploy reported average cached tokens close to the 4K/8K prefix sizes; vLLM rows are still valid latency rows, but cached-token exposure was not consistently populated in the CSV.

## Claim Boundary

Safe to say:

- This is a reproducible RTX 4090 single-card serving baseline for Qwen3-4B on FastDeploy and vLLM.
- The session produced comparable short-concurrency, long-context, and shared-prefix workload data with raw JSON/log preservation.
- The SGLang result is useful environment evidence: the attempted CUDA/package stack did not reach a benchmarkable server inside the stop condition.
- The shared-prefix matrix is useful cache-behavior evidence, but it is not a paper-grade early-prefix invalidation study.

Do not say:

- Do not call this a complete three-engine performance leaderboard.
- Do not claim SGLang serving performance was measured.
- Do not generalize the 4090 single-card results to H100/B200 cluster features, NVLink, expert parallelism, or P/D disaggregation.
- Do not claim production readiness or maximum-tuned leaderboard numbers.

## Remote Artifact Paths

- Experiment root: `/root/autodl-tmp/rtx4090_three_engine/`
- Results: `/root/autodl-tmp/rtx4090_three_engine/results/`
- Raw JSON: `/root/autodl-tmp/rtx4090_three_engine/raw_json/`
- Logs: `/root/autodl-tmp/rtx4090_three_engine/logs/`
- Model directory: `/root/autodl-tmp/models/fastdeploy/Qwen/Qwen3-4B`
- Benchmark venv: `/root/autodl-tmp/venvs/bench-openai`
- vLLM venv: `/root/autodl-tmp/venvs/vllm-qwen3-cu12`
- SGLang venv: `/root/autodl-tmp/venvs/sglang-qwen3-cu12`
- FastDeploy activation helper: `/root/autodl-tmp/activate_paddle_fd.sh`

## Resume Commands

```bash
cd /root/autodl-tmp/rtx4090_three_engine
ls -lh results
cat results/env_matrix.csv
python3 - <<'PY'
import csv
for name in ["short_concurrency.csv", "long_context.csv", "shared_prefix.csv"]:
    with open("results/" + name, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_engine = {}
    failures = 0
    for row in rows:
        by_engine[row["engine"]] = by_engine.get(row["engine"], 0) + 1
        failures += int(float(row.get("failures") or 0))
    print(name, len(rows), by_engine, "failures", failures)
PY
```

## Local Archive Paths

- Plan: `experiment_plans/rtx4090_todo_plan.md`
- Benchmark client: `experiment_plans/rtx4090_runner/bench_openai.py`
- Matrix runner: `experiment_plans/rtx4090_runner/run_matrix.sh`
- Result CSV copies: `_agent_worklog/rtx4090-qwen3-serving/results/`
- Checksums: `_agent_worklog/rtx4090-qwen3-serving/SHA256SUMS`
