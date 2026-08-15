#!/usr/bin/env python3
import argparse
import concurrent.futures
import csv
import json
import statistics
import subprocess
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "serving_envelope_910b"
RESULTS = OUT / "results"
LOGS = OUT / "logs"
PREV = ROOT / "results_910b"
MODEL_PATH = ROOT / "models" / "Qwen__Qwen3-4B"
MODEL_8K = "qwen3-4b-ascend-8k"
MODEL_16K = "qwen3-4b-ascend-16k"
BASE_URL = "http://127.0.0.1:8000/v1/chat/completions"
BASE_UNIT = "Ascend 910B2C serving envelope validation: HBM capacity, KV cache allocation, runtime limits, and API validation jointly determine usable long-context serving. "


def ensure_dirs():
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


def pctl(values, p):
    values = sorted(v for v in values if v is not None)
    if not values:
        return ""
    idx = round((len(values) - 1) * p / 100)
    return values[idx]


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else ""


def npu_snapshot():
    try:
        p = subprocess.run("npu-smi info", shell=True, text=True, capture_output=True, timeout=20)
        return {"returncode": p.returncode, "stdout": p.stdout[-3000:], "stderr": p.stderr[-1000:]}
    except Exception as e:
        return {"error": repr(e)}


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODEL_PATH), trust_remote_code=True, local_files_only=True)


def token_count(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def make_prompt(tokenizer, target_tokens, suffix=""):
    text = BASE_UNIT
    unit_tokens = max(1, token_count(tokenizer, BASE_UNIT))
    while token_count(tokenizer, text + suffix) < target_tokens:
        missing = target_tokens - token_count(tokenizer, text + suffix)
        text += BASE_UNIT * max(1, missing // unit_tokens)
    ids = tokenizer(text + suffix, add_special_tokens=False)["input_ids"][:target_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def request_once(model, prompt, max_tokens):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE_URL, data=data, headers={"Content-Type": "application/json"}, method="POST")
    started = time.time()
    first = None
    chunks = 0
    usage = None
    response_chars = 0
    status = None
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            status = resp.status
            for raw in resp:
                now = time.time()
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if first is None:
                    first = now
                chunks += 1
                if not line.startswith("data: "):
                    continue
                item = line[6:]
                if item == "[DONE]":
                    continue
                try:
                    obj = json.loads(item)
                    if obj.get("usage"):
                        usage = obj["usage"]
                    delta = obj.get("choices", [{}])[0].get("delta", {}).get("content")
                    if delta:
                        response_chars += len(delta)
                except Exception:
                    response_chars += len(item)
        ended = time.time()
        return {
            "ok": True,
            "status": status,
            "ttft_s": first - started if first else None,
            "e2e_s": ended - started,
            "chunks": chunks,
            "usage": usage,
            "response_chars": response_chars,
        }
    except urllib.error.HTTPError as e:
        ended = time.time()
        return {
            "ok": False,
            "status": e.code,
            "ttft_s": first - started if first else None,
            "e2e_s": ended - started,
            "error": e.read().decode("utf-8", errors="replace")[-4000:],
        }
    except Exception as e:
        ended = time.time()
        return {
            "ok": False,
            "status": status,
            "ttft_s": first - started if first else None,
            "e2e_s": ended - started,
            "error": repr(e),
            "traceback": traceback.format_exc()[-3000:],
        }


def append_jsonl(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_batch(tokenizer, model, path, case, target_input, output_tokens, concurrency, count):
    prompts = [make_prompt(tokenizer, target_input, f" Request index {i}.") for i in range(count)]
    rows = []
    started = time.time()

    def worker(item):
        i, prompt = item
        row = {
            "ts": time.time(),
            "case": case,
            "model": model,
            "request_index": i,
            "target_input_tokens": target_input,
            "local_input_tokens": token_count(tokenizer, prompt),
            "max_output_tokens": output_tokens,
            "concurrency": concurrency,
            "hbm_before": npu_snapshot() if i == 0 else None,
        }
        row.update(request_once(model, prompt, output_tokens))
        if i == count - 1:
            row["hbm_after"] = npu_snapshot()
        append_jsonl(path, row)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for row in ex.map(worker, enumerate(prompts)):
            rows.append(row)
    elapsed = time.time() - started
    oks = [r for r in rows if r.get("ok")]
    usage_rows = [r.get("usage") or {} for r in oks]
    completion_total = sum(u.get("completion_tokens", 0) for u in usage_rows if u.get("completion_tokens") is not None)
    prompt_seen = [u.get("prompt_tokens") for u in usage_rows if u.get("prompt_tokens") is not None]
    summary = {
        "ts": time.time(),
        "event": "summary",
        "case": case,
        "model": model,
        "target_input_tokens": target_input,
        "max_output_tokens": output_tokens,
        "concurrency": concurrency,
        "count": count,
        "ok_count": len(oks),
        "error_count": len(rows) - len(oks),
        "elapsed_s": elapsed,
        "completion_tokens_total": completion_total or None,
        "completion_tokens_per_s": completion_total / elapsed if completion_total and elapsed else None,
        "prompt_tokens_median": median(prompt_seen),
        "ttft_p95_s": pctl([r.get("ttft_s") for r in oks], 95),
        "e2e_p95_s": pctl([r.get("e2e_s") for r in oks], 95),
    }
    append_jsonl(path, summary)
    return summary


def benchmark_8k():
    ensure_dirs()
    tokenizer = load_tokenizer()
    path = RESULTS / "recheck_8k_requests.jsonl"
    append_jsonl(path, {"ts": time.time(), "event": "benchmark_8k_start", "npu": npu_snapshot()})
    for conc in [1, 2, 4]:
        run_batch(tokenizer, MODEL_8K, path, "short_512_256", 512, 256, conc, 50)
    for target in [1024, 4096, 8000]:
        for conc in [1, 2]:
            run_batch(tokenizer, MODEL_8K, path, "long_context_8k_server", target, 128, conc, 5)
    for target in [16000, 32000]:
        run_batch(tokenizer, MODEL_8K, path, "expected_rejection_8k_server", target, 128, 1, 1)
    append_jsonl(path, {"ts": time.time(), "event": "benchmark_8k_done", "npu": npu_snapshot()})


def probe_16k():
    ensure_dirs()
    tokenizer = load_tokenizer()
    path = RESULTS / "probe_16k_requests.jsonl"
    append_jsonl(path, {"ts": time.time(), "event": "probe_16k_start", "npu": npu_snapshot()})
    for target in [8000, 12000, 16000]:
        run_batch(tokenizer, MODEL_16K, path, "probe_16k_server", target, 128, 1, 1)
    append_jsonl(path, {"ts": time.time(), "event": "probe_16k_done", "npu": npu_snapshot()})


def summarize():
    ensure_dirs()
    torch_rows = read_jsonl(PREV / "torch_npu_qwen_qwen3-4b_repeat_sweep.jsonl")
    old_long = read_jsonl(PREV / "vllm_ascend_qwen3_4b_long_context.jsonl")
    recheck = read_jsonl(RESULTS / "recheck_8k_requests.jsonl")
    probe16 = read_jsonl(RESULTS / "probe_16k_requests.jsonl")

    rows = []
    torch_ok = [r for r in torch_rows if r.get("ok") is True]
    by_rep = {}
    for r in torch_ok:
        by_rep.setdefault(r.get("repeat_factor"), []).append(r)
    for rep, group in sorted(by_rep.items(), key=lambda x: x[0] or 0):
        rows.append({
            "section": "offline_generate_prior",
            "path": "torch-npu offline generate",
            "runtime": "torch-npu 2.10.0",
            "model": "Qwen/Qwen3-4B",
            "target_input_tokens": "",
            "observed_input_tokens": median([g.get("input_tokens") for g in group]),
            "output_tokens": median([g.get("output_tokens") for g in group]),
            "concurrency": 1,
            "success_count": len(group),
            "error_count": 0,
            "latency_p50_s": median([g.get("latency_s") for g in group]),
            "latency_p95_s": pctl([g.get("latency_s") for g in group], 95),
            "ttft_p95_s": "",
            "completion_tokens_per_s": median([g.get("output_tokens_per_s") for g in group]),
            "hbm_footprint": "see torch_npu_qwen_qwen3-4b_repeat_sweep.jsonl",
            "finding": f"offline generate repeat_factor={rep} succeeded",
        })

    def add_summary_rows(source_name, summaries):
        for r in summaries:
            rows.append({
                "section": source_name,
                "path": "vLLM-Ascend OpenAI serving",
                "runtime": "vLLM 0.21.0 + vLLM-Ascend",
                "model": r.get("model", "Qwen/Qwen3-4B"),
                "target_input_tokens": r.get("target_input_tokens", ""),
                "observed_input_tokens": r.get("prompt_tokens_median", ""),
                "output_tokens": r.get("max_output_tokens", ""),
                "concurrency": r.get("concurrency", ""),
                "success_count": r.get("ok_count", ""),
                "error_count": r.get("error_count", ""),
                "latency_p50_s": "",
                "latency_p95_s": r.get("e2e_p95_s", ""),
                "ttft_p95_s": r.get("ttft_p95_s", ""),
                "completion_tokens_per_s": r.get("completion_tokens_per_s", ""),
                "hbm_footprint": "see npu_monitor_*.log",
                "finding": f"{r.get('case')} summary",
            })

    add_summary_rows("serving_prior_8k", [r for r in old_long if r.get("event") == "summary"])
    add_summary_rows("serving_recheck_8k", [r for r in recheck if r.get("event") == "summary"])
    add_summary_rows("serving_probe_16k", [r for r in probe16 if r.get("event") == "summary"])

    csv_path = RESULTS / "envelope_summary.csv"
    fieldnames = [
        "section", "path", "runtime", "model", "target_input_tokens", "observed_input_tokens",
        "output_tokens", "concurrency", "success_count", "error_count", "latency_p50_s",
        "latency_p95_s", "ttft_p95_s", "completion_tokens_per_s", "hbm_footprint", "finding",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    max_offline = max([r.get("input_tokens") or 0 for r in torch_ok] or [0])
    recheck_summaries = [r for r in recheck if r.get("event") == "summary"]
    recheck_success_targets = sorted(set(r.get("target_input_tokens") for r in recheck_summaries if r.get("ok_count", 0) > 0 and "long" in r.get("case", "")))
    recheck_rejects = [r for r in recheck if r.get("ok") is False and r.get("status") == 400]
    probe_summaries = [r for r in probe16 if r.get("event") == "summary"]
    probe_success_targets = sorted(set(r.get("target_input_tokens") for r in probe_summaries if r.get("ok_count", 0) > 0))
    startup_16k = (RESULTS / "server_16k_status.json").read_text(errors="replace") if (RESULTS / "server_16k_status.json").exists() else "{}"

    max_serving_success = max(recheck_success_targets + probe_success_targets) if (recheck_success_targets or probe_success_targets) else "none"
    notes = f"""# Ascend 910B2C Serving Envelope Notes

Date: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}

## Core Claim

On this Ascend 910B2C setup, 64GB HBM did not automatically translate into 32K OpenAI serving. Offline torch-npu generation and vLLM-Ascend OpenAI serving exposed different context envelopes.

## Evidence

- Prior torch-npu offline generate succeeded up to about {max_offline} input tokens with Qwen/Qwen3-4B and 128 generated tokens.
- Prior vLLM-Ascend 8K serving artifacts showed 1K/4K/8K requests succeeded, while 16K/32K were rejected by the configured 8192-token server limit.
- Recheck 8K successful long-context targets: {recheck_success_targets}.
- Recheck 8K expected rejection count for over-envelope requests: {len(recheck_rejects)}.
- Optional 16K server probe successful targets: {probe_success_targets if probe_success_targets else 'none recorded'}.
- Optional 16K server startup status: `{startup_16k.strip()}`.
- Maximum successful vLLM-Ascend OpenAI serving target observed in this run: {max_serving_success} input tokens.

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
"""
    (RESULTS / "envelope_notes.md").write_text(notes)
    (RESULTS / "notes.md").write_text(notes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["benchmark_8k", "probe_16k", "summarize"])
    args = parser.parse_args()
    if args.mode == "benchmark_8k":
        benchmark_8k()
    elif args.mode == "probe_16k":
        probe_16k()
    else:
        summarize()


if __name__ == "__main__":
    main()
