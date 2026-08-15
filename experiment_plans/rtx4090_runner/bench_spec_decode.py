#!/usr/bin/env python3
import argparse
import csv
import http.client
import json
import math
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse


CODE_SNIPPET = """
You are completing a production-quality Python module.

```python
class RollingWindowStats:
    def __init__(self, max_items: int):
        self.max_items = max_items
        self.values = []

    def add(self, value: float) -> None:
        self.values.append(value)
        if len(self.values) > self.max_items:
            self.values.pop(0)

    def mean(self) -> float:
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)
```

Continue the module with type hints, tests, docstrings, and careful edge-case handling.
"""

RAG_FRAGMENT = """
Incident report fragment:
The inference service received a burst of requests sharing a long customer policy prefix.
The first requests had high prefill latency, while later requests had lower TTFT when the
prefix cache remained resident. During mixed traffic, unrelated long prefixes displaced
some cached blocks. Operators observed that output length, prefix stability, and concurrency
changed the benefit more than the model name alone. The safe recommendation was to measure
cache hit rate and tail latency before enabling the feature by default.
"""

QA_FRAGMENT = """
Explain a nuanced engineering tradeoff. Consider operational cost, debugging difficulty,
latency, tail behavior, and when a mechanism should be enabled only after measurement.
Use concrete examples but do not assume one technique is universally best.
"""


def percentile(values, q):
    vals = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not vals:
        return ""
    k = (len(vals) - 1) * q / 100.0
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(vals[int(k)], 6)
    return round(vals[lo] * (hi - k) + vals[hi] * (k - lo), 6)


def mean(values):
    vals = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return round(statistics.mean(vals), 6) if vals else ""


class PromptFactory:
    def __init__(self, tokenizer_path):
        self.tokenizer = None
        if tokenizer_path:
            try:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
            except Exception as exc:
                print(f"[bench] tokenizer unavailable, using approximate prompts: {exc}", flush=True)

    def token_count(self, text):
        if self.tokenizer is None:
            return None
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def fill_to_tokens(self, seed, target_tokens, salt):
        text = (seed.strip() + "\n") * max(1, target_tokens // 80)
        text += f"\nRequest marker: {salt}\n"
        if self.tokenizer is None:
            return text
        while self.token_count(text) < target_tokens:
            text += seed.strip() + "\n"
        left, right = 0, len(text)
        best = text
        while left <= right:
            mid = (left + right) // 2
            cand = text[:mid] + f"\nRequest marker: {salt}\n"
            count = self.token_count(cand)
            if count is not None and count >= target_tokens:
                best = cand
                right = mid - 1
            else:
                left = mid + 1
        return best

    def prompt(self, workload, index):
        if workload == "code":
            return self.fill_to_tokens(CODE_SNIPPET, 2048, f"code-{index}")
        if workload == "rag":
            repeated = RAG_FRAGMENT * 8
            return self.fill_to_tokens(
                repeated + "\nExtract the main findings as compact JSON and a bullet summary.\n",
                6144,
                f"rag-{index}",
            )
        if workload == "qa":
            return self.fill_to_tokens(QA_FRAGMENT, 1024, f"qa-{index}")
        raise ValueError(f"unknown workload: {workload}")


def parse_sse(line):
    line = line.strip()
    if not line or not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return "[DONE]"
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def stream_chat(base_url, model, prompt, max_tokens, timeout):
    parsed = urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    path_prefix = parsed.path.rstrip("/")
    path = f"{path_prefix}/v1/chat/completions" if path_prefix else "/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}

    t0 = time.perf_counter()
    first_token_at = None
    last_token_at = None
    inter_token_latencies = []
    chunks = 0
    usage = {}
    finish_reason = ""
    status = None
    try:
        conn = conn_cls(parsed.hostname, port=parsed.port, timeout=timeout)
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status >= 400:
            return {
                "ok": False,
                "status": status,
                "ttft_s": "",
                "e2e_s": round(time.perf_counter() - t0, 6),
                "tpot_s": "",
                "itl": [],
                "chunks": chunks,
                "usage": usage,
                "finish_reason": finish_reason,
                "error": resp.read(4096).decode("utf-8", errors="replace"),
            }
        while True:
            raw = resp.readline()
            if not raw:
                break
            event = parse_sse(raw.decode("utf-8", errors="replace"))
            if not event:
                continue
            if event == "[DONE]":
                break
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            finish_reason = choices[0].get("finish_reason") or finish_reason
            text = (choices[0].get("delta") or {}).get("content")
            if text:
                now = time.perf_counter()
                chunks += 1
                if first_token_at is None:
                    first_token_at = now
                if last_token_at is not None:
                    inter_token_latencies.append(now - last_token_at)
                last_token_at = now
        e2e = time.perf_counter() - t0
        ttft = (first_token_at - t0) if first_token_at is not None else e2e
        completion_tokens = usage.get("completion_tokens") or chunks
        denom = max(int(completion_tokens) - 1, 1)
        return {
            "ok": True,
            "status": status,
            "ttft_s": round(ttft, 6),
            "e2e_s": round(e2e, 6),
            "tpot_s": round((e2e - ttft) / denom, 6),
            "itl": inter_token_latencies,
            "chunks": chunks,
            "usage": usage,
            "finish_reason": finish_reason,
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": status,
            "ttft_s": "",
            "e2e_s": round(time.perf_counter() - t0, 6),
            "tpot_s": "",
            "itl": [],
            "chunks": chunks,
            "usage": usage,
            "finish_reason": finish_reason,
            "error": repr(exc),
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass


def peak_vram_from_csv(path):
    if not path or not os.path.exists(path):
        return ""
    peak = None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                try:
                    mem = float(parts[3])
                except ValueError:
                    continue
                peak = mem if peak is None else max(peak, mem)
            elif len(parts) == 3:
                try:
                    mem = float(parts[2])
                except ValueError:
                    continue
                peak = mem if peak is None else max(peak, mem)
    return int(peak) if peak is not None else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--num-speculative-tokens", default="")
    parser.add_argument("--workload", choices=["code", "rag", "qa"], required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--tokenizer-path", default="")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--raw-json", required=True)
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--gpu-csv", default="")
    parser.add_argument("--acceptance-rate", default="unknown")
    args = parser.parse_args()

    factory = PromptFactory(args.tokenizer_path)
    prompts = [factory.prompt(args.workload, i) for i in range(args.requests)]

    # Warmup keeps first-request engine setup noise out of the measured rows.
    warm_prompt = factory.prompt(args.workload, "warmup")
    stream_chat(args.base_url, args.model, warm_prompt, min(args.max_tokens, 16), args.timeout)

    t0 = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        pending = [
            pool.submit(stream_chat, args.base_url, args.model, prompt, args.max_tokens, args.timeout)
            for prompt in prompts
        ]
        for future in as_completed(pending):
            results.append(future.result())
    wall = time.perf_counter() - t0

    oks = [r for r in results if r["ok"]]
    failures = len(results) - len(oks)
    ttft = [r["ttft_s"] for r in oks]
    tpot = [r["tpot_s"] for r in oks]
    e2e = [r["e2e_s"] for r in oks]
    itl = [x for r in oks for x in r["itl"]]
    completion_tokens = [
        r["usage"].get("completion_tokens") for r in oks if isinstance(r.get("usage", {}).get("completion_tokens"), int)
    ]
    total_completion = sum(completion_tokens) if completion_tokens else len(oks) * args.max_tokens

    raw_path = Path(args.raw_json)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_doc = {
        "args": vars(args),
        "wall_s": round(wall, 6),
        "results": results,
    }
    raw_path.write_text(json.dumps(raw_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    row = {
        "model": args.model,
        "method": args.method,
        "num_speculative_tokens": args.num_speculative_tokens,
        "workload": args.workload,
        "concurrency": args.concurrency,
        "requests": args.requests,
        "successes": len(oks),
        "failures": failures,
        "output_tok_s": round(total_completion / wall, 6) if wall > 0 else "",
        "req_s": round(len(oks) / wall, 6) if wall > 0 else "",
        "ttft_p95_s": percentile(ttft, 95),
        "tpot_p95_s": percentile(tpot, 95),
        "itl_p95_s": percentile(itl, 95),
        "e2e_p95_s": percentile(e2e, 95),
        "acceptance_rate": args.acceptance_rate,
        "peak_vram_mib": peak_vram_from_csv(args.gpu_csv),
        "raw_json": str(raw_path),
        "gpu_csv": args.gpu_csv,
    }

    csv_path = Path(args.summary_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)

    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
