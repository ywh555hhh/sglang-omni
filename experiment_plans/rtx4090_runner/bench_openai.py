#!/usr/bin/env python3
import argparse
import csv
import http.client
import json
import math
import os
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse


PHRASE = (
    "Qwen3 serving benchmark text for deterministic latency measurement. "
    "The answer should be concise and stable across repeated requests. "
)


def now_ts():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def percentile(values, q):
    values = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not values:
        return ""
    k = (len(values) - 1) * q / 100.0
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(values[int(k)], 6)
    return round(values[lo] * (hi - k) + values[hi] * (k - lo), 6)


def mean(values):
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return round(statistics.mean(values), 6) if values else ""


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
        if not self.tokenizer:
            return None
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def approx_tokens(self, target_tokens, salt=""):
        if target_tokens <= 0:
            return salt
        text = (PHRASE * max(1, target_tokens // 16)) + salt
        if not self.tokenizer:
            # English words are not one-token exact for Qwen, but service-side usage is recorded.
            return text

        lo = ""
        hi = text
        while self.token_count(hi) < target_tokens:
            hi += PHRASE * 8

        # Binary search by character prefix, then trim on token count.
        left, right = 0, len(hi)
        best = hi
        while left <= right:
            mid = (left + right) // 2
            cand = hi[:mid] + salt
            cnt = self.token_count(cand)
            if cnt is not None and cnt >= target_tokens:
                best = cand
                right = mid - 1
            else:
                left = mid + 1
        return best

    def prompt(self, args, index):
        if args.case == "shared":
            prefix_salt = "" if args.prefix_mode == "stable" else f" request-marker-{index}-{time.time_ns()} "
            prefix = self.approx_tokens(args.prefix_tokens, prefix_salt)
            question = self.approx_tokens(args.question_tokens, f" Question {index}: answer with OK only.")
            return prefix + "\n\n" + question
        return self.approx_tokens(args.input_tokens, f" Request {index}: answer with OK only.")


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
    port = parsed.port
    host = parsed.hostname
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
    chunks = 0
    usage = {}
    status = None
    error = ""
    try:
        conn = conn_cls(host, port=port, timeout=timeout)
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status >= 400:
            raw = resp.read(4096).decode("utf-8", errors="replace")
            return {
                "ok": False,
                "status": status,
                "ttft_s": "",
                "e2e_s": round(time.perf_counter() - t0, 6),
                "tpot_s": "",
                "chunks": chunks,
                "usage": usage,
                "error": raw,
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
            if choices:
                delta = choices[0].get("delta") or {}
                text = delta.get("content")
                if text:
                    chunks += 1
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
        e2e = time.perf_counter() - t0
        ttft = (first_token_at - t0) if first_token_at else e2e
        completion_tokens = usage.get("completion_tokens") or chunks
        denom = max(int(completion_tokens) - 1, 1)
        return {
            "ok": True,
            "status": status,
            "ttft_s": round(ttft, 6),
            "e2e_s": round(e2e, 6),
            "tpot_s": round((e2e - ttft) / denom, 6),
            "chunks": chunks,
            "usage": usage,
            "error": error,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": status,
            "ttft_s": "",
            "e2e_s": round(time.perf_counter() - t0, 6),
            "tpot_s": "",
            "chunks": chunks,
            "usage": usage,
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
    return int(peak) if peak is not None else ""


def git_or_empty(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def summarize(args, records, wall_s):
    oks = [r for r in records if r["ok"]]
    ttft = [r["ttft_s"] for r in oks]
    e2e = [r["e2e_s"] for r in oks]
    tpot = [r["tpot_s"] for r in oks]
    prompt_tokens = []
    completion_tokens = []
    cached_tokens = []
    for rec in oks:
        usage = rec.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        if isinstance(usage.get("prompt_tokens"), int):
            prompt_tokens.append(usage["prompt_tokens"])
        if isinstance(usage.get("completion_tokens"), int):
            completion_tokens.append(usage["completion_tokens"])
        if isinstance(details.get("cached_tokens"), int):
            cached_tokens.append(details["cached_tokens"])

    total_completion = sum(completion_tokens) if completion_tokens else len(oks) * args.output_tokens
    return {
        "ts": now_ts(),
        "engine": args.engine,
        "variant": args.variant,
        "case": args.case,
        "model": args.model,
        "concurrency": args.concurrency,
        "requests": args.requests,
        "success": len(oks),
        "failures": len(records) - len(oks),
        "input_tokens_target": args.input_tokens,
        "prefix_tokens_target": args.prefix_tokens,
        "question_tokens_target": args.question_tokens,
        "output_tokens_target": args.output_tokens,
        "prefix_mode": args.prefix_mode,
        "wall_s": round(wall_s, 6),
        "req_s": round(len(oks) / wall_s, 6) if wall_s else "",
        "output_tok_s": round(total_completion / wall_s, 6) if wall_s else "",
        "ttft_p50_s": percentile(ttft, 50),
        "ttft_p95_s": percentile(ttft, 95),
        "ttft_p99_s": percentile(ttft, 99),
        "tpot_mean_s": mean(tpot),
        "e2e_p50_s": percentile(e2e, 50),
        "e2e_p95_s": percentile(e2e, 95),
        "e2e_p99_s": percentile(e2e, 99),
        "avg_prompt_tokens": mean(prompt_tokens),
        "avg_completion_tokens": mean(completion_tokens),
        "avg_cached_tokens": mean(cached_tokens),
        "peak_vram_mib": peak_vram_from_csv(args.gpu_csv),
        "raw_json": args.raw_json,
        "gpu_csv": args.gpu_csv,
    }


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--case", choices=["short", "long", "shared"], required=True)
    parser.add_argument("--input-tokens", type=int, default=512)
    parser.add_argument("--prefix-tokens", type=int, default=0)
    parser.add_argument("--question-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--prefix-mode", choices=["none", "stable", "perturbed"], default="none")
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--tokenizer-path", default="")
    parser.add_argument("--raw-json", required=True)
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--gpu-csv", default="")
    args = parser.parse_args()

    factory = PromptFactory(args.tokenizer_path)
    if args.warmup:
        warm_prompt = factory.prompt(args, 0)
        for i in range(args.warmup):
            stream_chat(args.base_url, args.model, warm_prompt, min(args.output_tokens, 16), args.timeout)

    records = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = []
        for i in range(args.requests):
            prompt = factory.prompt(args, i)
            futures.append(pool.submit(stream_chat, args.base_url, args.model, prompt, args.output_tokens, args.timeout))
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            rec["index_done"] = i
            records.append(rec)
            if i % max(1, args.requests // 10) == 0:
                print(f"[bench] {args.engine}/{args.case}/{args.variant} done {i}/{args.requests}", flush=True)
    wall_s = time.perf_counter() - t0

    summary = summarize(args, records, wall_s)
    raw = {
        "summary": summary,
        "args": vars(args),
        "meta": {
            "ts": now_ts(),
            "hostname": git_or_empty("hostname"),
            "python": git_or_empty("python3 -V"),
        },
        "records": records,
    }
    raw_path = Path(args.raw_json)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    append_csv(args.summary_csv, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
