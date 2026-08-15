#!/usr/bin/env python3
import csv
import sys
from pathlib import Path


def as_float(row, key):
    try:
        return float(row[key])
    except Exception:
        return None


def peak_vram_from_csv(path):
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    peak = None
    with p.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = [part.strip() for part in line.split(",")]
            idx = 3 if len(parts) >= 4 else 2 if len(parts) == 3 else None
            if idx is None:
                continue
            try:
                mem = float(parts[idx])
            except ValueError:
                continue
            peak = mem if peak is None else max(peak, mem)
    return str(int(peak)) if peak is not None else ""


def rewrite_summary(path):
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    fieldnames = rows[0].keys()
    for row in rows:
        if not row.get("peak_vram_mib"):
            row["peak_vram_mib"] = peak_vram_from_csv(row.get("gpu_csv", ""))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_decision_table(rows, out):
    baseline = {
        (r["workload"], r["concurrency"]): r
        for r in rows
        if r["method"] == "baseline"
    }
    lines = [
        "# Speculative Decoding Decision Table",
        "",
        "| Workload | Best same-concurrency variant | Speedup vs baseline | Latency tradeoff | Acceptance behavior | Recommendation |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for workload in ["code", "rag", "qa"]:
        candidates = []
        for row in rows:
            if row["method"] == "baseline" or row["workload"] != workload:
                continue
            base = baseline.get((workload, row["concurrency"]))
            if base is None:
                continue
            row_rate = as_float(row, "output_tok_s")
            base_rate = as_float(base, "output_tok_s")
            row_e2e = as_float(row, "e2e_p95_s")
            base_e2e = as_float(base, "e2e_p95_s")
            if not row_rate or not base_rate:
                continue
            candidates.append((row_rate / base_rate, row, base, row_e2e, base_e2e))
        if not candidates:
            lines.append(f"| {workload} | incomplete | unknown | incomplete | unknown | only test first |")
            continue
        speedup, row, base, row_e2e, base_e2e = max(candidates, key=lambda item: item[0])
        if row_e2e is None or base_e2e is None:
            tradeoff = "p95 E2E unknown"
            latency_ok = False
        elif row_e2e <= base_e2e:
            tradeoff = f"p95 E2E improved ({row_e2e:.3f}s vs {base_e2e:.3f}s)"
            latency_ok = True
        else:
            tradeoff = f"p95 E2E worse ({row_e2e:.3f}s vs {base_e2e:.3f}s)"
            latency_ok = False
        if speedup >= 1.05 and latency_ok:
            recommendation = "enable for this measured shape"
        elif speedup < 1.0:
            recommendation = "avoid by default"
        else:
            recommendation = "only test first"
        variant = f"{row['method']} k={row['num_speculative_tokens']} c={row['concurrency']}"
        lines.append(
            f"| {workload} | {variant} | {speedup:.3f}x | {tradeoff} | "
            f"acceptance_rate unavailable in current telemetry | {recommendation} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- Speedup is compared against the baseline row with the same workload and concurrency.",
        "- Acceptance rate is marked unknown because it was not exposed in vLLM response metadata or captured server metrics; do not infer it from throughput.",
        "- MTP generic `method=mtp` failed validation in vLLM 0.10.2 for Qwen3-4B, so the measured speculative variants are ngram/prompt-lookup fallback rows.",
        "- This table is specific to RTX 4090, Qwen3-4B, vLLM 0.10.2, and the prompts in this run.",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/autodl-tmp/spec_decode_4090")
    results = root / "results"
    rows = rewrite_summary(results / "spec_summary.csv")
    write_decision_table(rows, results / "spec_decision_table.md")


if __name__ == "__main__":
    main()
