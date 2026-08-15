#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/root/autodl-tmp/spec_decode_4090
RESULTS="$ROOT/results"
RAW="$ROOT/raw_json"
LOGS="$ROOT/logs"
SCRIPTS="$ROOT/scripts"
CACHE=/root/autodl-tmp/cache
MODEL_DIR="${MODEL_DIR:-/root/autodl-tmp/models/fastdeploy/Qwen/Qwen3-4B}"
VENV="${VENV:-/root/autodl-tmp/venvs/vllm-qwen3-cu12}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.88}"
REQUESTS="${REQUESTS:-50}"
FINAL_REQUESTS="${FINAL_REQUESTS:-200}"
RUN_FINAL="${RUN_FINAL:-0}"
BASE_URL=http://127.0.0.1:8000

mkdir -p "$RESULTS" "$RAW" "$LOGS" "$SCRIPTS" "$CACHE"/{huggingface,modelscope,pip,tmp}

export HF_HOME="$CACHE/huggingface"
export HUGGINGFACE_HUB_CACHE="$CACHE/huggingface"
export MODELSCOPE_CACHE="$CACHE/modelscope"
export PIP_CACHE_DIR="$CACHE/pip"
export TMPDIR="$CACHE/tmp"
export TOKENIZERS_PARALLELISM=false

SUMMARY="$RESULTS/spec_summary.csv"
ERRORS="$RESULTS/spec_errors.md"
DECISION="$RESULTS/spec_decision_table.md"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$LOGS/runner.log" >&2
}

hygiene() {
  log "service hygiene before variant switch"
  pkill -f 'vllm serve' 2>/dev/null || true
  pkill -f 'vllm.entrypoints.openai.api_server' 2>/dev/null || true
  fuser -k 8000/tcp 2>/dev/null || true
  tmux kill-session -t vllm_spec_base 2>/dev/null || true
  local session_k
  for session_k in 1 2 3 4; do
    tmux kill-session -t "vllm_spec_mtp_k${session_k}" 2>/dev/null || true
    tmux kill-session -t "vllm_spec_ngram_k${session_k}" 2>/dev/null || true
  done
  tmux kill-session -t gpu_monitor_spec 2>/dev/null || true
  sleep 5
}

model_complete() {
  [[ -s "$MODEL_DIR/config.json" ]] || return 1
  [[ -s "$MODEL_DIR/tokenizer.json" || -s "$MODEL_DIR/vocab.json" ]] || return 1
  find "$MODEL_DIR" -maxdepth 1 -type f -name '*.safetensors' -size +100M | grep -q .
}

ensure_model() {
  if model_complete; then
    log "model already complete at $MODEL_DIR"
    return 0
  fi
  log "model incomplete; trying Hugging Face single-worker resume download"
  mkdir -p "$MODEL_DIR"
  if timeout 1800 "$VENV/bin/python" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-4B", local_dir="$MODEL_DIR", resume_download=True, max_workers=1)
PY
  then
    model_complete && return 0
  fi
  log "Hugging Face download failed/incomplete; trying ModelScope"
  timeout 1800 "$VENV/bin/python" - <<PY
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen3-4B", local_dir="$MODEL_DIR")
PY
  model_complete
}

write_header_files() {
  cat > "$ERRORS" <<'MD'
# Speculative Decoding Error Log

MD
  : > "$SUMMARY"
}

start_gpu_monitor() {
  local variant="$1"
  local workload="$2"
  local gpu_csv="$LOGS/gpu_power_${variant}_${workload}.csv"
  tmux kill-session -t gpu_monitor_spec 2>/dev/null || true
  tmux new-session -d -s gpu_monitor_spec "while true; do date +%s; nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits; sleep 1; done > '$gpu_csv'"
  echo "$gpu_csv"
}

stop_gpu_monitor() {
  tmux kill-session -t gpu_monitor_spec 2>/dev/null || true
}

start_server() {
  local variant="$1"
  local served_model="$2"
  local spec_config="$3"
  local session="vllm_spec_${variant}"
  local server_log="$LOGS/server_${variant}.log"
  hygiene
  log "starting server variant=$variant served_model=$served_model spec_config=${spec_config:-none}"
  local cmd
  if [[ -n "$spec_config" ]]; then
    cmd="cd /root/autodl-tmp && source '$VENV/bin/activate' && export CUDA_VISIBLE_DEVICES=0 HF_HOME='$HF_HOME' HUGGINGFACE_HUB_CACHE='$HUGGINGFACE_HUB_CACHE' MODELSCOPE_CACHE='$MODELSCOPE_CACHE' && exec vllm serve '$MODEL_DIR' --served-model-name '$served_model' --host 0.0.0.0 --port 8000 --max-model-len '$MAX_MODEL_LEN' --gpu-memory-utilization '$GPU_UTIL' --trust-remote-code --speculative-config '$spec_config' 2>&1 | tee '$server_log'"
  else
    cmd="cd /root/autodl-tmp && source '$VENV/bin/activate' && export CUDA_VISIBLE_DEVICES=0 HF_HOME='$HF_HOME' HUGGINGFACE_HUB_CACHE='$HUGGINGFACE_HUB_CACHE' MODELSCOPE_CACHE='$MODELSCOPE_CACHE' && exec vllm serve '$MODEL_DIR' --served-model-name '$served_model' --host 0.0.0.0 --port 8000 --max-model-len '$MAX_MODEL_LEN' --gpu-memory-utilization '$GPU_UTIL' --trust-remote-code 2>&1 | tee '$server_log'"
  fi
  tmux new-session -d -s "$session" "$cmd"
  for _ in $(seq 1 180); do
    if curl -fsS "$BASE_URL/v1/models" > "$RESULTS/models_${variant}.json"; then
      if grep -q "$served_model" "$RESULTS/models_${variant}.json"; then
        log "confirmed /v1/models for $served_model"
        return 0
      fi
    fi
    if grep -Ei 'error|exception|traceback|valueerror|runtimeerror' "$server_log" >/tmp/spec_server_err.$$ 2>/dev/null; then
      if ! tmux has-session -t "$session" 2>/dev/null; then
        break
      fi
    fi
    sleep 2
  done
  {
    echo "## ${variant} startup failure"
    echo
    echo "- served model: \`${served_model}\`"
    echo "- speculative config: \`${spec_config:-none}\`"
    echo "- server log: \`${server_log}\`"
    echo
    echo '```text'
    tail -80 "$server_log" 2>/dev/null || true
    echo '```'
    echo
  } >> "$ERRORS"
  log "server failed for $variant"
  return 1
}

bench_one() {
  local variant="$1"
  local served_model="$2"
  local method="$3"
  local k="$4"
  local workload="$5"
  local conc="$6"
  local requests="$7"
  local gpu_csv raw
  gpu_csv="$(start_gpu_monitor "$variant" "${workload}_c${conc}")"
  raw="$RAW/${variant}_${workload}_c${conc}.json"
  log "benchmark variant=$variant workload=$workload concurrency=$conc requests=$requests"
  "$VENV/bin/python" "$SCRIPTS/bench_spec_decode.py" \
    --base-url "$BASE_URL" \
    --model "$served_model" \
    --method "$method" \
    --num-speculative-tokens "$k" \
    --workload "$workload" \
    --concurrency "$conc" \
    --requests "$requests" \
    --max-tokens 256 \
    --tokenizer-path "$MODEL_DIR" \
    --summary-csv "$SUMMARY" \
    --raw-json "$raw" \
    --gpu-csv "$gpu_csv" \
    --acceptance-rate unknown \
    2>&1 | tee -a "$LOGS/bench_${variant}_${workload}_c${conc}.log"
  stop_gpu_monitor
}

run_variant_matrix() {
  local variant="$1"
  local served_model="$2"
  local method="$3"
  local k="$4"
  local requests="$REQUESTS"
  if [[ "$RUN_FINAL" == "1" ]]; then
    requests="$FINAL_REQUESTS"
  fi
  for workload in code rag qa; do
    for conc in 1 4 8 16; do
      bench_one "$variant" "$served_model" "$method" "$k" "$workload" "$conc" "$requests"
    done
  done
}

try_mtp_smoke() {
  log "trying focused MTP smoke"
  if start_server "mtp_k1" "spec-mtp-k1" '{"method":"mtp","num_speculative_tokens":1}'; then
    {
      echo "## mtp generic config unexpectedly started"
      echo
      echo "- The generic \`method=mtp\` config started; full matrix should be rerun with explicit MTP variants if this is desired."
      echo
    } >> "$ERRORS"
    hygiene
    return 0
  fi
  hygiene
  return 1
}

write_decision_table() {
  "$VENV/bin/python" - "$SUMMARY" "$DECISION" <<'PY'
import csv
import statistics
import sys
from collections import defaultdict

summary, out = sys.argv[1:]
rows = list(csv.DictReader(open(summary, encoding="utf-8"))) if summary else []
groups = defaultdict(list)
for row in rows:
    groups[row["workload"]].append(row)

def f(row, key):
    try:
        return float(row[key])
    except Exception:
        return None

lines = [
    "# Speculative Decoding Decision Table",
    "",
    "| Workload | Best variant by output tok/s | Speedup vs baseline | Latency tradeoff | Acceptance behavior | Recommendation |",
    "| --- | --- | --- | --- | --- | --- |",
]
for workload in ["code", "rag", "qa"]:
    wr = groups.get(workload, [])
    base = [r for r in wr if r["method"] == "baseline"]
    specs = [r for r in wr if r["method"] != "baseline"]
    if not base or not specs:
        lines.append(f"| {workload} | incomplete | unknown | incomplete | unknown | only test first |")
        continue
    base_rate = statistics.mean([x for r in base if (x := f(r, "output_tok_s")) is not None])
    best = max(specs, key=lambda r: f(r, "output_tok_s") or -1)
    best_rate = f(best, "output_tok_s") or 0
    speedup = best_rate / base_rate if base_rate else 0
    base_e2e = statistics.mean([x for r in base if (x := f(r, "e2e_p95_s")) is not None])
    best_e2e = f(best, "e2e_p95_s")
    if best_e2e is None:
        tradeoff = "latency unknown"
    elif best_e2e <= base_e2e:
        tradeoff = f"p95 E2E not worse ({best_e2e:.3f}s vs {base_e2e:.3f}s baseline avg)"
    else:
        tradeoff = f"p95 E2E worse ({best_e2e:.3f}s vs {base_e2e:.3f}s baseline avg)"
    rec = "enable for this shape" if speedup >= 1.08 and best_e2e <= base_e2e * 1.05 else "only test first"
    if speedup < 1.0:
        rec = "avoid by default"
    best_name = f"{best['method']} k={best['num_speculative_tokens']} c={best['concurrency']}"
    lines.append(f"| {workload} | {best_name} | {speedup:.3f}x | {tradeoff} | acceptance_rate unavailable in current telemetry | {rec} |")
lines += [
    "",
    "## Notes",
    "",
    "- Acceptance rate is marked unknown unless exposed by vLLM logs, response metadata, or metrics; do not infer it from throughput.",
    "- This table is specific to RTX 4090, Qwen3-4B, vLLM 0.10.2, and the prompts in this run.",
]
open(out, "w", encoding="utf-8").write("\\n".join(lines) + "\\n")
PY
}

main() {
  log "spec decode runner start"
  ensure_model
  cp "$0" "$RESULTS/run_spec_decode_matrix.sh.copy"
  cp "$SCRIPTS/bench_spec_decode.py" "$RESULTS/bench_spec_decode.py.copy" 2>/dev/null || true
  "$VENV/bin/python" -V | tee "$RESULTS/python_version.txt"
  "$VENV/bin/python" -m pip freeze | grep -E '^(vllm|torch|transformers|tokenizers|numpy|setuptools)==' | tee "$RESULTS/package_versions.txt"
  nvidia-smi | tee "$RESULTS/nvidia_smi_start.txt"
  if [[ "${REINIT_RESULTS:-1}" == "1" ]]; then
    write_header_files
  fi

  if [[ "${START_VARIANT:-all}" == "all" ]]; then
    if start_server "base" "spec-base" ""; then
      run_variant_matrix "base" "spec-base" "baseline" ""
    else
      log "baseline failed; stopping"
      exit 1
    fi

    if ! try_mtp_smoke; then
      log "MTP unavailable; falling back to ngram variants"
    fi
  fi

  if [[ "${START_VARIANT:-all}" == "all" || "${START_VARIANT:-all}" == "ngram" ]]; then
    local spec_k cfg
    for spec_k in 1 2 3 4; do
      cfg="{\"method\":\"ngram\",\"num_speculative_tokens\":${spec_k},\"prompt_lookup_min\":5,\"prompt_lookup_max\":5}"
      if start_server "ngram_k${spec_k}" "spec-ngram-k${spec_k}" "$cfg"; then
        run_variant_matrix "ngram_k${spec_k}" "spec-ngram-k${spec_k}" "ngram" "$spec_k"
      fi
    done
  else
    log "START_VARIANT=${START_VARIANT:-all} has no runnable section"
  fi

  hygiene
  nvidia-smi | tee "$RESULTS/nvidia_smi_end.txt"
  write_decision_table
  log "spec decode runner complete"
}

main "$@"
