#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/root/autodl-tmp/rtx4090_three_engine
MODEL_DIR=/root/autodl-tmp/models/fastdeploy/Qwen/Qwen3-4B
CACHE=/root/autodl-tmp/cache
RESULTS="$ROOT/results"
RAW="$ROOT/raw_json"
LOGS="$ROOT/logs"
SCRIPTS="$ROOT/scripts"
VENV_ROOT=/root/autodl-tmp/venvs
BENCH_VENV="$VENV_ROOT/bench-openai"
VLLM_VENV="$VENV_ROOT/vllm-qwen3-cu12"
VLLM_SPEC="${VLLM_SPEC:-vllm==0.10.2}"
VLLM_TRANSFORMERS_SPEC="${VLLM_TRANSFORMERS_SPEC:-transformers==4.55.4}"
VLLM_TOKENIZERS_SPEC="${VLLM_TOKENIZERS_SPEC:-tokenizers==0.21.4}"
VLLM_NUMPY_SPEC="${VLLM_NUMPY_SPEC:-numpy==2.2.6}"
VLLM_SETUPTOOLS_SPEC="${VLLM_SETUPTOOLS_SPEC:-setuptools==79.0.1}"
SGLANG_VENV="$VENV_ROOT/sglang-qwen3-cu12"
SGLANG_SPEC="${SGLANG_SPEC:-sglang[all]==0.4.10.post2}"
FD_ACTIVATE=/root/autodl-tmp/activate_paddle_fd.sh
START_AT="${START_AT:-fastdeploy}"

mkdir -p "$RESULTS" "$RAW" "$LOGS" "$SCRIPTS" "$VENV_ROOT" "$CACHE"/{huggingface,modelscope,pip,tmp}

export HF_HOME="$CACHE/huggingface"
export HUGGINGFACE_HUB_CACHE="$CACHE/huggingface"
export MODELSCOPE_CACHE="$CACHE/modelscope"
export PIP_CACHE_DIR="$CACHE/pip"
export TMPDIR="$CACHE/tmp"
export TOKENIZERS_PARALLELISM=false

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$LOGS/runner.log" >&2
}

record_note() {
  printf -- '- %s `%s`: %s\n' "$(date -Is)" "$1" "$2" >> "$RESULTS/notes.md"
}

csv_init() {
  cat > "$RESULTS/env_matrix.csv" <<'CSV'
engine,version,install_source,status,python,notes
CSV
  : > "$RESULTS/short_concurrency.csv"
  : > "$RESULTS/long_context.csv"
  : > "$RESULTS/shared_prefix.csv"
  cat > "$RESULTS/notes.md" <<'MD'
# RTX 4090 Three-Engine Qwen3-4B Benchmark Notes

All generated artifacts are under `/root/autodl-tmp/rtx4090_three_engine`.

MD
}

append_env() {
  local engine="$1" version="$2" source="$3" status="$4" python="$5" notes="$6"
  python3 - "$RESULTS/env_matrix.csv" "$engine" "$version" "$source" "$status" "$python" "$notes" <<'PY'
import csv, sys
path, *row = sys.argv[1:]
with open(path, "a", newline="", encoding="utf-8") as fh:
    csv.writer(fh).writerow(row)
PY
}

hygiene() {
  log "service hygiene before engine/variant switch"
  pkill -f 'fastdeploy serve' 2>/dev/null || true
  pkill -f 'vllm serve' 2>/dev/null || true
  pkill -f 'sglang.launch_server' 2>/dev/null || true
  pkill -f 'sglang_router.launch_server' 2>/dev/null || true
  fuser -k 8000/tcp 8188/tcp 8288/tcp 30000/tcp 2>/dev/null || true
  tmux kill-session -t fd 2>/dev/null || true
  tmux kill-session -t vllm 2>/dev/null || true
  tmux kill-session -t sglang 2>/dev/null || true
  sleep 5
}

ensure_venv() {
  local venv="$1"
  if [[ ! -x "$venv/bin/python" ]]; then
    python3 -m venv "$venv"
  fi
  "$venv/bin/python" -m pip install --upgrade pip setuptools wheel
}

ensure_bench_env() {
  log "preparing benchmark/tokenizer environment"
  ensure_venv "$BENCH_VENV"
  timeout 1800 "$BENCH_VENV/bin/python" -m pip install --upgrade transformers huggingface_hub modelscope sentencepiece || {
    record_note bench "dependency install" "non-fatal; benchmark will fall back to approximate prompt lengths if tokenizer import fails"
  }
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
  if timeout 1800 "$BENCH_VENV/bin/python" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-4B", local_dir="$MODEL_DIR", resume_download=True, max_workers=1)
PY
  then
    model_complete && return 0
  fi
  record_note model "Hugging Face" "download failed or incomplete; switching to ModelScope"
  timeout 1800 "$BENCH_VENV/bin/python" - <<PY
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen3-4B", local_dir="$MODEL_DIR")
PY
  model_complete
}

install_vllm() {
  log "preparing vLLM environment ($VLLM_SPEC)"
  ensure_venv "$VLLM_VENV"
  local current
  current="$("$VLLM_VENV/bin/python" -m pip freeze | grep -Ei '^vllm==' | head -1 || true)"
  if [[ "$current" != "${VLLM_SPEC/==/==}" ]]; then
    timeout 1800 "$VLLM_VENV/bin/python" -m pip install --force-reinstall "$VLLM_SPEC" || {
      append_env vllm unknown "pip:$VLLM_SPEC" install_failed "$("$VLLM_VENV/bin/python" -V 2>&1)" "30min timeout or pip failure"
      return 1
    }
  fi
  if timeout 900 "$VLLM_VENV/bin/python" -m pip install --force-reinstall "$VLLM_TRANSFORMERS_SPEC" "$VLLM_TOKENIZERS_SPEC" "$VLLM_NUMPY_SPEC" "$VLLM_SETUPTOOLS_SPEC"; then
    if ! "$VLLM_VENV/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
torch.cuda.init()
print("cuda_init_ok")
PY
    then
      append_env vllm unknown "pip:$VLLM_SPEC" cuda_init_failed "$("$VLLM_VENV/bin/python" -V 2>&1)" "torch CUDA init failed; see logs"
      return 1
    fi
    local version
    version="$("$VLLM_VENV/bin/python" -m pip freeze | grep -Ei '^vllm==' | head -1 || true)"
    append_env vllm "${version:-unknown}" "pip:$VLLM_SPEC;$VLLM_TRANSFORMERS_SPEC;$VLLM_TOKENIZERS_SPEC;$VLLM_NUMPY_SPEC;$VLLM_SETUPTOOLS_SPEC" ok "$("$VLLM_VENV/bin/python" -V 2>&1)" ""
  else
    append_env vllm unknown "pip:$VLLM_TRANSFORMERS_SPEC;$VLLM_TOKENIZERS_SPEC;$VLLM_NUMPY_SPEC;$VLLM_SETUPTOOLS_SPEC" install_failed "$("$VLLM_VENV/bin/python" -V 2>&1)" "vLLM compatibility pin failed"
    return 1
  fi
}

install_sglang() {
  log "preparing SGLang environment ($SGLANG_SPEC)"
  ensure_venv "$SGLANG_VENV"
  if timeout 1800 "$SGLANG_VENV/bin/python" -m pip install --force-reinstall "$SGLANG_SPEC"; then
    if ! "$SGLANG_VENV/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
torch.cuda.init()
print("cuda_init_ok")
PY
    then
      append_env sglang unknown "pip:$SGLANG_SPEC" cuda_init_failed "$("$SGLANG_VENV/bin/python" -V 2>&1)" "torch CUDA init failed; see logs"
      return 1
    fi
    local version
    version="$("$SGLANG_VENV/bin/python" -m pip freeze | grep -Ei '^sglang==' | head -1 || true)"
    append_env sglang "${version:-unknown}" "pip:$SGLANG_SPEC" ok "$("$SGLANG_VENV/bin/python" -V 2>&1)" ""
  else
    append_env sglang unknown "pip:$SGLANG_SPEC" install_failed "$("$SGLANG_VENV/bin/python" -V 2>&1)" "30min timeout or pip failure"
    return 1
  fi
}

record_fd_env() {
  if [[ ! -f "$FD_ACTIVATE" ]]; then
    append_env fastdeploy unknown "/root/autodl-tmp/activate_paddle_fd.sh" missing "unknown" "activation helper missing"
    return 1
  fi
  # shellcheck disable=SC1090
  source "$FD_ACTIVATE"
  local version python
  version="$(python -m pip freeze | grep -Ei '^(fastdeploy|fastdeploy-gpu|paddlepaddle-gpu)==' | paste -sd ';' - || true)"
  python="$(python -V 2>&1)"
  append_env fastdeploy "${version:-unknown}" "/root/autodl-tmp/venvs/paddle-fd" ok "$python" ""
}

write_launcher() {
  local engine="$1" variant="$2" max_len="$3" max_seqs="$4" port="$5" model_id="$6"
  local script="$SCRIPTS/launch_${engine}_${variant}.sh"
  case "$engine" in
    fastdeploy)
      cat > "$script" <<SH
#!/usr/bin/env bash
set -Eeuo pipefail
source "$FD_ACTIVATE"
export HF_HOME="$HF_HOME"
export HUGGINGFACE_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
export MODELSCOPE_CACHE="$MODELSCOPE_CACHE"
export FD_SAMPLING_CLASS=rejection
export FLAGS_use_cuda_managed_memory=false
exec fastdeploy serve \\
  --model "$MODEL_DIR" \\
  --served-model-name "$model_id" \\
  --host 0.0.0.0 \\
  --port "$port" \\
  --tensor-parallel-size 1 \\
  --max-model-len "$max_len" \\
  --max-num-seqs "$max_seqs" \\
  --gpu-memory-utilization 0.88 \\
  --kv-cache-ratio 0.70 \\
  --enable-prefix-caching --enable-chunked-prefill
SH
      ;;
    vllm)
      cat > "$script" <<SH
#!/usr/bin/env bash
set -Eeuo pipefail
source "$VLLM_VENV/bin/activate"
export HF_HOME="$HF_HOME"
export HUGGINGFACE_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
export MODELSCOPE_CACHE="$MODELSCOPE_CACHE"
exec vllm serve "$MODEL_DIR" \\
  --served-model-name "$model_id" \\
  --host 0.0.0.0 \\
  --port "$port" \\
  --tensor-parallel-size 1 \\
  --max-model-len "$max_len" \\
  --gpu-memory-utilization 0.88 \\
  --enable-prefix-caching \\
  --trust-remote-code
SH
      ;;
    sglang)
      cat > "$script" <<SH
#!/usr/bin/env bash
set -Eeuo pipefail
source "$SGLANG_VENV/bin/activate"
export HF_HOME="$HF_HOME"
export HUGGINGFACE_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
export MODELSCOPE_CACHE="$MODELSCOPE_CACHE"
exec python -m sglang.launch_server \\
  --model-path "$MODEL_DIR" \\
  --served-model-name "$model_id" \\
  --host 0.0.0.0 \\
  --port "$port" \\
  --tp 1 \\
  --context-length "$max_len" \\
  --mem-fraction-static 0.88
SH
      ;;
  esac
  chmod +x "$script"
  LAUNCH_SCRIPT="$script"
}

wait_models() {
  local engine="$1" variant="$2" port="$3" expected="$4"
  local out="$RESULTS/models_${engine}_${variant}.json"
  local start now body ids
  start="$(date +%s)"
  while true; do
    if body="$(curl -s --max-time 5 "http://127.0.0.1:${port}/v1/models" 2>/dev/null)"; then
      printf '%s\n' "$body" > "$out"
      ids="$(python3 - "$out" <<'PY' || true
import json, sys
try:
    data=json.load(open(sys.argv[1]))
    print("\n".join(item.get("id","") for item in data.get("data",[])))
except Exception:
    pass
PY
)"
      if printf '%s\n' "$ids" | grep -Fxq "$expected"; then
        log "$engine/$variant served model confirmed: $expected"
        return 0
      fi
    fi
    now="$(date +%s)"
    if (( now - start > 1800 )); then
      record_note "$engine/$variant" "/v1/models" "startup timeout or served model id mismatch; expected $expected; last body: ${body:-empty}"
      return 1
    fi
    sleep 5
  done
}

start_server() {
  local engine="$1" variant="$2" max_len="$3" max_seqs="$4" port="$5"
  local model_id="${engine}_qwen3_4b_${variant}"
  local launch_script server_log
  hygiene
  write_launcher "$engine" "$variant" "$max_len" "$max_seqs" "$port" "$model_id"
  launch_script="$LAUNCH_SCRIPT"
  server_log="$LOGS/server_${engine}_${variant}.log"
  cp "$launch_script" "$RESULTS/launch_${engine}_${variant}.sh"
  tmux new -d -s "$engine" "bash '$launch_script' > '$server_log' 2>&1"
  log "started $engine/$variant in tmux session $engine on port $port"
  if wait_models "$engine" "$variant" "$port" "$model_id"; then
    STARTED_MODEL_ID="$model_id"
    return 0
  fi
  tail -n 200 "$server_log" > "$RESULTS/server_${engine}_${variant}_tail_on_fail.log" || true
  return 1
}

monitor_start() {
  local tag="$1"
  local csv="$RESULTS/gpu_power_${tag}.csv"
  while true; do
    printf '%s,' "$(date +%s)"
    nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits
    sleep 1
  done > "$csv" 2>/dev/null &
  echo $! > "$RESULTS/gpu_power_${tag}.pid"
  GPU_CSV="$csv"
}

monitor_stop() {
  local tag="$1"
  if [[ -s "$RESULTS/gpu_power_${tag}.pid" ]]; then
    kill "$(cat "$RESULTS/gpu_power_${tag}.pid")" 2>/dev/null || true
    rm -f "$RESULTS/gpu_power_${tag}.pid"
  fi
}

bench_one() {
  local engine="$1" variant="$2" port="$3" model_id="$4" case_name="$5" conc="$6" reqs="$7" input="$8" output="$9" prefix="${10}" mode="${11}" csv="${12}" warmup="${13:-0}"
  local tag="${engine}_${variant}_${case_name}_c${conc}_i${input}_p${prefix}_${mode}"
  local gpu_csv raw_json
  monitor_start "$tag"
  gpu_csv="$GPU_CSV"
  raw_json="$RAW/${tag}.json"
  log "benchmark $tag requests=$reqs"
  set +e
  "$BENCH_VENV/bin/python" "$SCRIPTS/bench_openai.py" \
    --base-url "http://127.0.0.1:${port}" \
    --model "$model_id" \
    --engine "$engine" \
    --variant "$variant" \
    --case "$case_name" \
    --input-tokens "$input" \
    --prefix-tokens "$prefix" \
    --question-tokens 128 \
    --output-tokens "$output" \
    --prefix-mode "$mode" \
    --concurrency "$conc" \
    --requests "$reqs" \
    --warmup "$warmup" \
    --tokenizer-path "$MODEL_DIR" \
    --raw-json "$raw_json" \
    --summary-csv "$csv" \
    --gpu-csv "$gpu_csv" \
    2>&1 | tee "$LOGS/bench_${tag}.log"
  local rc=${PIPESTATUS[0]}
  set -e
  monitor_stop "$tag"
  if (( rc != 0 )); then
    record_note "$engine/$variant/$case_name" "$tag" "benchmark client exited rc=$rc"
  fi
}

run_short() {
  local engine="$1" port="$2" model_id
  if ! start_server "$engine" short8k 8192 32 "$port"; then
    record_note "$engine" short8k "server failed; skipping short concurrency"
    return 0
  fi
  model_id="$STARTED_MODEL_ID"
  for conc in 1 4 8 16 32; do
    bench_one "$engine" short8k "$port" "$model_id" short "$conc" 200 512 256 0 none "$RESULTS/short_concurrency.csv" 0
  done
}

run_long_and_shared() {
  local engine="$1" port="$2" model_id
  if ! start_server "$engine" long32k 32768 8 "$port"; then
    record_note "$engine" long32k "server failed; skipping long context and shared prefix"
    return 0
  fi
  model_id="$STARTED_MODEL_ID"
  for input in 1024 4096 8192 16384; do
    for conc in 1 4 8; do
      bench_one "$engine" long32k "$port" "$model_id" long "$conc" 32 "$input" 128 0 none "$RESULTS/long_context.csv" 0
    done
  done
  for prefix in 4096 8192; do
    for conc in 8 16; do
      bench_one "$engine" long32k "$port" "$model_id" shared "$conc" 48 0 128 "$prefix" stable "$RESULTS/shared_prefix.csv" 4
      bench_one "$engine" long32k "$port" "$model_id" shared "$conc" 48 0 128 "$prefix" perturbed "$RESULTS/shared_prefix.csv" 0
    done
  done
}

run_engine() {
  local engine="$1" port="$2"
  log "=== engine $engine begin ==="
  case "$engine" in
    fastdeploy) record_fd_env || { record_note fastdeploy env "missing FastDeploy env"; return 0; } ;;
    vllm) install_vllm || return 0 ;;
    sglang) install_sglang || return 0 ;;
  esac
  run_short "$engine" "$port"
  run_long_and_shared "$engine" "$port"
  hygiene
  log "=== engine $engine done ==="
}

finalize_notes() {
  {
    echo
    echo "## Final Artifact Index"
    echo
    echo "- env_matrix.csv: $RESULTS/env_matrix.csv"
    echo "- short_concurrency.csv: $RESULTS/short_concurrency.csv"
    echo "- long_context.csv: $RESULTS/long_context.csv"
    echo "- shared_prefix.csv: $RESULTS/shared_prefix.csv"
    echo "- raw JSON: $RAW"
    echo "- logs: $LOGS"
    echo
    echo "## Package Versions"
    echo
    for env in "$BENCH_VENV" "$VLLM_VENV" "$SGLANG_VENV"; do
      if [[ -x "$env/bin/python" ]]; then
        echo "### $env"
        "$env/bin/python" -V 2>&1 || true
        "$env/bin/python" -m pip freeze | grep -E 'vllm|sglang|fastdeploy|paddle|torch|flashinfer|triton|transformers' || true
        echo
      fi
    done
    if [[ -f "$FD_ACTIVATE" ]]; then
      echo "### fastdeploy env"
      # shellcheck disable=SC1090
      source "$FD_ACTIVATE"
      python -V 2>&1 || true
      python -m pip freeze | grep -E 'vllm|sglang|fastdeploy|paddle|torch|flashinfer|triton|transformers' || true
    fi
  } >> "$RESULTS/notes.md"
}

main() {
  if [[ "$START_AT" == "fastdeploy" ]]; then
    csv_init
  else
    mkdir -p "$RESULTS"
    [[ -s "$RESULTS/notes.md" ]] || cat > "$RESULTS/notes.md" <<'MD'
# RTX 4090 Three-Engine Qwen3-4B Benchmark Notes

All generated artifacts are under `/root/autodl-tmp/rtx4090_three_engine`.

MD
    [[ -s "$RESULTS/env_matrix.csv" ]] || cat > "$RESULTS/env_matrix.csv" <<'CSV'
engine,version,install_source,status,python,notes
CSV
    [[ -e "$RESULTS/short_concurrency.csv" ]] || : > "$RESULTS/short_concurrency.csv"
    [[ -e "$RESULTS/long_context.csv" ]] || : > "$RESULTS/long_context.csv"
    [[ -e "$RESULTS/shared_prefix.csv" ]] || : > "$RESULTS/shared_prefix.csv"
  fi
  log "runner root: $ROOT"
  log "start_at: $START_AT"
  cp "$SCRIPTS/bench_openai.py" "$RESULTS/bench_openai.py.copy" 2>/dev/null || true
  nvidia-smi > "$RESULTS/nvidia_smi_start.txt"
  df -h / /root/autodl-tmp > "$RESULTS/df_start.txt" || true
  ensure_bench_env
  ensure_model || {
    record_note model "$MODEL_DIR" "model incomplete after HF/ModelScope attempts; aborting matrix"
    finalize_notes
    exit 1
  }
  case "$START_AT" in
    fastdeploy)
      run_engine fastdeploy 8288
      run_engine vllm 8000
      run_engine sglang 30000
      ;;
    vllm)
      run_engine vllm 8000
      run_engine sglang 30000
      ;;
    sglang)
      run_engine sglang 30000
      ;;
    *)
      record_note runner START_AT "unknown START_AT=$START_AT"
      exit 2
      ;;
  esac
  finalize_notes
  nvidia-smi > "$RESULTS/nvidia_smi_end.txt" || true
  df -h / /root/autodl-tmp > "$RESULTS/df_end.txt" || true
  log "all requested engines attempted"
}

main "$@"
