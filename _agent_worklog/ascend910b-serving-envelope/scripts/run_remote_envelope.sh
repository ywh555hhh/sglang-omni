#!/usr/bin/env bash
set -u

ROOT=/root/autodl-tmp
OUT=$ROOT/serving_envelope_910b
RESULTS=$OUT/results
LOGS=$OUT/logs
SCRIPTS=$OUT/scripts
MODEL=$ROOT/models/Qwen__Qwen3-4B
VENV=$ROOT/venvs/vllm_ascend

mkdir -p "$RESULTS" "$LOGS" "$SCRIPTS" \
  "$ROOT/hf_home" "$ROOT/hf_cache" "$ROOT/modelscope_cache" "$ROOT/pip_cache" \
  "$ROOT/vllm_cache/root_dot_cache_vllm" "$ROOT/xdg_cache" \
  "$ROOT/torchinductor_cache" "$ROOT/triton_cache"

if [ ! -e /root/.cache/vllm ]; then
  mkdir -p /root/.cache
  ln -s "$ROOT/vllm_cache/root_dot_cache_vllm" /root/.cache/vllm
elif [ ! -L /root/.cache/vllm ]; then
  mv /root/.cache/vllm "$ROOT/vllm_cache/root_dot_cache_vllm.pre_envelope.$(date +%s)" 2>/dev/null || true
  ln -s "$ROOT/vllm_cache/root_dot_cache_vllm" /root/.cache/vllm
fi

if [ ! -f "$VENV/bin/activate" ] && [ -f "$ROOT/venvs/vllm-ascend/bin/activate" ]; then
  VENV=$ROOT/venvs/vllm-ascend
fi

export HF_HOME=$ROOT/hf_home
export HUGGINGFACE_HUB_CACHE=$ROOT/hf_cache
export TRANSFORMERS_CACHE=$ROOT/hf_home/transformers
export MODELSCOPE_CACHE=$ROOT/modelscope_cache
export PIP_CACHE_DIR=$ROOT/pip_cache
export XDG_CACHE_HOME=$ROOT/xdg_cache
export VLLM_CACHE_ROOT=$ROOT/vllm_cache
export TORCHINDUCTOR_CACHE_DIR=$ROOT/torchinductor_cache
export TRITON_CACHE_DIR=$ROOT/triton_cache
export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false

source "$VENV/bin/activate"

{
  date
  uname -a
  cat /etc/os-release
  npu-smi info
  python -V
  python - <<'PY'
import torch
print("torch", torch.__version__)
try:
    import torch_npu
    print("torch_npu", torch_npu.__version__)
    print("npu_count", torch.npu.device_count())
except Exception as e:
    print("torch_npu_error", repr(e))
try:
    import vllm
    print("vllm", vllm.__version__)
except Exception as e:
    print("vllm_error", repr(e))
try:
    import vllm_ascend
    print("vllm_ascend ok")
except Exception as e:
    print("vllm_ascend_error", repr(e))
PY
  env | grep -E 'ASCEND|ATB|CANN|NPU|HCCL|HF_HOME|HUGGINGFACE|MODELSCOPE|VLLM|XDG|TORCHINDUCTOR|TRITON' | sort
  df -h /root /root/autodl-tmp
  ls -ld /root/.cache/vllm || true
} > "$OUT/env.txt" 2>&1

pip freeze > "$OUT/pip_freeze.txt" 2>&1

stop_port() {
  fuser -k 8000/tcp >/dev/null 2>&1 || true
  sleep 3
}

wait_ready() {
  local models_path=$1
  local seconds=$2
  local i=0
  while [ "$i" -lt "$seconds" ]; do
    if curl -s --max-time 5 http://127.0.0.1:8000/v1/models > "$models_path"; then
      if grep -q '"data"' "$models_path"; then
        return 0
      fi
    fi
    sleep 5
    i=$((i + 5))
  done
  return 1
}

start_monitor() {
  local out=$1
  while true; do
    date +%s
    npu-smi info
    sleep 2
  done > "$out" 2>&1 &
  echo $!
}

run_server() {
  local max_len=$1
  local served=$2
  local log=$3
  python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --served-model-name "$served" \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len "$max_len" \
    --trust-remote-code \
    > "$log" 2>&1 &
  echo $!
}

stop_port

monitor_pid=$(start_monitor "$LOGS/npu_monitor_8k.log")
server_pid=$(run_server 8192 qwen3-4b-ascend-8k "$LOGS/server_8k.log")
echo "{\"server_pid\":$server_pid,\"started_at\":$(date +%s)}" > "$RESULTS/server_8k_status.json"
if wait_ready "$RESULTS/models_8k.json" 300; then
  python "$SCRIPTS/serving_envelope_runner.py" benchmark_8k > "$LOGS/benchmark_8k_stdout.log" 2>&1
  echo "{\"status\":\"ready_and_benchmarked\",\"server_pid\":$server_pid,\"finished_at\":$(date +%s)}" > "$RESULTS/server_8k_status.json"
else
  echo "{\"status\":\"startup_failed_or_timeout\",\"server_pid\":$server_pid,\"finished_at\":$(date +%s)}" > "$RESULTS/server_8k_status.json"
fi
kill "$server_pid" >/dev/null 2>&1 || true
kill "$monitor_pid" >/dev/null 2>&1 || true
stop_port

if grep -q '"ready_and_benchmarked"' "$RESULTS/server_8k_status.json"; then
  monitor_pid=$(start_monitor "$LOGS/npu_monitor_16k.log")
  server_pid=$(run_server 16384 qwen3-4b-ascend-16k "$LOGS/server_16k_attempt.log")
  echo "{\"server_pid\":$server_pid,\"started_at\":$(date +%s)}" > "$RESULTS/server_16k_status.json"
  if wait_ready "$RESULTS/models_16k.json" 900; then
    python "$SCRIPTS/serving_envelope_runner.py" probe_16k > "$LOGS/probe_16k_stdout.log" 2>&1
    echo "{\"status\":\"ready_and_probed\",\"server_pid\":$server_pid,\"finished_at\":$(date +%s)}" > "$RESULTS/server_16k_status.json"
  else
    if kill -0 "$server_pid" >/dev/null 2>&1; then
      echo "{\"status\":\"startup_timeout_15min\",\"server_pid\":$server_pid,\"finished_at\":$(date +%s)}" > "$RESULTS/server_16k_status.json"
    else
      echo "{\"status\":\"startup_process_exited\",\"server_pid\":$server_pid,\"finished_at\":$(date +%s)}" > "$RESULTS/server_16k_status.json"
    fi
  fi
  kill "$server_pid" >/dev/null 2>&1 || true
  kill "$monitor_pid" >/dev/null 2>&1 || true
  stop_port
else
  echo "{\"status\":\"skipped_because_8k_recheck_failed\",\"finished_at\":$(date +%s)}" > "$RESULTS/server_16k_status.json"
fi

python "$SCRIPTS/serving_envelope_runner.py" summarize > "$LOGS/summarize_stdout.log" 2>&1
cp "$RESULTS/envelope_notes.md" "$OUT/envelope_notes.md"
cp "$RESULTS/envelope_notes.md" "$OUT/notes.md"
echo ENVELOPE_DONE > "$OUT/done.flag"
