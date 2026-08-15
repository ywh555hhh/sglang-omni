# RTX 4090 Three-Engine Qwen3-4B Benchmark Notes

All generated artifacts are under `/root/autodl-tmp/rtx4090_three_engine`.

- 2026-08-14T21:07:03+00:00 `vllm/short8k`: /v1/models
- 2026-08-14T21:07:03+00:00 `vllm`: short8k
- 2026-08-14T21:37:09+00:00 `vllm/long32k`: /v1/models
- 2026-08-14T21:37:09+00:00 `vllm`: long32k
- 2026-08-14T22:26:38+00:00 `sglang/short8k`: /v1/models
- 2026-08-14T22:26:38+00:00 `sglang`: short8k

## Final Artifact Index

- env_matrix.csv: /root/autodl-tmp/rtx4090_three_engine/results/env_matrix.csv
- short_concurrency.csv: /root/autodl-tmp/rtx4090_three_engine/results/short_concurrency.csv
- long_context.csv: /root/autodl-tmp/rtx4090_three_engine/results/long_context.csv
- shared_prefix.csv: /root/autodl-tmp/rtx4090_three_engine/results/shared_prefix.csv
- raw JSON: /root/autodl-tmp/rtx4090_three_engine/raw_json
- logs: /root/autodl-tmp/rtx4090_three_engine/logs

## Package Versions

### /root/autodl-tmp/venvs/bench-openai
Python 3.12.3
transformers==5.15.0

### /root/autodl-tmp/venvs/vllm-qwen3-cu12
Python 3.12.3
torch==2.8.0
torchaudio==2.8.0
torchvision==0.23.0
transformers==4.55.4
triton==3.4.0
vllm==0.10.2

### /root/autodl-tmp/venvs/sglang-qwen3-cu12
Python 3.12.3
torch==2.7.1
torch_memory_saver==0.0.9.post1
torchao==0.9.0
triton==3.3.1

### fastdeploy env
Python 3.12.3
fastdeploy-gpu==2.5.0
flash_mask @ https://paddle-qa.bj.bcebos.com/ernie/flash_mask-4.0.post20260128-py3-none-any.whl#sha256=6d833a4b9ba242188e511f1435e6df956bc936ac1c4939d7c4a75db905d8c23c
flashinfer-python-paddle==0.4.1.1
paddlecodec==0.2.0
paddleformers==1.1.1
paddlepaddle-gpu==3.3.1
transformers==4.57.6
triton==3.7.1

## Final Run Status

- FastDeploy completed short concurrency, long context, and shared-prefix matrices successfully with 25 raw JSON files.
- vLLM completed the same 25-run matrix after pinning to a CUDA 12 compatible stack: vllm==0.10.2, torch==2.8.0+cu128, transformers==4.55.4, tokenizers==0.21.4, numpy==2.2.6, setuptools==79.0.1.
- vLLM latest 0.27.1 was not usable on this driver because it installed torch 2.13.0+cu130; the first 0.10.2 attempt also required tokenizer and numpy pins.
- SGLang latest 0.5.17 installed torch 2.11.0+cu130 and could not see CUDA on driver CUDA 12.8. The pinned CUDA 12 attempt sglang-all==0.4.10.post2 exceeded the 30 minute stop condition before the sglang package completed, so SGLang is recorded as install_failed with no benchmark rows.
- Final CSV row counts: short_concurrency 10 rows, long_context 24 rows, shared_prefix 16 rows. All benchmark rows have failures=0.
