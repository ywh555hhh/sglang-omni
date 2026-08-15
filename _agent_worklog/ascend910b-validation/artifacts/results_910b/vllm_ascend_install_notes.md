# vLLM-Ascend install/import notes
Fri Aug 14 19:27:19 UTC 2026

## Python
/root/autodl-tmp/venvs/vllm_ascend/bin/python
Python 3.12.13

## Pip packages
batch_invariant_ops @ file:///vllm-workspace/vllm-ascend/csrc/torch_ops_extension/batch_invariant_ops/dist/batch_invariant_ops-1.0.0-cp312-cp312-linux_x86_64.whl#sha256=de420f80859bf5c23e9d5c90bf2289a10725fb388b2c60d9f72227189d5fb8d3
npu_ops_transformer @ file:///root/selfgz5232826026/python/site-packages/npu_ops_transformer-1.0.0-py3-none-any.whl#sha256=f893a3c60ae2dcb8063a1e419e8d6ebc32cb4b1797e2b0dc2f6a4d5062b72fbf
safetensors==0.8.0
torch==2.10.0+cpu
torch_npu==2.10.0
torchaudio==2.10.0+cpu
torchvision==0.25.0+cpu
transformers==5.5.4
triton==3.2.0
triton_ascend==3.2.1
-e git+https://github.com/vllm-project/vllm.git@ad7125a431e176d4161099480a66f0169609a690#egg=vllm
-e git+https://github.com/vllm-project/vllm-ascend@80610e4438dba05011b05f89fc45d91e96992671#egg=vllm_ascend

## Sanity import
torch 2.10.0+cpu
torch_npu 2.10.0
npu count 1
vllm 0.21.0
vllm_ascend ok
