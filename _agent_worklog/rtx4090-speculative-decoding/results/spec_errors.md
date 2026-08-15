# Speculative Decoding Error Log

## mtp_k1 startup failure

- served model: `spec-mtp-k1`
- speculative config: `{"method":"mtp","num_speculative_tokens":1}`
- server log: `/root/autodl-tmp/spec_decode_4090/logs/server_mtp_k1.log`

```text
INFO 08-15 04:14:54 [__init__.py:216] Automatically detected platform cuda.
[1;36m(APIServer pid=144606)[0;0m INFO 08-15 04:14:57 [api_server.py:1896] vLLM API server version 0.10.2
[1;36m(APIServer pid=144606)[0;0m INFO 08-15 04:14:57 [utils.py:328] non-default args: {'model_tag': '/root/autodl-tmp/models/fastdeploy/Qwen/Qwen3-4B', 'host': '0.0.0.0', 'model': '/root/autodl-tmp/models/fastdeploy/Qwen/Qwen3-4B', 'trust_remote_code': True, 'max_model_len': 8192, 'served_model_name': ['spec-mtp-k1'], 'gpu_memory_utilization': 0.88, 'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 1}}
[1;36m(APIServer pid=144606)[0;0m The argument `trust_remote_code` is to be used with Auto classes. It has no effect here and is ignored.
[1;36m(APIServer pid=144606)[0;0m INFO 08-15 04:15:03 [__init__.py:742] Resolved architecture: Qwen3ForCausalLM
[1;36m(APIServer pid=144606)[0;0m INFO 08-15 04:15:03 [__init__.py:1815] Using max model len 8192
[1;36m(APIServer pid=144606)[0;0m Traceback (most recent call last):
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/bin/vllm", line 6, in <module>
[1;36m(APIServer pid=144606)[0;0m     sys.exit(main())
[1;36m(APIServer pid=144606)[0;0m              ^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/vllm/entrypoints/cli/main.py", line 54, in main
[1;36m(APIServer pid=144606)[0;0m     args.dispatch_function(args)
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/vllm/entrypoints/cli/serve.py", line 50, in cmd
[1;36m(APIServer pid=144606)[0;0m     uvloop.run(run_server(args))
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/uvloop/__init__.py", line 96, in run
[1;36m(APIServer pid=144606)[0;0m     return __asyncio.run(
[1;36m(APIServer pid=144606)[0;0m            ^^^^^^^^^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "/usr/lib/python3.12/asyncio/runners.py", line 194, in run
[1;36m(APIServer pid=144606)[0;0m     return runner.run(main)
[1;36m(APIServer pid=144606)[0;0m            ^^^^^^^^^^^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "/usr/lib/python3.12/asyncio/runners.py", line 118, in run
[1;36m(APIServer pid=144606)[0;0m     return self._loop.run_until_complete(task)
[1;36m(APIServer pid=144606)[0;0m            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "uvloop/loop.pyx", line 1518, in uvloop.loop.Loop.run_until_complete
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/uvloop/__init__.py", line 48, in wrapper
[1;36m(APIServer pid=144606)[0;0m     return await main
[1;36m(APIServer pid=144606)[0;0m            ^^^^^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/vllm/entrypoints/openai/api_server.py", line 1941, in run_server
[1;36m(APIServer pid=144606)[0;0m     await run_server_worker(listen_address, sock, args, **uvicorn_kwargs)
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/vllm/entrypoints/openai/api_server.py", line 1961, in run_server_worker
[1;36m(APIServer pid=144606)[0;0m     async with build_async_engine_client(
[1;36m(APIServer pid=144606)[0;0m   File "/usr/lib/python3.12/contextlib.py", line 210, in __aenter__
[1;36m(APIServer pid=144606)[0;0m     return await anext(self.gen)
[1;36m(APIServer pid=144606)[0;0m            ^^^^^^^^^^^^^^^^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/vllm/entrypoints/openai/api_server.py", line 179, in build_async_engine_client
[1;36m(APIServer pid=144606)[0;0m     async with build_async_engine_client_from_engine_args(
[1;36m(APIServer pid=144606)[0;0m   File "/usr/lib/python3.12/contextlib.py", line 210, in __aenter__
[1;36m(APIServer pid=144606)[0;0m     return await anext(self.gen)
[1;36m(APIServer pid=144606)[0;0m            ^^^^^^^^^^^^^^^^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/vllm/entrypoints/openai/api_server.py", line 205, in build_async_engine_client_from_engine_args
[1;36m(APIServer pid=144606)[0;0m     vllm_config = engine_args.create_engine_config(usage_context=usage_context)
[1;36m(APIServer pid=144606)[0;0m                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/vllm/engine/arg_utils.py", line 1337, in create_engine_config
[1;36m(APIServer pid=144606)[0;0m     speculative_config = self.create_speculative_config(
[1;36m(APIServer pid=144606)[0;0m                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/vllm/engine/arg_utils.py", line 1095, in create_speculative_config
[1;36m(APIServer pid=144606)[0;0m     return SpeculativeConfig(**self.speculative_config)
[1;36m(APIServer pid=144606)[0;0m            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[1;36m(APIServer pid=144606)[0;0m   File "/root/autodl-tmp/venvs/vllm-qwen3-cu12/lib/python3.12/site-packages/pydantic/_internal/_dataclasses.py", line 121, in __init__
[1;36m(APIServer pid=144606)[0;0m     s.__pydantic_validator__.validate_python(ArgsKwargs(args, kwargs), self_instance=s)
[1;36m(APIServer pid=144606)[0;0m pydantic_core._pydantic_core.ValidationError: 1 validation error for SpeculativeConfig
[1;36m(APIServer pid=144606)[0;0m method
[1;36m(APIServer pid=144606)[0;0m   Input should be 'ngram', 'eagle', 'eagle3', 'medusa', 'mlp_speculator', 'draft_model', 'deepseek_mtp', 'ernie_mtp' or 'qwen3_next_mtp' [type=literal_error, input_value='mtp', input_type=str]
[1;36m(APIServer pid=144606)[0;0m     For further information visit https://errors.pydantic.dev/2.13/v/literal_error
```


## Discarded polluted ngram rows

- Discarded rows from an initial ngram retry where the runner started spec-ngram-k1 but benchmarked spec-ngram-k4 because a shell loop variable leaked in hygiene(); fixed before rerunning ngram variants. Lines before: 17, after: 13.
