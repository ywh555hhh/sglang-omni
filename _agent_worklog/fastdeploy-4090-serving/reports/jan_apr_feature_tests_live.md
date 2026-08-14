# Jan-Apr Feature Live Tests

## Current Service Tests

- Model endpoint: ernie-21b-a3b-wint4 max_model_len 32768
- Metrics exposed: 38 sampled HELP lines

| Test | Status | OK | Evidence |
|---|---:|---:|---|
| return_token_ids | 200 | True | `{'message': {'role': 'assistant', 'content': 'FastDeploy API feature test', 'multimodal_content': None, 'reasoning_content': None, 'audio_content': None, 'tool_calls': None, 'prompt_token_ids': [100273, 2969, 93963, 69705, 10035, 31282, 94035, 25566, 44534, 4064, 5930, 1167, 93977, 23, 92267, 93963,` |
| stop_string | 200 | True | `{'message': {'role': 'assistant', 'content': 'FastDeploy API feature test</s>', 'multimodal_content': None, 'reasoning_content': None, 'audio_content': None, 'tool_calls': None, 'prompt_token_ids': [100273, 2969, 93963, 69705, 10035, 31282, 94035, 25566, 44534, 4064, 5930, 1167, 93977, 23, 92267, 93` |
| top_logprobs_without_enable | 500 | False | `{'error': {'message': 'Logprobs is disabled, please enable it in startup config.', 'type': 'invalid_request_error', 'param': 'logprobs', 'code': None}}` |

Raw JSON: `/root/autodl-tmp/fd_advanced/results/jan_apr_feature_tests_live.json`
