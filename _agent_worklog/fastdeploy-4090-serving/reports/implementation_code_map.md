# Prefix Cache + Chunked Prefill Implementation Code Map

## CLI dataclass defaults: prefix/chunk flags
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/engine/args_utils.py` lines 250-270

```python
250:     The storage backend for kvcache storage. If set, it will use the kvcache storage backend.
251:     """
252:     write_policy: str = "write_through"
253:     """
254:     The policy of write cache to storage.
255:     """
256: 
257:     # System configuration parameters
258:     use_warmup: int = 0
259:     """
260:     Flag to indicate whether to use warm-up before inference.
261:     """
262:     enable_prefix_caching: bool = True
263:     """
264:     Flag to enable prefix caching.
265:     """
266:     enable_output_caching: bool = True
267:     """
268:     Flag to enable kv cache for output tokens, only valid in V1 scheduler.
269:     """
270: 
```

## CLI parser: --enable-prefix-caching / --enable-chunked-prefill
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/engine/args_utils.py` lines 1136-1178

```python
1136:         perf_group = parser.add_argument_group("Performance Tuning")
1137:         perf_group.add_argument(
1138:             "--enable-prefix-caching",
1139:             action=argparse.BooleanOptionalAction,
1140:             default=EngineArgs.enable_prefix_caching,
1141:             help="Flag to enable prefix caching.",
1142:         )
1143: 
1144:         perf_group.add_argument(
1145:             "--enable-output-caching",
1146:             action=argparse.BooleanOptionalAction,
1147:             default=EngineArgs.enable_output_caching,
1148:             help="Flag to enable output caching.",
1149:         )
1150: 
1151:         perf_group.add_argument(
1152:             "--enable-chunked-prefill",
1153:             action="store_true",
1154:             default=EngineArgs.enable_chunked_prefill,
1155:             help="Flag to enable chunked prefill.",
1156:         )
1157:         perf_group.add_argument(
1158:             "--max-num-partial-prefills",
1159:             type=int,
1160:             default=EngineArgs.max_num_partial_prefills,
1161:             help="For chunked prefill, Maximum number \
1162:             of concurrent partial prefill requests.",
1163:         )
1164:         perf_group.add_argument(
1165:             "--max-long-partial-prefills",
1166:             type=int,
1167:             default=EngineArgs.max_long_partial_prefills,
1168:             help=(
1169:                 "For chunked prefill, the maximum number of prompts longer than long-prefill-token-threshold"
1170:                 "that will be prefilled concurrently."
1171:             ),
1172:         )
1173:         perf_group.add_argument(
1174:             "--long-prefill-token-threshold",
1175:             type=int,
1176:             default=EngineArgs.long_prefill_token_threshold,
1177:             help=("For chunked prefill, the threshold number of" " tokens for a prompt to be considered long."),
1178:         )
```

## CacheConfig defaults
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/config.py` lines 1390-1448

```python
1390:         kv_cache_ratio (float): Ratio for calculating the maximum block number.
1391:         enc_dec_block_num (int): Number of encoder-decoder blocks.
1392:         prealloc_dec_block_slot_num_threshold (int): Number of token slot threadshold to allocate next blocks for decoding.
1393:         enable_prefix_caching (bool): Flag to enable prefix caching.
1394:         enable_output_caching (bool): Flag to enable kv cache output tokens, only works in V1 scheduler.
1395:     """
1396: 
1397:     def __init__(self, args):
1398:         """
1399:         Initialize the CacheConfig class.
1400: 
1401:         Args:
1402:             block_size (int): Size of a cache block in number of tokens.
1403:             gpu_memory_utilization (float): Fraction of GPU memory to use.
1404:             cache_dtype (str): Data type for cache storage. Default is 'bfloat16'.
1405:             num_gpu_blocks_override (Optional[int]): Override for number of GPU blocks.
1406:             num_cpu_blocks (Optional[int]): Number of CPU blocks.
1407:             kv_cache_ratio (float): Ratio for max block calculation.
1408:             enc_dec_block_num (int): Number of encoder-decoder blocks.
1409:             prealloc_dec_block_slot_num_threshold (int): Number of token slot threshold to allocate next blocks for decoding, used when ENABLE_V1_KVCACHE_SCHEDULER=1.
1410:             enable_prefix_caching (bool): Enable prefix caching.
1411:             max_encoder_cache(int): Maximum number of tokens in the encoder cache.
1412:             max_processor_cache(int): Maximum number of bytes in the processor cache.
1413:         """
1414:         self.block_size = 64
1415:         self.gpu_memory_utilization = 0.9
1416:         self.num_gpu_blocks_override = None
1417:         if envs.ENABLE_V1_KVCACHE_SCHEDULER:
1418:             self.kv_cache_ratio = 1.0
1419:         else:
1420:             self.kv_cache_ratio = 0.75
1421:         self.enc_dec_block_num = envs.FD_ENC_DEC_BLOCK_NUM
1422:         self.prealloc_dec_block_slot_num_threshold = 12
1423:         self.cache_dtype = "bfloat16"
1424:         self.model_cfg = None
1425:         self.enable_chunked_prefill = False
1426:         self.rdma_comm_ports = None
1427:         self.local_rdma_comm_ports = None
1428:         self.cache_transfer_protocol = None
1429:         self.pd_comm_port = None
1430:         self.local_pd_comm_port = None
1431:         self.enable_prefix_caching = False
1432:         self.enable_ssd_cache = False
1433:         self.cache_queue_port = None
1434:         self.local_cache_queue_port = None
1435:         self.swap_space = None
1436:         self.max_encoder_cache = None
1437:         self.max_processor_cache = None
1438:         self.enable_output_caching = False
1439:         self.disable_chunked_mm_input = False
1440:         self.kvcache_storage_backend = None
1441:         self.write_policy = None
1442:         self.num_cpu_blocks = None
1443:         self.use_mla_cache = envs.FD_ATTENTION_BACKEND == "MLA_ATTN"
1444: 
1445:         for key, value in args.items():
1446:             if hasattr(self, key):
1447:                 setattr(self, key, value)
1448: 
```

## Engine creates cache manager when prefix cache is enabled
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/engine/engine.py` lines 160-190

```python
160:                 console_logger.error("Failed to launch worker processes, check log/workerlog.* for more details.")
161:                 res["worker_is_alive"] = False
162: 
163:         self.check_worker_initialize_status_func_thread = threading.Thread(
164:             target=check_worker_initialize_status_func, args=(result_container,), daemon=True
165:         )
166:         self.check_worker_initialize_status_func_thread.start()
167: 
168:         # Wait model loading
169:         while self.loaded_model_signal.value[0] == 0:
170:             # Make sure worker process is alive
171:             if not self.check_worker_initialize_status_func_thread.is_alive():
172:                 return False
173:             time.sleep(1)
174: 
175:         # If block number is not specified, let workers do profiling to determine the block number,
176:         # and then start the cache manager
177:         if self.do_profile:
178:             self._stop_profile()
179:         elif self.cfg.scheduler_config.splitwise_role == "mixed" and self.cfg.cache_config.enable_prefix_caching:
180:             if not current_platform.is_intel_hpu():
181:                 device_ids = self.cfg.parallel_config.device_ids.split(",")
182:                 self.cache_manager_processes = self.engine.start_cache_service(device_ids, self.ipc_signal_suffix)
183: 
184:         if envs.FD_ENABLE_INTERNAL_ADAPTER:
185:             assert (
186:                 envs.FD_ZMQ_RECV_REQUEST_SERVER_PORTS is not None or envs.FD_ZMQ_RECV_REQUEST_SERVER_PORT is not None
187:             ), "Please set FD_ZMQ_RECV_REQUEST_SERVER_PORTS or FD_ZMQ_RECV_REQUEST_SERVER_PORT when enabling internal adapter."
188:             assert (
189:                 envs.FD_ZMQ_SEND_RESPONSE_SERVER_PORTS is not None or envs.FD_ZMQ_SEND_RESPONSE_SERVER_PORT is not None
190:             ), "Please set FD_ZMQ_SEND_RESPONSE_SERVER_PORTS or FD_ZMQ_SEND_RESPONSE_SERVER_PORT when enabling internal adapter."
```

## ResourceManager constructs PrefixCacheManager
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/engine/resource_manager.py` lines 45-170

```python
45: 
46:         Returns:
47:             None
48: 
49:         Initializes the engine with the given configuration and sets up necessary
50:         data structures to manage tasks and blocks.
51:         """
52:         self.cfg = config.cache_config
53:         self.max_num_seqs = max_num_seqs
54:         self.stop_flags = [True] * max_num_seqs  # flag set to true if the slot has not been taken
55:         self.enable_prefix_cache = config.cache_config.enable_prefix_caching
56:         self.cache_manager = PrefixCacheManager(config, tensor_parallel_size, splitwise_role, local_data_parallel_id)
57:         self.tasks_list = [None] * max_num_seqs  # task slots
58:         self.req_dict = dict()
59:         # current batch status of the engine
60:         self.real_bsz = 0
61:         self.abort_req_ids_set = set()
62:         llm_logger.info(f"{self.info()}")
63:         main_process_metrics.max_batch_size.set(max_num_seqs)
64: 
65:     def reset_cache_config(self, cfg):
66:         """
67:         reset cache config
68:         """
69:         self.cfg = cfg
70:         self.cache_manager.update_cache_config(cfg)
71: 
72:     def get_required_block_number(self, input_token_num):
73:         """
74:         Calculate Block resources are needed
75: 
76:         Args:
77:             input_token_num (int): input token number
78: 
79:         Returns:
80:             int: block number
81:         """
82:         block_num = (input_token_num + self.cfg.block_size - 1 + self.cfg.dec_token_num) // self.cfg.block_size
83:         return block_num
84: 
85:     def get_encoder_block_number(self, input_token_num):
86:         """
87:         get the number of blocks for the encoder
88: 
89:         Args:
90:             input_token_num (int): input token number
91: 
92:         Returns:
93:             int: encoder block number
94:         """
95:         enc_block_num = (input_token_num + self.cfg.block_size - 1) // self.cfg.block_size
96:         return enc_block_num
97: 
98:     def get_decoder_block_number(self):
99:         """
100:         get the number of blocks for the decoder
101: 
102:         Returns:
103:             int: decoder block number
104:         """
105:         return (self.cfg.dec_token_num + self.cfg.block_size - 1) // self.cfg.block_size
106: 
107:     def total_block_number(self):
108:         """
109:         the number of pre allocated blocks at service startup
110: 
111:         Returns:
112:             int: total block number
113:         """
114:         return self.cache_manager.num_gpu_blocks
115: 
116:     def _get_block_tables(self, input_token_num, required_type="all"):
117:         """
118:         allocate memory resources
119: 
120:         Args:
121:             input_token_num (int): input token number
122:             required_type (str): required type
123: 
124:         Returns:
125:             list: block list
126:         """
127:         if required_type == "all":
128:             block_num = self.get_required_block_number(input_token_num)
129:         elif required_type == "encoder":
130:             block_num = self.get_encoder_block_number(input_token_num)
131:         elif required_type == "decoder":
132:             block_num = self.get_decoder_block_number()
133:         else:
134:             raise ValueError("unknown required type")
135: 
136:         block_list = list()
137:         current_block_num = self.available_block_num()
138:         if block_num > current_block_num:
139:             llm_logger.error(f"block_num:{block_num} > free_list len:{current_block_num}")
140:             return block_list
141:         block_list = self.cache_manager.allocate_gpu_blocks(block_num)
142:         llm_logger.debug(f"dispatch {len(block_list)} blocks.")
143:         return block_list
144: 
145:     def check_and_free_block_tables(self):
146:         """
147:         Check and free block tables only in prefix caching mode.
148:         If the number of free blocks is less than a certain threshold, free up to the threshold.
149:         """
150:         if self.enable_prefix_cache:
151:             if self.available_block_num() < self.cfg.max_block_num_per_seq:
152:                 self.free_block_tables(self.cfg.max_block_num_per_seq)
153: 
154:     def _recycle_block_tables(self, task):
155:         """
156:         Recycling memory resource blocks
157: 
158:         Args:
159:             block_tables (list): block list
160:         """
161: 
162:         if self.enable_prefix_cache:
163:             self.cache_manager.release_block_ids_async(task)
164:         else:
165:             req_id = task.request_id
166:             if isinstance(task, list):
167:                 block_tables = task
168:             else:
169:                 block_tables = task.block_tables
170:             ori_number = self.available_block_num()
```

## ResourceManager lookup: cache hit blocks/tokens
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/engine/resource_manager.py` lines 240-355

```python
240:                 allocated_position += 1
241:             if can_insert:
242:                 task = tasks[processing_task_index]
243: 
244:                 if task.get("seed") is None:
245:                     task.set("seed", random.randint(0, 9223372036854775807))
246:                 task.idx = allocated_position
247: 
248:                 if self.enable_prefix_cache:  # if prefix caching is enabled
249:                     # 1. request for enough blocks for current task
250:                     cache_prepare_time = time.time()
251:                     common_block_ids, unique_block_ids, hit_info = self.cache_manager.request_block_ids(
252:                         task,
253:                         self.cfg.block_size,
254:                         self.cfg.dec_token_num,
255:                     )
256:                     if unique_block_ids is None:
257:                         llm_logger.warning("req_id: {0} not enough blocks available".format(task["req_id"]))
258:                         return
259:                     # 2. record cache hit information, and return the number of tokens already in cache
260:                     cached_len = self._record_request_cache_info(task, common_block_ids, unique_block_ids, hit_info)
261:                     task.cache_prepare_time = time.time() - cache_prepare_time
262:                     # 3. if prefill/decode disaggregation is enabled
263:                     if task.disaggregate_info is not None:
264:                         if task.disaggregate_info["role"] == "prefill":
265:                             # record the slot position for current task, indexed by request id
266:                             self.req_dict[task.request_id] = allocated_position
267:                             task.disaggregate_info["block_tables"] = task.block_tables
268:                             self._delete_cached_data(task, cached_len)
269:                         elif task.disaggregate_info["role"] == "decode":
270:                             self.req_dict[task.request_id] = allocated_position
271:                             task.disaggregate_info["block_tables"] = task.need_block_tables
272:                     else:
273:                         # remove cached tokens from prompt token ids to avoid kv recomputation
274:                         self._delete_cached_data(task, cached_len)
275: 
276:                 else:  # if prefix caching is disabled
277:                     # 1. directly allocate empty block from the cache, if there is any
278:                     block_tables = self._get_block_tables(task.prompt_token_ids_len)
279:                     if not block_tables:
280:                         llm_logger.error(f"req_id: {task.request_id} block_tables is empty")
281:                         continue  # retry
282:                     else:
283:                         task.block_tables = block_tables
284:                     task.need_block_tables = task.block_tables
285:                     # 2. if prefill/decode disaggregation is enabled
286:                     if task.disaggregate_info is not None:
287:                         task.disaggregate_info["block_tables"] = block_tables
288:                         if task.disaggregate_info["role"] == "prefill":
289:                             self.req_dict[task.request_id] = allocated_position
290:                         elif task.disaggregate_info["role"] == "decode":
291:                             self.req_dict[task.request_id] = allocated_position
292: 
293:                 processed_tasks.append(task)  # add current task
294:                 self.stop_flags[allocated_position] = False  # mark the slot as occupied
295:                 task.inference_time_cost = -1.0
296:                 task.tokens_all_num = 0
297:                 self.tasks_list[allocated_position] = task
298:                 llm_logger.info(
299:                     f"Allocate request: {task.request_id}, "
300:                     f"allocated_position:{allocated_position}, "
301:                     f"length of prompt token: {task.prompt_token_ids_len}"
302:                 )
303:                 allocated_position += 1
304:             processing_task_index += 1
305: 
306:         # batch size when the statistical engine is inferring
307:         # determine batch size by index of the first slot that is not occupied
308:         for i in range(self.max_num_seqs - 1, -1, -1):
309:             if not self.stop_flags[i]:
310:                 self.real_bsz = i + 1
311:                 break
312: 
313:         # record batch size here
314:         num_blocks_used_by_tasks = sum([len(task.block_tables) if task else 0 for task in self.tasks_list])
315:         main_process_metrics.available_gpu_block_num.set(self.total_block_number() - num_blocks_used_by_tasks)
316:         main_process_metrics.batch_size.set(self.max_num_seqs - self.available_batch())
317:         main_process_metrics.gpu_cache_usage_perc.set(self.get_gpu_cache_usage_perc())
318:         llm_logger.info(
319:             f"Number of allocated requests: {len(tasks)}, number of " f"running requests in worker: {self.real_bsz}"
320:         )
321:         llm_logger.info(f"{self.info()}")
322:         main_process_metrics.gpu_cache_usage_perc.set(self.get_gpu_cache_usage_perc())
323: 
324:         return processed_tasks
325: 
326:     def _delete_cached_data(self, task, cached_len):
327:         """
328:         Delete cached data from the task's prompt token ids based on the cached length.
329:         """
330:         if cached_len == len(task.prompt_token_ids):
331:             task.prompt_token_ids = task.prompt_token_ids[cached_len - self.cfg.block_size :]
332:             task.seq_lens_decoder = cached_len - self.cfg.block_size
333:         else:
334:             task.prompt_token_ids = task.prompt_token_ids[cached_len:]
335:             task.seq_lens_decoder = cached_len
336:         task.prompt_token_ids_len = len(task.prompt_token_ids)
337: 
338:     def _record_request_cache_info(self, task, common_block_ids, unique_block_ids, hit_info):
339:         """
340:         Record the cache information for a given task and its corresponding block IDs.
341:         """
342:         cache_block_num = len(common_block_ids)
343:         no_cache_block_num = math.ceil(len(task.prompt_token_ids) / self.cfg.block_size - cache_block_num)
344:         task.num_cached_tokens = cache_block_num * self.cfg.block_size
345:         task.gpu_cache_token_num = hit_info["gpu_cache_blocks"] * self.cfg.block_size
346:         task.cpu_cache_token_num = hit_info["cpu_cache_blocks"] * self.cfg.block_size
347:         task.cache_info = (cache_block_num, no_cache_block_num)
348: 
349:         # Report the number of cached tokens to Prometheus metrics
350:         main_process_metrics.prefix_cache_token_num.inc(task.num_cached_tokens)
351:         main_process_metrics.prefix_gpu_cache_token_num.inc(task.gpu_cache_token_num)
352:         main_process_metrics.prefix_cpu_cache_token_num.inc(task.cpu_cache_token_num)
353: 
354:         cached_len = len(common_block_ids) * self.cfg.block_size
355:         task.block_tables = common_block_ids + unique_block_ids
```

## PrefixCacheManager request radix-tree bookkeeping
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/cache_manager/prefix_cache_manager.py` lines 100-125

```python
100: 
101:         # gpu cache data structure
102:         self.gpu_lru_leaf_heap = []
103:         self.gpu_lru_leaf_set = set()
104: 
105:         # cpu cache data structure
106:         self.cpu_lru_leaf_heap = []
107:         self.cpu_lru_leaf_set = set()
108: 
109:         # swap in/out data structure
110:         self.request_release_lock = Lock()
111:         self.task_swapping_event = {}
112: 
113:         self.node_map = {}
114:         self.req_leaf_map = {}  # {request_id: leaf node}
115:         self.leaf_req_map = defaultdict(set)
116:         self.unfilled_req_block_map = defaultdict(list)
117:         self.req_to_radix_tree_info = {}  # {request_id: (last_match_node, num_cached_tokens_in_raidx_tree)}
118: 
119:         self.executor_pool = ThreadPoolExecutor(max_workers=1)
120:         self.free_gpu_executor_pool = ThreadPoolExecutor(max_workers=1)
121:         self.free_cpu_executor_pool = ThreadPoolExecutor(max_workers=1)
122:         self.gpu_free_task_future = None
123:         self.cpu_free_future = None
124:         self.cache_status_lock = Lock()
125: 
```

## PrefixCacheManager updates cached blocks after compute
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/cache_manager/prefix_cache_manager.py` lines 1760-1836

```python
1760:                 logger.info(f"Cache output tokens for task {req_id}")
1761:                 last_node, num_cached_tokens = self.req_to_radix_tree_info[req_id]
1762:                 if req_id in self.leaf_req_map[last_node]:  # delete old leaf record, update later
1763:                     self.leaf_req_map[last_node].remove(req_id)
1764:                 if isinstance(task.prompt_token_ids, np.ndarray):
1765:                     prompt_token_ids = task.prompt_token_ids.tolist()
1766:                 else:
1767:                     prompt_token_ids = task.prompt_token_ids
1768:                 input_ids = prompt_token_ids + task.output_token_ids
1769:                 total_token_num = len(input_ids)
1770:                 can_cache_computed_tokens = total_token_num - total_token_num % block_size
1771:                 current_match_node = last_node
1772:                 has_modified_gpu_lru_leaf_heap = False
1773:                 has_modified_cpu_lru_leaf_heap = False
1774:                 can_recycle_gpu_block_ids = []
1775:                 can_recycle_cpu_block_ids = []
1776:                 gpu_block_ids_to_cache = task.block_tables[num_cached_tokens // block_size :].copy()
1777:                 current_time = time.time()
1778:                 prefix_block_key = [] if last_node.hash_value is None else [last_node.hash_value]
1779: 
1780:                 with self.cache_status_lock:
1781:                     while num_cached_tokens < total_token_num:
1782:                         token_block = input_ids[num_cached_tokens : num_cached_tokens + block_size]
1783:                         token_num = len(token_block)
1784:                         if token_num != block_size:
1785:                             break
1786:                         hash_value = get_hash_str(token_block, prefix_block_key)
1787:                         prefix_block_key = [hash_value]
1788:                         if hash_value in current_match_node.children:
1789:                             child = current_match_node.children[hash_value]
1790:                             child.increment_shared_count()
1791:                             child.last_used_time = current_time
1792:                             child.req_id_set.add(req_id)
1793:                             if child in self.gpu_lru_leaf_set:
1794:                                 self.gpu_lru_leaf_set.remove(child)
1795:                                 self.gpu_lru_leaf_heap.remove(child)
1796:                                 has_modified_gpu_lru_leaf_heap = True
1797:                             elif child in self.cpu_lru_leaf_set:
1798:                                 self.cpu_lru_leaf_set.remove(child)
1799:                                 self.cpu_lru_leaf_heap.remove(child)
1800:                                 has_modified_cpu_lru_leaf_heap = True
1801:                             if child.has_in_gpu:
1802:                                 can_recycle_gpu_block_ids.append(gpu_block_ids_to_cache.pop(0))
1803:                             else:
1804:                                 if child.cache_status == CacheStatus.SWAP2CPU:
1805:                                     logger.info(
1806:                                         f"cache_output_blocks: req_id {task.request_id} matched node"
1807:                                         + f" {child.node_id} which is being SWAP2CPU"
1808:                                     )
1809:                                     child.cache_status = CacheStatus.GPU
1810:                                     can_recycle_gpu_block_ids.append(gpu_block_ids_to_cache.pop(0))
1811:                                 elif child.cache_status == CacheStatus.CPU:
1812:                                     can_recycle_cpu_block_ids.append(child.block_id)
1813:                                     child.cache_status = CacheStatus.GPU
1814:                                     gpu_block_id = gpu_block_ids_to_cache.pop(0)
1815:                                     child.block_id = gpu_block_id
1816:                             num_cached_tokens = num_cached_tokens + block_size
1817:                             current_match_node = child
1818:                         else:
1819:                             break
1820: 
1821:                 if has_modified_gpu_lru_leaf_heap:
1822:                     heapq.heapify(self.gpu_lru_leaf_heap)
1823:                 if has_modified_cpu_lru_leaf_heap:
1824:                     heapq.heapify(self.cpu_lru_leaf_heap)
1825:                 self.recycle_gpu_blocks(can_recycle_gpu_block_ids)
1826:                 self.recycle_cpu_blocks(can_recycle_cpu_block_ids)
1827: 
1828:                 leaf_node = self.mm_build_path(
1829:                     request=task,
1830:                     num_computed_tokens=can_cache_computed_tokens,
1831:                     block_size=block_size,
1832:                     last_node=current_match_node,
1833:                     num_cached_tokens=num_cached_tokens,
1834:                 )
1835:                 self.req_leaf_map[req_id] = leaf_node
1836:                 self.leaf_req_map[leaf_node].add(req_id)
```

## Scheduler config: chunked prefill knobs
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/scheduler/splitwise_scheduler.py` lines 80-96

```python
80:         self.writer_batch_size = writer_batch_size
81: 
82:         self.max_model_len = kwargs.get("max_model_len")
83:         self.enable_chunked_prefill = kwargs.get("enable_chunked_prefill")
84:         self.max_num_partial_prefills = kwargs.get("max_num_partial_prefills")
85:         self.max_long_partial_prefills = kwargs.get("max_long_partial_prefills")
86:         self.long_prefill_token_threshold = kwargs.get("long_prefill_token_threshold")
87: 
88:         assert self.enable_chunked_prefill is not None, "enable_chunked_prefill must be set"
89:         assert self.max_num_partial_prefills is not None, "max_num_partial_prefills must be set"
90:         assert self.max_long_partial_prefills is not None, "max_long_partial_prefills must be set"
91:         if self.long_prefill_token_threshold is None or self.long_prefill_token_threshold == 0:
92:             assert self.max_model_len is not None, "max_model_len must be set"
93:             self.long_prefill_token_threshold = int(self.max_model_len * 0.04)
94: 
95:     def check(self):
96:         """check argument"""
```

## Scheduler admission: partial prefill limits
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/scheduler/splitwise_scheduler.py` lines 846-868

```python
846:                     continue
847:                 current_prefill_tokens += req.prompt_token_ids_len
848:                 required_input_blocks = (req.prompt_token_ids_len + block_size - 1) // block_size
849:                 required_blocks += required_input_blocks + reserved_output_blocks
850:                 if required_blocks > available_blocks:
851:                     self.reqs_queue.appendleft(req)
852:                     return reqs
853: 
854:                 if self.config.enable_chunked_prefill:
855:                     if req.prompt_token_ids_len > self.config.long_prefill_token_threshold:
856:                         # long partial requests
857:                         long_partial_requests += 1
858:                         if long_partial_requests > self.config.max_long_partial_prefills:
859:                             self.reqs_queue.appendleft(req)
860:                             break
861:                     else:
862:                         short_partial_requests += 1
863: 
864:                     if short_partial_requests + long_partial_requests > self.config.max_num_partial_prefills:
865:                         self.reqs_queue.appendleft(req)
866:                         break
867:                 else:
868:                     if current_prefill_tokens > max_num_batched_tokens and len(reqs) > 0:
```

## GPU runner: chunked prefill task restoration
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/worker/gpu_model_runner.py` lines 2016-2046

```python
2016:     def _update_chunked_prefill(self, tasks):
2017:         """
2018:         Update chunked prefill related parameters
2019:         """
2020:         if not self.cache_config.enable_chunked_prefill:
2021:             return
2022: 
2023:         if tasks is not None:
2024:             for task in tasks:
2025:                 if task.get("prefill_chunk_info", None) is None:
2026:                     continue
2027: 
2028:                 if task.chunk_idx > len(task.prefill_chunk_info):
2029:                     continue
2030:                 self.restore_chunked_prefill_request[task.request_id] = task
2031: 
2032:         for id, task in list(self.restore_chunked_prefill_request.items()):
2033:             idx = self.share_inputs.get_index_by_batch_id(task.idx)
2034:             logger.debug(f"{task.request_id} chunked prefill {task.chunk_idx}/{len(task.prefill_chunk_info)}")
2035:             if not self.enable_mm:
2036:                 start_idx = sum(task.prefill_chunk_info[: task.chunk_idx])
2037:             if task.chunk_idx == len(task.prefill_chunk_info):
2038:                 self.share_inputs["seq_lens_this_time"][idx : idx + 1] = 1
2039:                 self.share_inputs["seq_lens_encoder"][idx : idx + 1] = 0
2040:                 self.share_inputs["step_idx"][idx : idx + 1] = 1
2041:                 if self.enable_mm:
2042:                     self.share_inputs["seq_lens_decoder"][idx : idx + 1] = task.start_idx
2043:                 else:
2044:                     self.share_inputs["seq_lens_decoder"][idx : idx + 1] = start_idx + task.get("seq_lens_decoder", 0)
2045:                 del self.restore_chunked_prefill_request[task.request_id]
2046:             else:
```

## GPU runner: chunked prefill branch
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/worker/gpu_model_runner.py` lines 2228-2250

```python
2228:                     continue
2229:                 # in chunk prefill
2230:                 if self.cache_config.enable_chunked_prefill:
2231:                     if hasattr(task, "prefill_end_index") and hasattr(task, "prompt_token_ids"):
2232:                         task_idx = self.share_inputs.get_index_by_batch_id(task.idx)
2233:                         if len(task.prompt_token_ids) > task.prefill_end_index and task_idx in prefill_done_idxs:
2234:                             prefill_done_idxs.remove(task_idx)
2235: 
2236:             return prefill_done_idxs
2237: 
2238:         if self.cache_config.enable_chunked_prefill:
2239:             if model_forward_batch is not None:
2240:                 for task in model_forward_batch:
2241:                     # new Request with ChunkPrefill, unfinished, store
2242:                     if task.chunk_idx < len(task.prefill_chunk_info):
2243:                         if task.request_id not in self.restore_chunked_prefill_request:
2244:                             self.restore_chunked_prefill_request[task.request_id] = task
2245: 
2246:             for id, task in list(self.restore_chunked_prefill_request.items()):
2247:                 task_idx = self.share_inputs.get_index_by_batch_id(task.idx)
2248:                 # unfinished, remove
2249:                 if task.chunk_idx < len(task.prefill_chunk_info) and task_idx in prefill_done_idxs:
2250:                     prefill_done_idxs.remove(task_idx)
```

## Output propagation: num_cached_tokens
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/output/token_processor.py` lines 360-378

```python
360:                         except Exception as e:
361:                             llm_logger.warning(f"Failed to parse logprobs from StreamTransferData: {e}")
362:                     if getattr(stream_data, "prompt_logprobs", None) is not None:
363:                         try:
364:                             result.prompt_logprobs = stream_data.prompt_logprobs
365:                         except Exception as e:
366:                             llm_logger.warning(f"Failed to parse prompt_logprobs from StreamTransferData: {e}")
367:                 if getattr(stream_data, "sampling_mask", None) is not None:
368:                     result.outputs.sampling_mask = stream_data.sampling_mask.tolist()
369:                 if self.tokens_counter[task_id] == 0:
370:                     if task.messages is not None:
371:                         result.prompt = task.messages
372:                     result.num_cached_tokens = task.num_cached_tokens
373:                     if task.get("multimodal_inputs", None):
374:                         result.num_input_image_tokens = task.multimodal_inputs.get("num_input_image_tokens", 0)
375:                         result.num_input_video_tokens = task.multimodal_inputs.get("num_input_video_tokens", 0)
376: 
377:                 is_prefill = task.disaggregate_info is not None and task.disaggregate_info["role"] == "prefill"
378:                 result = self._process_per_token(task, i, token_ids, result, is_prefill)
```

## Metrics: prefix cache hit counters
- File: `/root/autodl-tmp/venvs/paddle-fd/lib/python3.12/site-packages/fastdeploy/metrics/metrics.py` lines 270-298

```python
270:         "available_batch_size": {
271:             "type": Gauge,
272:             "name": "fastdeploy:available_batch_size",
273:             "description": "Number of requests that can still be inserted during the Decode phase",
274:             "kwargs": {},
275:         },
276:         "hit_req_rate": {
277:             "type": Gauge,
278:             "name": "fastdeploy:hit_req_rate",
279:             "description": "Request-level prefix cache hit rate",
280:             "kwargs": {},
281:         },
282:         "hit_token_rate": {
283:             "type": Gauge,
284:             "name": "fastdeploy:hit_token_rate",
285:             "description": "Token-level prefix cache hit rate",
286:             "kwargs": {},
287:         },
288:         "cpu_hit_token_rate": {
289:             "type": Gauge,
290:             "name": "fastdeploy:cpu_hit_token_rate",
291:             "description": "Token-level CPU prefix cache hit rate",
292:             "kwargs": {},
293:         },
294:         "gpu_hit_token_rate": {
295:             "type": Gauge,
296:             "name": "fastdeploy:gpu_hit_token_rate",
297:             "description": "Token-level GPU prefix cache hit rate",
298:             "kwargs": {},
```

