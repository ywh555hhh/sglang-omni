# ERNIE-4.5-21B-A3B 深化研究路线图

Generated: 2026-08-14T13:16:12

## 当前基线

- 已跑通单卡 RTX 4090 24GB 上的 `ERNIE-4.5-21B-A3B-Paddle`，FastDeploy + WINT4，32K context。
- 已验证冷/热两类长上下文：30K token 冷 prefill 成功，25K prefix cache 命中 `23040 cached_tokens`。
- 已看到 KV/admission 边界：FastDeploy 日志 `Detected 2207 gpu blocks ... block size: 64`，并报告满长 32K 下可服务 4 个 running requests；5 路 27.7K 冷 admission 全成功但尾延迟到 ~10.4s。
- 当前服务 metrics 已可用：`/metrics` 暴露 TTFT、TPOT、queue time、inference time 等 Prometheus histogram。
- 远端 profiling 工具已确认存在：`/usr/local/cuda-12.8/bin/nsys`、`/usr/local/bin/ncu`、`nvprof`。

## 深化方向总览

| 优先级 | 方向 | 为什么更深 | 是否需要重启 | 产物 |
|---:|---|---|---:|---|
| P0 | Metrics/SLO 观测闭环 | 从客户端脚本升级为服务端时间戳、队列、TTFT/TPOT 分位数证据 | 否/可选 | `metrics_snapshot_*.json`, SLO 报告 |
| P0 | Chunked Prefill 参数扫 | 直接研究 prefill/decode 调度权衡，不只是开关功能 | 是 | `chunked_prefill_sweep.md` |
| P0 | KV cache budget sweep | 量化 `kv_cache_ratio`、`max_model_len`、并发之间的容量边界 | 是 | `kv_budget_phase_diagram.md` |
| P1 | nsys CUDA trace | 看到真实 kernel / CUDA Graph / 同步点，不停留在 API benchmark | 是，短时 profile | `.nsys-rep` + kernel timeline 摘要 |
| P1 | NCU kernel deep dive | 从 timeline 下钻到 attention/GEMM kernel 的 occupancy、带宽、stall | 是，采样式 | `.ncu-rep` + roofline note |
| P1 | Cache eviction / multi-turn RAG workload | 把 prefix cache 从“命中一次”升级为真实工作负载缓存策略 | 否 | cache hit curve、eviction 观察 |
| P2 | PD 分离部署设计 | 研究 prefill/decode 分离和 KV transfer；单卡只能做设计/最小模拟，多卡才能实测 | 多卡 | PD topology + scaling plan |
| P2 | 与 vLLM/SGLang 对照 | 让项目从“会用 FD”变成“能比较引擎设计” | 可能 | engine comparison matrix |
| P2 | MoE routing 可观测性 | 深挖 ERNIE MoE 的 expert/load/tail latency；可能需要改 FD 或打开 debug | 可能 | MoE routing instrumentation plan |

## P0-1: Metrics/SLO 观测闭环

### 核心问题

当前客户端脚本已经能算 latency，但更像外部压测。下一步要把 FastDeploy 的服务端 Prometheus metrics 纳入基线，回答：

- TTFT 增长到底来自排队、prefill，还是 decode？
- 冷 5 路 near-max 的 10.4s 尾延迟里 queue time 占多少？
- cache-positive 5 路 near-max 为什么能到 ~0.6s？是 TTFT 降了，还是 decode token 少导致 E2E 降了？

### 立即可执行命令

```bash
curl -fsS http://127.0.0.1:8288/metrics > /root/autodl-tmp/fd_advanced/results/metrics_snapshot_$(date -u +%Y%m%dT%H%M%SZ).prom
```

### 应补脚本

`/root/autodl-tmp/fd_advanced/scripts/metrics_diff.py`：

- 在 workload 前抓一次 `/metrics`
- workload 后抓一次 `/metrics`
- 对 histogram `_bucket/_sum/_count` 做 delta
- 输出 TTFT/TPOT/queue/inference 的 p50/p90/p95/p99 近似分位

### 成功标准

- 对每个 workload 给出：客户端 E2E、服务端 TTFT、queue time、inference time、TPOT。
- 能解释尾延迟来自 admission queue 还是实际 prefill 计算。

## P0-2: Chunked Prefill 调参矩阵

### 核心问题

我们现在只证明 `--enable-chunked-prefill` 可用，还没证明 chunk size/scheduling tradeoff。下一步要扫：

- `max_num_batched_tokens`: 8192 / 12288 / 16384 / 24576 / 32768
- `max_num_partial_prefills`: 1 / 2 / 4
- `max_long_partial_prefills`: 1 / 2
- `long_prefill_token_threshold`: 1024 / 4096 / 8192

### 实验设计

固定模型和 WINT4，只变 chunked-prefill 参数；每个配置跑三类 workload：

1. 冷 30K × 1：测单请求 TTFT。
2. 冷 27.7K × 4：测 admission 和 queue。
3. 混合 workload：1 个 30K prefill + 8 个短 decode 请求，观察短请求是否被长 prefill 饿死。

### 推荐矩阵

| Config | `max_num_batched_tokens` | `max_num_partial_prefills` | 预期 |
|---|---:|---:|---|
| latency-first | 8192 | 2 | ITL/短请求更稳，TTFT 可能变差 |
| balanced | 16384 | 2 | 推荐候选 |
| throughput-first | 32768 | 1 | 单长 prompt TTFT 更好，混合负载可能尾延迟差 |

### 产物

- `/root/autodl-tmp/fd_advanced/reports/chunked_prefill_sweep.md`
- 每个配置的启动日志、KV blocks、metrics delta、client JSON。

## P0-3: KV Cache Budget Phase Diagram

### 核心问题

现在知道 `kv_cache_ratio=0.75` 下有 `2207 blocks × 64 = 141,248` token 的 KV block 名义容量。下一步要画容量相图：不同 `kv_cache_ratio` 和 `max_model_len` 下，能容纳多少长请求，以及尾延迟怎么变化。

### 参数扫

- `kv_cache_ratio`: 0.55 / 0.65 / 0.75 / 0.85
- `max_model_len`: 8192 / 16384 / 32768
- `max_num_seqs`: 4 / 8 / 16

### 指标

- 启动日志里的 GPU block 数。
- 冷 admission：N 路 × 0.85 × max_model_len prompt。
- 成功率、拒绝原因、queue time、TTFT p95、显存常驻。

### 预期洞察

- `kv_cache_ratio` 增大不一定更好：权重/激活/graph 余量可能变紧。
- `max_model_len` 从 16K 到 32K 不是线性代价，因为 admission 和 chunked prefill 调度会改变队列形态。
- 可以把 4090 的“能跑”和“能服务”的边界区分开。

## P1-1: nsys CUDA Timeline

### 核心问题

要从黑盒指标进入 kernel-level 证据：

- decode 阶段是否真的走 CUDA Graph replay？
- 是否有 `cuStreamSynchronize` 或意外 H2D/D2H 同步？
- prefill 时 attention/GEMM/kernel launch 的占比如何？

### 建议做法

短时重启一个 profile 服务，不要长时间挂 nsys：

```bash
nsys profile  --trace=cuda,nvtx,osrt  --cuda-graph-trace=node  --sample=none  -o /root/autodl-tmp/fd_advanced/results/nsys_ernie21b_decode  bash /root/autodl-tmp/fd_advanced/scripts/run_ernie21b_wint4_local_full32k.sh
```

然后只打 2-3 个短 decode 请求和 1 个 30K prefill 请求，结束服务，生成 `.nsys-rep`。

### 成功标准

- 摘出 top CUDA kernels、kernel launch 数、graph replay 证据、同步点。
- 把 “Flash Attention V3 / DeepGEMM / APPEND_ATTN” 从日志证据升级为 timeline 证据。

## P1-2: NCU Kernel Deep Dive

### 核心问题

nsys 告诉我们慢在哪里，NCU 解释为什么慢：

- attention kernel 是 memory-bound 还是 compute-bound？
- WINT4 GEMM 的实际 tensor core 利用如何？
- 27K 冷 prefill 的瓶颈是不是 attention / MLP / cache scatter？

### 风险

NCU 对服务进程侵入性很强，可能极慢；建议只对短请求或单个 kernel 做采样，不要直接 profile 5 路 near-max。

### 成功标准

- 给出 1-2 个关键 kernel 的 occupancy、dram throughput、tensor active、stall reason。
- 能明确说“下一个优化应该动调度，还是动 kernel”。

## P1-3: Cache Eviction / RAG-like Workload

### 核心问题

现在的 prefix cache 是理想重复前缀。更真实的任务是：

- 100 个请求共享 3 个大系统 prompt / 文档前缀。
- 每个请求有不同 suffix。
- 插入一批无关长 prompt，观察 cache 是否被挤掉。

### Workload

- Prefix A/B/C：各 16K tokens。
- Round 1：A/B/C 各 10 请求，建立 cache。
- Round 2：混合 A/B/C + random D/E/F 长 prompt。
- Round 3：再访问 A/B/C，测 cached_tokens 是否下降。

### 成功标准

- 画出 cached_tokens / TTFT 随请求序列变化曲线。
- 能回答：4090 的 KV cache 对 RAG 多租户有多脆弱？

## P2-1: PD 分离部署路线

单张 4090 无法真正做 prefill/decode 多 GPU分离，但可以把下一阶段升级路线写清楚。FastDeploy 官方 PD 方案支持 Prefill/Decode 分离、TP/DP/EP，并通过 IPC/RDMA 传输 KV Cache；Decode 实例默认启用 CUDA Graph，而 Prefill 实例不启用。真正实测至少需要 2 张卡，更理想是 8 卡 H100/A800 级别。

### 最小多卡实验

- 2×4090 或 2×A6000：P/D 各 1 GPU，只研究 router + IPC KV transfer，不追求大模型极限。
- 8×H100：复现官方 300B-A47B 级别 PD/EP 配置。

### 研究问题

- KV transfer 开销相对 cold prefill 省下的时间是否划算？
- Prefill-heavy / decode-heavy workload 下，P:D GPU 配比如何调？
- EP 对 MoE tail latency 的影响。

## 下一步建议

我建议下一轮不要急着换模型，而是把当前 21B-A3B 做成“推理系统论文式 case study”：

1. 先做 metrics diff + workload harness，把所有实验自动化。
2. 再做 chunked prefill sweep，找出 4090 上 TTFT/ITL/queue 的 Pareto front。
3. 再做 KV ratio phase diagram，给出容量边界图。
4. 最后做一次 nsys 短 trace，把日志证据升级成 kernel timeline 证据。

这四步做完，项目深度会从“部署较大模型”变成“研究一个大模型推理服务在单卡资源约束下的调度、缓存、KV 容量和 kernel 行为”。
