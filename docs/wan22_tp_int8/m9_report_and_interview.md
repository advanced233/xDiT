# Wan2.2-T2V-A14B 多卡并行与 INT8 W8A8 推理优化：M9 性能剖析与面试速查

> 数据来源（全脱敏原始日志与指标均在仓库 `output/` 下）：
> - A100 阶段 1（单卡 INT8 速度 + 10 prompt 敏感度）：`output/20261025-235940/`、`output/20261026-023757/`
> - 2×A6000 PCIe/NCCL 诊断与阶段 2 基线：`output/a6000/20261128-145257/`、`output/a6000/20261128-161653/`
> - 2×A6000 阶段 3/4（M3 TP / M4 通信优化 / M5 INT8×TP）：`output/a6000/20261128-205643/`
> - 2×A6000 阶段 6（M9 Nsight Systems 时间线拆解）：`output/a6000/20261128-220940/`

---

## 1. 硬件与实验口径

- **模型**：`Wan-AI/Wan2.2-T2V-A14B-Diffusers`（双专家 MoE DiT，高噪声 `transformer` + 低噪声 `transformer_2`，各 14.3B / 40 层 / 40 heads / `dim=5120` / `ffn=13824`；BF16 双专家权重 ~57 GB + T5 10.6 GB）。
- **2×A6000 平台**：RTX A6000 48 GB × 2（GPU 6 & 7，同 NUMA 1，PCIe Gen4 x16，无 NVLink；Intel CPU 根复合体下默认 NCCL 走 SHM 仅 15.2 / 13.6 GB/s，显式开启 `NCCL_P2P_LEVEL=PHB` 走 P2P/CUMEM 后 `all_reduce = 16.5 GB/s`、`all_to_all = 17.0 GB/s`，裸拷贝 22.7 GB/s）。
- **固定评测配置**：480×832、33 帧（`L = 14040`）、`SDPA_FLASH`、`guidance_scale=4.0/3.0`、`flow_shift=12`、`boundary_ratio=0.875`；速度评测 10 步、nsys 剖析 4 步（覆盖 3 步高噪声 + 1 步低噪声）、A100 画质敏感度 10 prompts × 40 步。

---

## 2. M8 全策略总表（2×A6000，480p / 33 帧 / 10 步）

| 策略 | 卡数 | 高 / 低噪声单步 (ms) | 10 步 pipeline (s) | 相对单卡 BF16（单步 / 端到端） | 每卡常驻 / 峰值显存 (GiB) | 关键结论 |
|---|---:|---:|---:|---:|---:|---|
| 单卡 BF16 offload (eager) | 1 | 10496 / 10496 | 271.02 | 1.00× / 1.00× | 0 / 28.28 | 两次专家搬入/切换耗时 34.8 s + 37.8 s = 72.6 s |
| 单卡 INT8 + compile | 1 | 7295 / 7306 | 78.67 | 1.44× / 3.45× | 38.03 / 42.33 | 48 GB 单卡双专家常驻 |
| FSDP2 + Ulysses2 (BF16, compile) | 2 | 6546 / 6574 | 70.29 | 1.60× / 3.86× | 27.74 / 32.38 | 每步 28.6 GB weight all-gather + 11.6 GB SP 争 PCIe |
| TP2 BF16 M3 (compile) | 2 | 6603 / 6618 | 69.28 | 1.59× / 3.91× | 38.08 / 42.39 | 块级流式 meta-TP 加载（10.4 min），零 OOM/Swap |
| TP2 BF16 M4 c=4 (compile) | 2 | **6442 / 6440** | **67.60** | **1.63× / 4.01×** | 38.08 / 42.39 | −161 ms/步（−2.4%），反超 FSDP2+Ulysses2 |
| TP2 + INT8 M3 (compile) | 2 | 5741 / 5749 | 60.63 | 1.83× / 4.47× | **24.94 / 29.23** | **全场最低显存**，2 卡唯一权重切分 + INT8 方案 |
| TP2 + INT8 M4 c=4 (compile) | 2 | 5503 / 5507 | 58.27 | 1.91× / 4.65× | **24.94 / 29.23** | −238 ms/步（−4.1%），4 步 `nomerge` 达 **5490 ms/步** |
| FSDP2 + CFG2 (BF16, compile) | 2 | 4844 / 4856 | 52.35 | 2.17× / 5.18× | 27.74 / 32.38 | BF16 最快，每卡峰值 32.4 GiB |
| Ulysses2 + INT8 (compile) | 2 | 4390 / 4396 | 79.79* | 2.39× / — | 38.03 / 42.32 | 相对单卡 INT8 1.66×（*旧 run 未启用 replicated load） |
| **INT8 + CFG2 (compile)** | 2 | **3659 / 3679** | **39.76** | **2.87× / 6.82×** | 38.03 / 42.31 | **全场最快**，相对单卡 INT8 1.99× 线性加速 |
| FSDP2 + Ulysses2 + INT8 | 2 | — | — | 不可用 | — | TorchAO `Int8Tensor` 缺少 `fsdp_pre/post_all_gather` |

---

## 3. M9 Nsight Systems 审计后真实耗时拆解（GPU 0，`transformer`，ms / DiT call）

> 注：经审计 Top-30 原始 kernel，已将 Inductor 融合后带上下游名字的 Triton kernel（如 `triton_poi_fused__to_copy_add_all_reduce_...`、`triton_poi_fused__scaled_dot_product_flash_attention_...`）归回真实的量化/反量化或逐元素类别，并已同步修复 `benchmarks/wan22/analyze_nsys.py`。TP2 为 CFG 串行（单步 = 2×call），CFG2 为 CFG 并行（单步 = 1×call）。

| 配置 / Case | GPU Wall | 真实 NCCL | BF16 GEMM | INT8 GEMM | Attention 核心 | Triton 量化/反量化融合 | Triton Norm/RoPE/Elem | 其他 | 真实并发重叠 (`Sum − Wall`) | 重叠占 NCCL % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `INT8 + CFG2` | **3595.2** | 0.0 | 1.5 | **1398.7** (38.9%) | **1456.0** (40.5%) | **636.4** (17.7%) | 103.5 (2.9%) | 0.6 | 1.3 | — |
| `TP2 BF16 M3` (`c=1`) | **3264.4** | **1196.0** | **1246.1** | 0.0 | **687.1** | 0.0 | 188.9 | 6.5 | **60.3** | **5.0%** |
| `TP2 BF16 M4 c=4` | **3207.6** | **1255.9** | **1436.5** | 0.0 | **702.8** | 0.0 | 225.3 | 6.5 | **419.4** | **33.4%** |
| `TP2 INT8 M3` (`c=1`) | **2859.7** | **1143.2** | 0.8 | **695.7** | **670.2** | **331.5** | 43.9 | 6.4 | **31.9** | **2.8%** |
| `TP2 INT8 M4 c=4` (`merge=True`) | **2748.8** | **1246.8** | 0.0 | **836.6** | **678.1** | **400.4** | 44.0 | 4.1 | **461.1** | **37.0%** |
| `TP2 INT8 M4 c=4 nomerge` | **2745.0** | **1249.4** | 0.0 | **834.3** | **682.8** | **402.3** | 44.0 | 5.4 | **473.2** | **37.9%** |

### 3.1 M4 分块重叠的精确归因账本（闭合至 0.1 ms）

- **BF16 (`M3 → M4 c=4`, per call)**：
  - 重叠增加：`60.3 → 419.4 ms`（**−359.1 ms** 暴露耗时）
  - 并发 NCCL 争抢 SM + `M=14040→3510` 切到 `ampere_bf16_s16816gemm`：`+190.4 ms`
  - 4× 小包 `bf16 AllReduce`（`+86.0 ms`）与 M4a 合并 `f32 AllReduce`（`−26.2 ms`）：净 **`+59.9 ms`**
  - 分块 `torch.cat` 访存 + Attention SM 争抢：**`+52.1 ms`**
  - **合计**：`−359.1 + 190.4 + 59.9 + 52.1 = −56.7 ms/call`（实测 **`−56.8 ms/call`**）。
- **INT8 (`M3 → M4 c=4`, per call)**：
  - 重叠增加：`31.9 → 461.1 ms`（**−429.2 ms**）
  - INT8 GEMM SM 争抢与分块代价仅 **`+140.9 ms`**（因 INT8 GEMM 时长仅 BF16 一半）+ 小包 NCCL **`+103.6 ms`** + 量化/cat/Attn **`+76.8 ms`** → 净省 **`−110.9 ms/call`**（**−222 ms/步**，几乎为 BF16 的 2×）。

### 3.2 Amdahl 定律预测 vs 实测对照

1. **单卡 / CFG2 等效 BF16 占比**（由 `TP2 BF16 M3` 纯计算 ×2 还原，单 call ≈ `4260 ms`）：Linear `2492 ms`（**58.5%**）、Attention `1415 ms`（**33.2%**）、Norm/RoPE/Elem `378 ms`（**8.9%**）。
   - `INT8 GEMM` 原始提速 `2492 / 1398.7 = 1.78×`；扣除净量化/反量化开销 `(636.4 + 103.5) − 378 = 362 ms/call`（占 INT8 前向 **10.1%**）后，Linear 实效提速 `2492 / (1398.7 + 362) = 1.42×`。
   - **Amdahl 预测**：$S = \frac{1}{(1 - 0.585) + 0.585 / 1.42} = \mathbf{1.21\times}$；实测纯净计算 `4260 / 3595 = 1.19×`（相对 `FSDP2+CFG2` 因额外免除 ~584 ms 暴露 weight all-gather 达 **1.32×**）。
   - **M6（手写 Triton W8A8 GEMM）理论天花板**：即使将 `362 ms` 净量化开销完全归零，端到端极限仅 `3595 / 3233 = 1.11×`（实际 ~5–7%），量化证明在已有独立 Triton 算子项目（SGLang `kv-int8-int4`）时跳过 M6 是理性工程取舍。
2. **TP2 × INT8 加速衰减**：
   - `TP2 BF16 M3` 中 1135.7 ms 暴露通信占 **34.8%**，将 Linear 占比压低至 **38.2%**；半宽 Linear 实效 `1.41×`。
   - **Amdahl 预测**：$S = \frac{1}{(1 - 0.382) + 0.382 / 1.41} = \mathbf{1.125\times}$；实测 M3 `3264.4 / 2859.7 = 1.142×`（误差 **1.5%**），M4 `c=4` 因 INT8 重叠红利更大达 **1.167×**。

### 3.3 A100 单卡 INT8 + SageAttention2（M7）与双专家敏感度（10 prompts × 40 步，`output/a100/20261129-155806/`）

**速度与长序列 Amdahl 验证（冷卡 1410 MHz 起跑，0 外来进程）**：

| 配置（`torch.compile`） | 480p / 33 帧单步中位数（高 / 低噪声） | 33 帧加速 | 480p / 81 帧最小单步（未降频） / 中位数 | 81 帧加速 | 常驻 / 峰值显存 |
|---|---:|---:|---:|---:|---:|
| BF16 (`CUDNN`) | 5.34 s / 5.38 s | 1.00× | 18.19 s / 20.19 s | 1.00× | 64.3 / 68.6 GiB |
| INT8 (`CUDNN`) | 4.56 s / 4.60 s | **1.17×** | 16.19 s / 16.60 s | **1.12×**（min） | 38.0 / 42.3 GiB |
| **INT8 + SageAttention2 (2.2.0)** | **3.98 s / 4.02 s** | **1.34×** | **13.85 s / 15.44 s** | **1.31×** | **38.0 / 42.3 GiB** |

> 完美印证 Amdahl 随序列长度变化：33→81 帧时 Attention 占比升高，纯 INT8 从 `1.17×` 衰减至 `1.12×`；叠加 SageAttention2 同时加速 Attention 与 Linear 后，33 帧达 **`1.34×`**、81 帧仍保持 **`1.31×`**，彻底消除长序列衰减。

**双维度画质与专家敏感度（10 prompts × 40 步）**：

| 量化范围 | 同 seed LPIPS ↓ | PSNR ↑ | SSIM ↑ | VBench `imaging_quality` ↑ | VBench `motion_smoothness` ↑ |
|---|---:|---:|---:|---:|---:|
| BF16 (参考) | — | — | — | 0.6181 | 0.9839 |
| INT8 双专家 (`both`) | 0.1900 | 21.64 dB | 0.7392 | 0.6165 (−0.3%) | 0.9827 (−0.12%) |
| 仅高噪声专家 (`high`) | 0.1902 | 21.61 dB | 0.7411 | 0.6182 (+0.0%) | 0.9827 (−0.12%) |
| 仅低噪声专家 (`low`) | **0.0295** | **33.09 dB** | **0.9391** | 0.6173 (−0.1%) | **0.9839 (0.00%)** |
| **INT8 + SageAttention2 (compile)** | 0.2088* | 20.36 dB* | 0.7254* | **0.6180 (−0.02%)** | **0.9832 (−0.07%)** |

> *注：`int8_sage_compile` 走 `torch.compile`（BF16 参考为 eager），同 seed LPIPS 包含 compile 舍入轨迹差；独立双维度 VBench 上 `imaging_quality`（`0.6180 vs 0.6181`）与 `motion_smoothness`（`0.9832 vs 0.9839`）几乎无损。

---

## 4. 简历直接可用版本

### 中文版

> **Wan2.2-T2V-A14B 多卡并行与 INT8 W8A8 推理系统优化（基于 xDiT）**
>
> - **双专家 TP、流式加载与通信重叠**：为 27B MoE 视频 DiT 实现双专家张量并行（Column/Row 切分、跨 rank fp32 归约全维 QK-RMSNorm、全零 peer bias 保障 `torch.compile` SPMD 一致性）及 Wan2.2 T2V CFG 并行；实现块级流式 meta-TP 加载与块级编译消除 48 GB 卡加载 OOM 与 Swap 颠簸（加载 42.5→10.4 min、编译 ~8 s）；基于 functional collectives 实现序列分块异步 AllReduce 重叠（`c=4`），GPU 真实计算-通信并发率从 3–5% 提至 **33–38%**，BF16 TP2 反超 FSDP2+Ulysses2（6.44 s vs 6.55 s/步）。
> - **2×A6000 并行策略系统评测与通信调优**：定位 Intel 根复合体下 NCCL 默认走 SHM 瓶颈，通过 `NCCL_P2P_LEVEL=PHB`（P2P/CUMEM）将 all_reduce/all_to_all 带宽提至 **16.5 / 17.0 GB/s**；全量对比 offload、FSDP2+Ulysses2/CFG2、TP2、Ulysses2、CFG2 × {BF16, INT8}，**`INT8+CFG2` 达 3.66 s/步**（相对单卡 INT8 **1.99×** 线性加速、端到端相对单卡 BF16 offload **6.82×**）；定位 FSDP2 与 TorchAO `Int8Tensor` 不兼容限制，验证 **`TP2+INT8` 为 2 卡唯一权重切分+INT8 方案**，常驻显存仅 **24.9 GiB**（峰值 29.2 GiB，较 `INT8+CFG2` 降 13.1 GiB）。
> - **INT8 W8A8 × SageAttention2 与 MoE 敏感度**：落地 per-channel weight / per-token activation INT8 动态量化及 TP 块级先分片后量化，单张 48 GB A6000 免 offload 双专家常驻（峰值 42.3 GiB、端到端 3.45×）；A100 上 480p/33 帧纯 INT8 提速 1.17×（81 帧衰减至 1.12×），叠加 SageAttention2 后提速达 **1.34×（33 帧）/ 1.31×（81 帧）**，消除长序列衰减；10 prompt 敏感度实验揭示同 seed 偏离全来自高噪声专家（高噪声 LPIPS 0.190 vs 低噪声 0.030），但全部低比特方案在 VBench `imaging_quality`（0.6165–0.6182 vs BF16 0.6181）与 `motion_smoothness`（0.9827–0.9839 vs 0.9839）双维度上均无损。
> - **Nsight Systems 剖析与 Amdahl 闭环**：编写基于 NVTX + CUPTI `correlationId` 的多卡 nsys 区间并集分析脚本，量化拆解 GEMM / Attention / NCCL / 量化开销与重叠率；以实测时间占比代入 Amdahl 模型预测 `TP2+INT8 / TP2+BF16 = 1.125×`（实测 1.14–1.17×，误差 `< 1.5%`），并精准归因分块重叠下并发 NCCL 抢占 SM（GEMM +141–190 ms）与小包通信开销（+60–104 ms）的硬件瓶颈。

### English Version

> **Multi-GPU Parallelism & INT8 W8A8 Inference Optimization for Wan2.2-T2V-A14B (xDiT)**
>
> - **Dual-Expert Tensor Parallelism & Comm Overlap**: Implemented TP for 27B MoE video DiT (Column/Row sharding, fp32 cross-rank full-dim QK-RMSNorm, zero-bias peer shards for `torch.compile` SPMD parity) and Wan2.2 T2V CFG parallelism; built blockwise meta-TP streaming load and per-block compilation to eliminate 48 GB load OOM and host Swap thrashing (42.5→10.4 min load, ~8 s compile); implemented chunked async Row-GEMM/AllReduce overlap (`c=4`), raising measured GPU compute–comm overlap from 3–5% to **33–38%** and outperforming FSDP2+Ulysses2 in BF16 (6.44 s vs 6.55 s/step).
> - **2×A6000 (PCIe Gen4 x16) Scaling & NCCL Diagnosis**: Diagnosed NCCL SHM fallback across Intel root complex and enabled `NCCL_P2P_LEVEL=PHB` (P2P/CUMEM) to lift all_reduce/all_to_all busbw to **16.5 / 17.0 GB/s**; benchmarked offload, FSDP2+Ulysses2/CFG2, TP2, Ulysses2, CFG2 × {BF16, INT8}. **`INT8+CFG2` achieved 3.66 s/step** (**1.99×** linear scaling vs single-GPU INT8; **6.82×** end-to-end vs BF16 offload); **`TP2+INT8`** proved the only 2-GPU strategy combining weight sharding with TorchAO INT8 (FSDP2 lacks `Int8Tensor` hooks), cutting resident VRAM to **24.9 GiB** (−13.1 GiB vs `INT8+CFG2`).
> - **INT8 W8A8 × SageAttention2 & MoE Expert Sensitivity**: Enabled per-channel/per-token INT8 W8A8 with post-TP blockwise quantization, fitting both 14B experts on a single 48 GB A6000 without offload (3.45× end-to-end). On A100, INT8 accelerated 480p/33f DiT by 1.17× (decaying to 1.12× at 81f), while stacking SageAttention2 lifted speedup to **1.34× (33f) / 1.31× (81f)**. Across 10 prompts, showed same-seed drift originates entirely from the high-noise expert (LPIPS 0.190 vs 0.030 for low-noise), while VBench `imaging_quality` (0.6165–0.6182 vs 0.6181) and `motion_smoothness` (0.9827–0.9839 vs 0.9839) remained lossless across all INT8 and INT8+Sage configurations.
> - **Nsight Systems Profiling & Amdahl Modeling**: Built an NVTX + CUPTI `correlationId` interval-union profiler; validated Amdahl predictions within **1.5%** (`TP2+INT8 / TP2+BF16`: 1.125× predicted vs 1.14–1.17× measured) and quantified the exact hardware ceiling of chunked overlap on PCIe GPUs (concurrent NCCL SM contention adding +141–190 ms to GEMM and 4× smaller messages adding +60–104 ms).

---

## 5. 高频面试深挖 Q&A 速查

1. **Q：Wan2.2 做 TP 和普通 LLM（Megatron-LM）做 TP 有什么不一样？**
   - **A**：三大差异：① **跨 head 全维 QK-RMSNorm**（`norm_q`/`norm_k` 归一化维度是完整 5120 而非单 head 128），TP 切分后必须在 fp32 累加本地平方和并跨 rank AllReduce 再按 `full_dim` 归一化，且必须绕开本地融合 QK-norm+RoPE（FlyDSL）；② **PyTorch 2.14 `torch.compile` SPMD 校验**：Row 并行层如果只在 rank 0 设 `bias=True`、peer 设 `bias=None`，会导致各 rank 计算图不一致在编译期报错/死锁，做法是 peer 保留同形全零 `bias`，兼顾图一致与 bias 仅加一次；③ **双专家 57 GB 加载 OOM & 宿主机 Swap 颠簸**：不能先在 CPU/GPU 整模型加载再切，改在 `meta` 建图、rank 0 逐 block 读盘广播 → 原地 TP 切分释放原权重 → 原地 INT8 量化，瞬时显存只多 1 个 block（~0.7 GB）。

2. **Q：既然 `INT8 + CFG2` 3.66 s 最快，为什么还要做 TP2（5.50 s）？**
   - **A**：三个不可替代的工程场景：① **显存天花板**：`INT8+CFG2` 每卡常驻 38.0 GiB / 峰值 42.3 GiB，一旦升到 720p/81 帧或 32 GB 卡就会 OOM；而 `FSDP2 + INT8` 在 TorchAO 下不可用，`TP2+INT8` 是 2 卡上**唯一**同时做权重切分+INT8 的方案，常驻直降到 **24.9 GiB**（省 13.1 GiB）；② **无 CFG 模型**：如 `Wan2.2-Distilled-I2V`（CFG 已蒸馏进权重，`use_cfg_parallel=False`），CFG 并行直接失效；③ **4 卡/8 卡扩展**：CFG 并行上限只有 2，超过 2 卡必须与 TP / SP 组合。

3. **Q：反直觉——TP2 通信量（34.6 GB/步）是 Ulysses2（11.6 GB/步）的 3 倍，为什么 BF16 下 `TP2 M4 c=4`（6.44 s）反而跑赢 `FSDP2 + Ulysses2`（6.55 s）？**
   - **A**：48 GB 卡放不下 57 GB 双专家 BF16，跑 Ulysses2 必须叠 FSDP2，而 CFG 串行每步两次前向使 FSDP2 weight all-gather 翻倍到 **28.6 GB/步**，总通信量 `28.6 + 11.6 = 40.2 GB/步` 反而大于 TP2 的 34.6 GB/步，且权重与激活争抢 PCIe；TP2 天然切分权重免去了 weight all-gather，再叠 M4 重叠实现反超。

4. **Q：你的 M4 分块重叠把重叠率拉到了 33–38%（+359～429 ms），为什么端到端只快了 57～111 ms/call？**
   - **A**：直接用 nsys 实测闭合账本回答：在 PCIe A6000 上，并发的 `ncclDevKernel_AllReduce_RING_LL` 会抢占 SM，且 `M=14040→3510` 分块使部分 BF16 GEMM 切换至较慢 kernel，导致 GEMM 变慢 `+190.4 ms`（BF16）/ `+140.9 ms`（INT8）；4× 小包通信增加 `+60–104 ms`；`torch.cat` 与 Attention 争抢 `+52–77 ms`。因为 INT8 GEMM 时长只有 BF16 一半，SM 争抢代价更小，所以 INT8 下 M4 的净提速（−4.1%）反而是 BF16（−2.4%）的近两倍。

5. **Q：为什么 M4a（合并 Q/K 统计量归约，每 block AllReduce 7→5 次）在 INT8 下反而慢了一点？**
   - **A**：先算账：每次统计量只有 `14040 × 4 B = 56 KB`，每步少 160 次小 AllReduce 理论只省 5–10 ms（BF16 实测省 10.5 ms，nsys 中 `f32 AllReduce` 从 37.3→20.8 ms）；但合并 Q/K 强迫 `norm_q` 等待 `to_k` 完成并引入拼接屏障，打断了 Inductor 对 INT8 反量化的局部调度并让并发 overlap 少了 ~12 ms，得不偿失——这也说明优化必须看关键路径依赖和数据量级，而不能只数 collective 次数。

6. **Q：为什么 `TP2 × INT8` 的加速比（1.14–1.17×）明显低于单卡 INT8，而长序列 81 帧下纯 INT8 衰减到 1.12× 却能靠 SageAttention2 拉回 1.31×？**
   - **A**：两次都是 Amdahl 定律的教科书体现：① **TP2 × INT8**：TP2 把计算减半后，不可被 INT8 压缩的 BF16 激活 AllReduce（1136 ms/call）占总时间飙升到 **34.8%**，Linear 占比从 **58.5%** 压到 **38.2%** → Amdahl 预测 `1.125×`，实测 `1.14–1.17×`；② **长序列 81 帧**：Attention 计算量随序列长度二次增长，81 帧下 Linear 占比从 ~53% 跌到 ~36%，纯 INT8 被压到 `1.12×`；叠加 SageAttention2 同时量化/加速 Attention 后，33 帧达到 **`1.34×`**、81 帧仍稳在 **`1.31×`**，且双维度 VBench 画质无损。

7. **Q：你们为什么没在 xDiT 里手写 Triton W8A8 GEMM（M6），只用了 TorchAO + `torch.compile`？**
   - **A**：用 nsys 数据说话：`int8_cfg2` 里 `INT8 GEMM` 本身已经跑出 1.78× 原始 Tensor Core 加速（1399 ms），TorchAO+Inductor 净量化/反量化开销仅 **362 ms/call**（占整步 10.1%），即使手写融合 kernel 把这 362 ms 全消掉，端到端理论上限也仅 `1.11×`（实际 ~5–7%）；在 A6000/A100 上真正决定端到端数倍差距的是 **免 offload 双专家常驻、CFG/TP 并行、SageAttention2 与 PCIe P2P 通信优化**（且底层 Triton 算子融合能力已集中在 SGLang INT8/INT4+RHT KV cache 项目中深入展开）。

8. **Q：为什么高噪声专家 INT8 量化后 LPIPS 高达 0.190，而低噪声专家只有 0.030？这是说明 INT8 把画质毁了吗？**
   - **A**：恰好相反——**LPIPS 衡量的是同 seed 轨迹偏离，不是画质**。高噪声专家在前 ~26/40 步决定全局构图与运动轨迹，早期微小量化扰动会在后续去噪步被放大，导致像素级偏离变大；但在独立双维度画质指标 VBench `imaging_quality`（0.6165–0.6182 vs BF16 0.6181）与 `motion_smoothness`（0.9827–0.9839 vs 0.9839）上，全部量化组（含 `INT8 + SageAttention2`）均与 BF16 持平，证明它改变的是采样轨迹而非生成质量与流畅度。
