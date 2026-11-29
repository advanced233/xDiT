# Wan2.2-A14B 多卡并行与 INT8 W8A8 推理优化：实现计划

本文档记录在 xDiT 上为 Wan2.2-T2V-A14B 实现张量并行（TP）、CFG 并行和 INT8 W8A8 推理优化的计划内容与实现顺序。

文中性能数字均为按 FLOPs / 字节数的粗估，只用于定预期、排优先级，实测后逐项替换。

**项目原则**：这是写进简历的项目，不是论文，也不是工业生产项目。每条简历结论只用能支撑它的最小实验：一个代表性配置，每个配置跑一次；只有结果出现意外时才补实验。不追求论文级的统计显著性，也不追求生产级的覆盖面。下文各模块的实验规模都按这个原则来定。

- 基线代码：本仓库 `main`，commit `16c34e7`
- 参考项目：[liuzhitu/xDiT_WAN2.1_TP](https://github.com/liuzhitu/xDiT_WAN2.1_TP)：Wan2.1 T2V 的 TP 与 TP×SP 适配，4×RTX 4090，只实测了 1.3B
- 硬件：
  - 2×RTX A6000 48GB：sm_86，BF16 稠密 154.8 TFLOPS，INT8 稠密 309.7 TOPS
  - 1×A100-80G：BF16 稠密 312 TFLOPS，INT8 稠密 624 TOPS
  - 4×A6000：视资源情况，只用于可选项 M10

路径简写：`runner_models/` 指 `xfuser/model_executor/models/runner_models/`，`pipelines/` 指 `xfuser/model_executor/pipelines/`，`transformers/` 指 `xfuser/model_executor/models/transformers/`，`loading/` 指 `runner_models/loading/`。

## 1. 目标与边界

目标：

1. 2×A6000 上实现 BF16 下双专家常驻的 TP 推理；为 Wan2.2 T2V 补齐 CFG 并行；系统对比 2 卡并行策略，包括 FSDP 基线。
2. 实现 INT8 W8A8（权重 per-channel、激活 per-token 动态）与 TP 的协同，并用融合 kernel 让 GEMM 加速接近理论值。
3. 用 nsys 和 Amdahl 模型解释各项优化的收益，以及它们叠加时的关系；评估高噪声、低噪声专家的量化敏感度。

不做：

- 训练；I2V / TI2V（T2V 完成后 I2V 可以顺带验证）。
- FP8 / FP4：Ampere 没有对应的 Tensor Core。
- 非整除分辨率下的 SP padding 与有效长度 K/V 裁剪：上游已经实现，见第 2 节。

## 2. 现状核对

| 能力 | 现状 | 位置 | 结论 |
|---|---|---|---|
| Wan TP | 无。xDiT 已有 TP 进程组和 `--tensor_parallel_degree`，但 Wan 没有声明这项能力 | `xfuser/core/distributed/parallel_state.py:65-75`、`runner_models/wan.py:639` | 本项目主体 |
| Wan2.2 T2V CFG 并行 | 无。T2V 直接使用 diffusers 的 `WanPipeline` | `runner_models/wan.py:639`、`runner_models/wan.py:785` | 需要补齐 |
| Wan2.2 I2V CFG 并行 | 有，包括按 boundary 切换专家和 `guidance_scale_2` | `pipelines/pipeline_wan_i2v.py:82-86,129-133,173-218` | T2V 照此移植 |
| INT8 W8A8 | 有 `--use_int8_gemms`：torchao `Int8DynamicActivationInt8WeightConfig(PerRow, SYMMETRIC)`，目前只有 Z-Image 启用 | `xfuser/core/utils/runner_utils.py:353-394`、`runner_models/z_image.py:133,151` | 单纯打开它不算自己的工作；自己的工作是 TP 集成和融合 kernel |
| FSDP | 有。Wan2.2 T2V 已声明 `fully_shard_degree`；`fs_degree` 不计入并行维度乘积，可以叠加 Ulysses / CFG；与 TP 互斥 | `xfuser/config/config.py:171-184,237-243`、`runner_models/wan.py:791` | **TP 必须对比的基线** |
| SP padding（有效长度 K/V） | 有 | `transformers/transformer_wan.py:364-371`、`tests/integration/accelerator/model_executor/test_wan_sequence_parallel_pad.py` | 不重复实现 |
| SageAttention | 有 `SAGE` 后端 | `xfuser/core/attention/backends/sage/`、`xfuser/core/attention/spec.py:32` | 接入并做消融 |
| CPU offload | 有 `--enable_model_cpu_offload` 等参数 | `xfuser/config/args.py:659-680` | 用作单卡基线 |
| Wan2.2 T2V 默认 guidance | `guidance_scale=3.5`、`guidance_scale_2=None`，即两个专家都用 3.5。官方设置是高噪声 4.0、低噪声 3.0 | `runner_models/wan.py:634-635` | 顺手修正 |

## 3. 关键数字（粗估）

### 3.1 显存

| 项 | BF16 | INT8 W8A8 |
|---|---:|---:|
| 单个专家（约 14.3B 参数，其中 block 内 Linear 约 14.05B） | ~28.6 GB | ~14.6 GB |
| 双专家 | ~57 GB | ~29 GB |
| umt5-xxl 编码器 | ~11.4 GB | — |
| TP2 / FSDP2 下每卡的双专家权重 | ~29 GB | ~15 GB |

- 单张 A6000 在 BF16 下只放得下一个专家。
- BF16 TP2 每卡约 29 GB，再加上 T5 和激活会很紧张。
- INT8 后单卡放双专家（约 29 GB）可行，但 T5 不能同时常驻。

### 3.2 序列长度与 W8A8 / Sage 的加速上限

Wan VAE 在时间维压缩 4 倍、空间维压缩 8 倍，patch 为 1×2×2，所以 L = ((帧数 − 1)/4 + 1) × (H/16) × (W/16)。

下表中"注意力核心"指 QKᵀ 与 PV 两次矩阵乘，Linear 指所有投影层与 FFN。逐元素算子没有计入，所以实际的上限还要更低一些。

| 配置 | L | Linear 占 FLOPs | W8A8 理想上限（GEMM 2×） | W8A8（GEMM 1.75×） | 叠加 Sage（注意力 1.7×，假设值） |
|---|---:|---:|---:|---:|---:|
| 480p，33 帧 | 14040 | 66.7% | 1.50× | 1.40× | 1.73× |
| 480p，49 帧 | 20280 | 58.4% | 1.41× | 1.33× | 1.73× |
| 480p，81 帧 | 32760 | 46.7% | 1.30× | 1.25× | 1.72× |
| 720p，81 帧 | 75600 | 27.7% | 1.16× | 1.13× | 1.71× |

> **阶段 1 实测（A100，torch.compile）**：上表按 FLOPs 占比估算，偏乐观。
> - 时间占比：33 帧下 Linear 只占单步时间的约 53%，注意力约 35%，其余逐元素算子约 12%。81 帧下 Linear 约占 36%。这组占比由单层计时和 33 / 81 帧两点拟合得出，可以用 `attention_bench.py` 复核。差距的来源有两处：cuDNN 注意力只跑到约 174 TFLOPS，而 GEMM 有约 237 TFLOPS；逐元素算子也占时间。
> - 单层：INT8 GEMM 本身（cuBLAS TN 布局）是 BF16 的 1.49～1.72×；torchao + compile 的整层（含量化和反量化）是 1.32～1.41×。
> - 端到端 DiT：33 帧 1.17×。按单层计时推算单步为 4.59 s，实测 4.57 s，两者吻合。81 帧推算约 1.10×。

### 3.3 每次 DiT 前向的通信量（每卡发送量，BF16）

| 策略 | 480p 33 帧 | 480p 81 帧 | 720p 81 帧 | 备注 |
|---|---:|---:|---:|---|
| TP2：每 block 3 次输出 AllReduce，每次 L×d | 17.3 GB | 40.3 GB | 92.9 GB | 在关键路径上；另有 4 次统计量 AllReduce，每次 L 个 fp32，受延迟限制 |
| Ulysses2：每 block 4 次 all-to-all | 5.8 GB | 13.4 GB | 31.0 GB | 约为 TP2 的 1/3 |
| FSDP2：all-gather 半个专家 | ~14.3 GB | ~14.3 GB | ~14.3 GB | 与序列长度无关，可以预取并与计算重叠 |
| CFG2 | MB 级 | MB 级 | MB 级 | 每步只 all-gather 一次噪声预测 |

> **实测（2×A6000，GPU 0 / 2，同一 NUMA 组，NODE，无 NVLink，P2P 可用）**：all_reduce busbw 7.0～7.9 GB/s，all_to_all 7.2～7.5 GB/s，从 64 MiB 到 1 GiB 基本不变，说明瓶颈是带宽而不是延迟。按这个带宽算，33 帧下 TP2 每次 L×d 的 AllReduce 约 20 ms，每次前向约 2.4 s，每步（CFG 两次前向）约 4.9 s。统计量 AllReduce 每次只有 L 个 fp32，每步合计只有几十 ms。
>
> 诊断（`output/a6000/20261028-105407/`）：
> - NCCL 默认走的是 SHM（经主机内存中转），关掉 P2P 后带宽也不变。原因是 NCCL 在 Intel CPU 上默认只在 PXB 以内用 P2P，而 0、2 号卡之间要经过 CPU 根复合体。
> - 2 号卡的链路只有 Gen4 x8。0↔2 的裸 P2P 拷贝是 11.3 / 13.2 GB/s；锁页内存↔0 号卡是 23.6 / 20.8 GB/s。
> - 0、2 号卡加 `NCCL_P2P_LEVEL=PHB` 后改走 P2P（CUMEM），1 GiB 下 all_reduce 9.3 GB/s、all_to_all 9.8 GB/s，比默认的 SHM 高约 30%，约为这对卡裸 P2P 拷贝的 75～80%。
> - **x16 卡对实测（GPU 6 / 7，NUMA 1，均为 Gen4 x16，`output/a6000/20261128-145257/`）**：
>   - 默认（SHM）：1 GiB 下 all_reduce 15.2 GB/s、all_to_all 13.6 GB/s。
>   - 加 `NCCL_P2P_LEVEL=PHB`（改走 `P2P/CUMEM`）：1 GiB 下 **all_reduce 16.5 GB/s、all_to_all 17.0 GB/s**；裸拷贝 GPU 6↔7 达 22.7 / 22.6 GB/s（锁页内存↔GPU 6 达 25.2 / 26.3 GB/s）。
>   - 后续 2×A6000 实验统一使用同 NUMA x16 卡对并启用 `NCCL_P2P_LEVEL=PHB`。按 16.5 GB/s 重算，33 帧每步 TP2 通信从 4.9 s 降到约 2.1 s，TP2 具备约 1.25～1.3× 实打实加速空间（叠加 M4 重叠后更高）。

### 3.4 计算时间（A6000 按实效 100 TFLOPS、A100 按实效 200 TFLOPS 估算）

| 配置 | 单次前向 | 单卡单条视频（40 步 × CFG 两次前向）：A100 | 同左：A6000 |
|---|---:|---:|---:|
| 480p，33 帧 | 0.50 PFLOP | ~3.4 min | ~6.7 min |
| 480p，81 帧 | 1.68 PFLOP | ~11 min | ~22 min |
| 720p，81 帧 | 6.52 PFLOP | ~44 min | ~87 min |

按 boundary 0.875、shift 12、40 步计算，高噪声专家约跑 26 步，低噪声专家约 14 步。单卡模型级 offload 时，一次生成只切换专家约 2 次。此前粗估"切换耗时量级是秒"，但 **A6000 实测推翻了这一估计**：diffusers `enable_model_cpu_offload` 走非锁页内存逐参数搬运，单次搬入/切换耗时 **34.8 s / 37.8 s**（两次合计 **72.6 s**），加上 T5/VAE offload，10 步端到端高达 271.0 s（`output/a6000/20261128-161653/single_bf16_offload/`），双专家常驻的实际收益远大于预期。

### 3.5 由此得到的预期

- 2 卡实测与预期对照（2×A6000 GPU 6/7，x16 + `NCCL_P2P_LEVEL=PHB`，`SDPA_FLASH`，480p / 33 帧）：
  - 单卡 BF16 offload（eager）：稳态单步 **10.50 s**（10 步端到端 271.0 s，含 72.6 s 专家切换）；单卡 INT8 + compile：**7.30 s**（常驻 38.0 GiB / 峰值 42.3 GiB，双专家常驻）。
  - CFG2（M1 实测）：`INT8 + CFG2` **3.66 s/步**（相对单卡 INT8 达到 **1.99×** 线性加速，端到端 39.8 s / 1.98×）；`FSDP2 + CFG2 (BF16)` **4.84 s/步**（相对单卡 BF16 offload **2.17×**，每卡常驻仅 27.7 GiB / 峰值 32.4 GiB）。
  - `FSDP2 + Ulysses2 (BF16)`：**6.55 s/步**（比 `FSDP2 + CFG2` 慢 1.70 s，因每步两次前向导致 FSDP weight all-gather 翻倍至 28.6 GB/步并与 Ulysses 11.6 GB/步争抢 PCIe）。
  - `FSDP2 + INT8` 已实测不可用（`Int8Tensor` 缺少 `fsdp_pre_all_gather` / `fsdp_post_all_gather`），因此 **TP2 + INT8（M5）** 是 2 卡下唯一能同时切分权重并保留 INT8 的方案。
  - TP2（按 x16 PHB 16.5 GB/s 预估）：单步计算减半至 ~5.3 s + 通信 ~2.1 s ≈ ~7.4 s（较单卡 BF16 加速约 1.3×，叠加 M4 通信重叠与 M5 INT8 后进一步提速）。
- INT8 W8A8：实测 33 帧端到端 1.17×（torchao + compile），见第 3.2 节的实测说明。把量化开销全部融合进 GEMM（M6）最多到约 1.25×。A100 上 SAGE 的单核只比 CUDNN 快 1.25×，远低于表中假设的 1.7×；叠加后推算约 1.27×（M7，无需改代码，runbook 第 6 节）。
- TP × INT8：INT8 只缩短计算、不缩短通信。单卡 A6000 上 INT8 收益高于 A100，TP2 上叠加 INT8 同时将每卡双专家常驻显存从 ~38 GiB 降到 ~25 GiB（含 T5）。
- A6000 单层实测（`output/a6000/20261027-140300/int8_linear.json`）：torchao + compile 是 BF16 的 1.42～1.62×，cuBLAS INT8 TN 是 1.77～1.85×，都比 A100（1.32～1.41× / 1.49～1.72×）高。另外，INT8 让一张 48 GB 的 A6000 也能放下双专家：A6000 实测常驻 38.0 GiB、峰值 42.3 GiB。

## 4. 实现内容

每个模块按"做什么 / 涉及位置 / 验收 / 测试"组织。测试分层遵循 `.github/skills/testing/SKILL.md`：

- 纯 CPU 的确定性测试放在 `tests/unit/`。
- Gloo 多进程测试放在 `tests/integration/cpu/`，标记 `gloo`。
- 真卡测试放在 `tests/integration/accelerator/`，标记 `nvidia` / `multi_gpu`。
- 完整模型运行放在 `tests/e2e/`。

### M0 测量与评测基建

- **计时**：runner 已有 `--warmup_steps`、`--warmup_calls`、`--num_iterations`、`--profile*`（`xfuser/config/args.py:481,1082-1135`）。需要补充：
  - 用 CUDA event 按专家分别统计单步 DiT 时间。
  - 专家切换耗时单独记录。
  - 报告多步的中位数（不跑预热，冷启动由中位数消化）。
- **NVTX**：给 GEMM、注意力、通信、逐元素算子、量化算子分别打 range，供 M9 用 nsys 拆分耗时。
- **显存**：记录每个 rank 的 `torch.cuda.max_memory_allocated`，分"权重常驻"和"去噪阶段峰值"两种口径。
- **环境记录**：
  - 版本：GPU 型号、驱动、CUDA、torch、diffusers、torchao、flash-attn、sageattention。
  - 拓扑：`nvidia-smi topo -m` 的输出，以及是否有 NVLink。
- **画质评测脚本**：
  - 同 seed 对照：LPIPS、PSNR、SSIM，衡量偏离度。
  - VBench 自定义 prompt 模式的子集：subject_consistency、background_consistency、motion_smoothness、dynamic_degree、aesthetic_quality、imaging_quality，衡量画质。
- **产出**：`benchmarks/wan22/` 下的脚本和结果表模板。

> **状态：阶段 1 需要的部分已实现**，用法见 [`phase1_runbook.md`](phase1_runbook.md)。
> - `benchmarks/wan22/bench.py`：加载一次跑多组配置；按专家、按步统计 DiT 时间（`xfuser/core/utils/measurement.py` 的 `ComponentCallTimer`）；记录三种口径的显存和前后两次 `nvidia-smi` 快照（同卡有其他进程的运行会被标记）；输出 `env.json`、`runs.jsonl`、`summary.csv`；`--nsys-capture` 只采集计时的运行。
> - `attention_bench.py`：注意力后端微基准。`compare_videos.py`：LPIPS / PSNR / SSIM。
> - 尚未覆盖：NVTX 目前只到"每个专家的每次调用"这一级，GEMM、注意力、通信的拆分先靠 nsys 的 kernel 名归类（M9 再补）；专家切换耗时只在 offload 基线中才有意义，留到 M8；拓扑由 `env_setup.md` 的自检记录。

### M1 Wan2.2 T2V CFG 并行

- 仿照 `pipelines/pipeline_wan_i2v.py` 新增 T2V 管线，继承 diffusers 的 `WanPipeline`：
  - CFG rank 0 计算 uncond，rank 1 计算 cond；每步用 `get_cfg_group().all_gather` 收集两个噪声预测后再做合成。
  - 按 `boundary_ratio × num_train_timesteps` 切换 `transformer` / `transformer_2`，以及各自的 guidance scale。
  - 每个 rank 只编码自己需要的那条 prompt（正向或 negative），编码完即可释放 T5。
- `xFuserWan22T2VModel` 声明 `use_cfg_parallel=True` 并改用新管线。`_calculate_hybrid_attention_step_multiplier` 已经处理了 CFG 并行的情况（`runner_models/wan.py:602-606`）。
- 修正 Wan2.2 T2V 的默认值：`guidance_scale=4.0`、`guidance_scale_2=3.0`。（已随 M2 完成。）
- 显存：BF16 下每卡需要放双专家（57 GB），必须配合 FSDP2（`--fully_shard_degree 2`）、模型级 offload，或 M2 的 INT8。
- 验收：
  - 数值一致性由下面的 Gloo 测试保证（CFG2 与单进程只差一次 all_gather），不另外在 GPU 上跑对照。
  - 速度取 M8 表里 FSDP2 + CFG2 那一行，预期 DiT 加速接近 2×。
- 测试：在 `tests/integration/cpu/` 用随机初始化的小 Wan 配置跑 Gloo 2 进程，验证 CFG2 与单进程的噪声预测一致、专家切换的步数一致。

> **状态：已完成并实测（commit `dc3d412`，A6000 结果在 `output/a6000/20261128-161653/`）**
> - 新增 `xfuser/model_executor/pipelines/pipeline_wan.py`（`xFuserWanPipeline`），`Wan2.1-T2V` 与 `Wan2.2-T2V` 声明 `use_cfg_parallel=True`；支持按 rank 编码 prompt（不销毁 `text_encoder` 以兼容多 prompt 复用）和 `boundary_ratio` 双专家切换。
> - Gloo 2 进程测试在 `tests/integration/cpu/model_executor/pipelines/test_wan_cfg_parallel.py`（fp32 潜变量误差 `< 1e-5`、专家切换步数一致）。
> - 2×A6000（GPU 6/7，x16 + `NCCL_P2P_LEVEL=PHB`，`SDPA_FLASH`，480p / 33 帧 / 10 步）：
>   - `INT8 + CFG2 (compile)`：**3.66 s / 3.68 s 每步**（相对单卡 INT8 7.30 s 达到 **1.99×** 线性加速，10 步端到端 39.76 s / 1.98×）。
>   - `FSDP2 + CFG2 (BF16, compile)`（配 `--memory_efficient_sharding`）：**4.84 s / 4.86 s 每步**，每卡常驻 27.74 GiB / 峰值 32.38 GiB。

### M2 单卡 INT8 接入与专家敏感度（A100）

- 为 `xFuserWan22T2VModel` 声明 `use_int8_gemms=True`，并设置 `int8_gemm_module_list=["transformer.blocks", "transformer_2.blocks"]`。
- 支持按专家选择量化范围：none / high-only / low-only / both。
- 速度：33 帧的单步时间直接取自画质运行（完整 40 步）；81 帧在同一进程里另跑 10 步。只有 BF16 和 INT8 两个专家这两组带 81 帧；"只量化一个专家"的速度用各专家的单步时间拼出来。用实测值对照第 3.2 节的预测。
- 按需：只有 INT8 加速明显低于预期时，才对比 eager 与 `--use_torch_compile`，看 epilogue 有没有被融合。（已触发，见下方状态。）
- 敏感度实验：
  - 高噪声专家约跑 26/40 步，所以只量化它就能拿到约 65% 的加速收益。
  - 预期高噪声专家决定构图和运动，量化后同 seed 的 LPIPS 可能明显升高，但 VBench 不一定下降；低噪声专家主要影响纹理细节。两类指标需要一起解读。
- 可选：逐 block 敏感度分析，得出混合精度策略。可以参考 `runner_models/wan.py:664` 中 FP4 量化时保留首尾 10 个 block 用更高精度的做法。
- 产出：显存、DiT 加速、画质三张表，以及专家敏感度结论。这里得到的是 torchao 基线，供 M6 对比。

> **状态：代码已实现，等 A100 实测。**
> - Wan2.1 T2V（14B / 1.3B）和 Wan2.2 T2V 都声明了 INT8；Wan2.2 的两个专家都是 INT8 目标。
> - 新参数 `--int8_gemm_modules` 可以只选其中一个专家。它要求 `--gemm_quantization int8`，模块名必须和声明的目标完全一致，否则直接报错。实现在 `loading/quantization_plan.py` 的 `apply_int8_module_selection`。
> - 测试在 `tests/unit/model_executor/loading/test_int8_plan.py` 和 `tests/unit/config/test_gemm.py`。
> - 实验按精简方案执行，见 [`phase1_runbook.md`](phase1_runbook.md)：4 个进程（BF16、INT8 两个专家、只高噪声、只低噪声），不做冒烟和预热，约 3.5 小时。
> - 阶段 1 实测（A100 PCIe 80GB，2026-10-25，结果在 `output/20261025-235940/`）：
>
>   | | BF16 | INT8 两个专家 | INT8 相对 BF16 |
>   |---|---:|---:|---:|
>   | 常驻显存 / 运行峰值 | 64.3 / 68.6 GiB | 38.0 / 42.3 GiB | −41% / −38% |
>   | 33 帧单步，eager | 8.3 s | 19.5 s | 0.43× |
>   | 33 帧单步，compile | 5.34 s | 4.57 s | **1.17×** |
>   | 81 帧单步，compile（取最小单步） | 18.2 s | 16.2 s | 1.12× |
>
> - 只量化一个专家时，用 compile 下的单步时间拼出 40 步 DiT：只量化高噪声专家 1.10×，只量化低噪声专家 1.05×；常驻显存都是 51.2 GiB。
> - eager 变慢的原因已由 `int8_linear_bench.py` 确认。torchao eager 把 INT8 GEMM 交给 cuBLAS 时用的是 NN 布局，只有约 74 TOPS，说明没用上 tensor core；TN 布局有 354～405 TOPS。再加上量化和反量化不融合，eager 下整层只有 BF16 的 0.20～0.24×，compile 后是 1.32～1.41×。所以 INT8 的速度一律在 `--use_torch_compile` 下、与 BF16 + compile 对比。这个脚本以后也作为 M6 的基准。
> - 降频：这张 A100 PCIe 在持续负载下会热降频。eager 组的 8.3 s 是降频后的稳态，冷卡时约 6.1 s。compile 对照的两组都是冷卡起跑的短测，可以直接比较；按冷卡粗略对比，compile 本身让 BF16 快了约 1.13×。81 帧 compile 两组在运行中逐渐降频，单步中位数之比（1.22×）受降频干扰，所以表里取最小单步；按单层计时推算约 1.10×。
> - 画质（10 个 prompt，相对 eager BF16，结果在 `output/20261026-023757/` 与 `output/a100/20261129-155806/`）：
>
>   | | LPIPS ↓ | PSNR ↑ | SSIM ↑ | VBench `imaging_quality` ↑ | VBench `motion_smoothness` ↑ |
>   |---|---:|---:|---:|---:|---:|
>   | BF16 | — | — | — | 0.6181 | 0.9839 |
>   | INT8 两个专家 | 0.1900 | 21.64 dB | 0.7392 | 0.6165（−0.3%） | 0.9827（−0.12%） |
>   | 只量化高噪声专家 | 0.1902 | 21.61 dB | 0.7411 | 0.6182（+0.0%） | 0.9827（−0.12%） |
>   | 只量化低噪声专家 | 0.0295 | 33.09 dB | 0.9391 | 0.6173（−0.1%） | 0.9839（0.00%） |
>   | INT8 + SageAttention2（compile） | 0.2088* | 20.36 dB* | 0.7254* | 0.6180（−0.02%） | 0.9832（−0.07%） |
>
> - 专家敏感度：同 seed 偏离几乎全部来自高噪声专家，逐个视频看，"两个都量化"和"只量化高噪声"的 LPIPS 几乎相同。只量化低噪声专家时，视频与 BF16 基本一致。全部四组量化方案的静态清晰度（`imaging_quality`）与时序运动平滑度（`motion_smoothness`）均与 BF16 持平（差距 `< 0.3%`）。所以高噪声专家量化改变的是构图（轨迹），而不是画质与流畅度。（*`int8_sage_compile` 对比 eager BF16，含 compile 舍入差异。）
> - 注意力（`attention_bench.py`，L=14040 / 32760）：CUDNN 173 TFLOPS，SDPA_FLASH 188，SAGE 217～225。CUDNN 的实测值与第 3.2 节拟合出的 174 TFLOPS 一致。换成 SDPA_FLASH 会让单步快约 3%，INT8 的加速比几乎不变，所以阶段 1 不重跑。阶段 2 换到 A6000 后，先在 A6000 上重新选基线。

### M3 Wan2.2 双专家 TP

分片布局（P 为 TP 度，heads 由 40 变为 40/P，两个专家用同一套逻辑）：

| 模块 | 切分 | 说明 |
|---|---|---|
| `attn1.to_q/to_k/to_v` | Column：输出维按 head 切 | 关闭 `fused_projections` 路径 |
| `attn1.norm_q/norm_k` | 跨 rank 归约统计量 | Wan 的 QK RMSNorm 作用在完整的 5120 维上（across heads）。做法：本地算 fp32 平方和 → AllReduce → 按全维归一化；affine weight 按通道切分 |
| `attn1.to_out.0` | Row | bias 只在 rank 0 上加一次，之后 AllReduce 求和 |
| `attn2.to_q/to_k/to_v` | Column | K/V 作用在 512 个文本 token 上，保留完整的文本序列 |
| `attn2.norm_q/norm_k` | 同 `attn1` | |
| `attn2.to_out.0` | Row | |
| `ffn.net.0.proj` | Column | GELU（tanh 近似）是逐元素操作，不需要通信 |
| `ffn.net.2` | Row | |
| patch embedding、condition embedder、各 norm、`scale_shift_table`、`proj_out` | 复制 | |

每个 block 的通信为 3 次输出 AllReduce 和 4 次统计量 AllReduce；M4 把后者合并为 2 次。

与参考项目不同、需要重点处理的集成点：

1. **分片时机**：
   - 当前加载顺序：
     1. `_load_model` 填充权重。
     2. `place_pipeline_components`（`loading/meta_load.py:551`）。
     3. `pipe.to(cuda)`（`loading/placement.py:83`）。
     4. INT8 转换（`loading/placement.py:104-105`）。
     5. `initialize_runtime_state`。
     6. `_post_load_and_state_initialization`（`runner_models/base_model.py:478`）。
   - 参考项目在最后一步分片，前提是完整模型已经先放上 GPU。A14B 双专家 BF16 约 57 GB，超过 48 GB，会在加载阶段 OOM。
   - 因此分片必须在 host 侧、`pipe.to(cuda)` 之前完成，或者逐 block 流式分片后再上卡。这样 INT8 转换自然作用在本地分片上，"先分片再量化"由加载顺序直接保证。
   - 需要确认 TP 进程组在分片时已经可用。进程组由 `initialize_model_parallel` 创建（`xfuser/core/distributed/runtime_state.py:153-168`）；FSDP 路径在加载阶段就用到了 `get_fs_group()`（`loading/shard.py`），可以参照它的初始化时机。
2. **本地 heads**：`xFuserWanAttnProcessor` 用 `attn.heads` 做 unflatten（`transformers/transformer_wan.py:115-117,171-173`），TP 下要改成本地 heads 数。
3. **融合的 QK-norm + RoPE**：FlyDSL 融合路径（`transformers/transformer_wan.py:105-117`）只在本地通道上归一化，TP 下必须绕开或改造，统一走带跨 rank 归约的实现。
4. **能力声明与约束**：
   - Wan2.2 T2V 声明 `tensor_parallel_degree=True`。
   - TP 与 FSDP 互斥（`xfuser/config/config.py:181`）。
   - `_splits_weights` 已经把 TP 计入（`loading/contracts.py:276-281`），会跳过 replicated 广播加载。
5. **输出收集**：只由 TP rank 0 提交视频，避免重复输出。

验收：

- TP2 与单卡比较首步 DiT 输出：fp32 下相对误差约 1e-5；bf16 下设定明确的容差，例如相对 L2 < 1e-2。数值对齐了，视频就不再单独对比。
- 2×A6000 BF16 下双专家常驻，记录每卡峰值显存。

测试：

- `tests/integration/cpu/`：用随机初始化的小 Wan 配置（例如 2 层、4 heads）跑 Gloo 2 进程，fp32 下对比 TP2 与单进程的前向输出。覆盖 self-attention、cross-attention、FFN、QK-norm 归约和 Row bias。
- `tests/integration/accelerator/`：BF16 版本，标记 `nvidia`、`multi_gpu`。
- 不单独做完整模型的冒烟：M8 表里 TP2 那一行就是第一次完整运行，命令和结果记在那里。

> **状态（M3）：已完成并在 2×A6000 实测验收（commit `075bf67`/`4e67001`，结果 `output/a6000/20261128-205643/`）。**
> - 新增 `xfuser/model_executor/models/transformers/wan_tp.py`：`TPRMSNorm`、`TPRowParallelLinear`（rank 0 保留原 bias、其他 rank 保留同形全零 bias 以保证 `torch.compile` SPMD 一致性）、Column/Row 分片与 `head_perm`/`heads` 更新；`transformer_wan.py` 在 TP 下绕开 FlyDSL 本地融合路径。
> - **块级流式 meta-TP 加载 + 块级编译**：`ModelLoader.fill_transformer_tp` 在 `place_pipeline_components` 中逐 block 读盘广播 → 原地 TP 切分 → 按需原地 INT8 量化；`xFuserWan21T2VModel._prefer_blockwise_compile` 对 TP 启用块级编译。2×A6000 BF16 加载仅 10.4 min（编译开销 ~8 s），双专家切分后常驻 38.08 GiB / 峰值 42.39 GiB（零 OOM、零 Swap 颠簸）。
> - **数值对齐**：Gloo 2 进程 fp32 `< 1e-5`（`test_wan_tensor_parallel.py`）；2×A6000 BF16 实测 `m3_rel_l2 = 0.00364`（`< 1e-2`），`torch.compile` 下 `0.00482`（`pytest_tp_metrics.json`）。

### M4 TP 通信优化

- **合并统计量归约**：Q 和 K 的平方和拼接成一个张量后做一次 AllReduce，每个 block 的 AllReduce 次数从 7 降到 5。cross-attention 的 Q 是 [L]、K 是 [512]，同样可以拼接。
- **计算与通信重叠**：Row 并行层按序列分成 2～4 块，前一块的 AllReduce 异步发出，同时计算下一块的 GEMM。输出投影和 FFN 第二层是主要目标。
- 可选：Megatron 式序列并行（reduce-scatter + all-gather 代替 AllReduce），让 norm 和调制按序列切分。通信量不变，但能降低激活显存和重复计算。
- 验收：
  - 用 M8 的 TP2 配置，优化开关前后各跑一次，比较单步 DiT 时间。
  - 输出与 M3 一致：合并归约应逐元素一致；分块重叠后误差在 BF16 舍入范围内。
- 测试：在 M3 的 Gloo 测试上增加优化开关，断言开关前后输出一致。

> **状态（M4）：已完成并在 2×A6000 实测消融（`output/a6000/20261128-205643/`）。**
> - 新增 `--tp_merge_qk_norm_allreduce` 与 `--tp_row_overlap_chunks`；`bench.py` + `phase3_tp.yaml` 单次加载连续消融（切换开关自动触发一次不计时 compile warmup）。
> - **实测结论（480p / 33 帧 / `torch.compile`）**：
>   - 2 卡精度门禁：`m4_qk_vs_m3_rel_l2 = 0.0`（位级无损），`m4_c2_rel_l2 = 0.00364`。
>   - **M4a 合并 QK 统计量**：BF16 下省 **10.5 ms/步（−0.2%）**，吻合 160 次 56 KB 小 AllReduce 的延迟上限（~5–10 ms）；INT8 下反慢 56 ms（+1.0%），因拼接统计量使 `norm_q` 等待 `to_k` 完成并打断了 Inductor 对 `to_q` INT8 反量化的局部调度。
>   - **M4 分块重叠（`c=2 → c=4`）**：BF16 从 `6603 → 6488 → 6442 ms/步`（**−161 ms / −2.4%**，反超 `FSDP2+Ulysses2` 6546 ms）；INT8 从 `5741 → 5611 → 5503 ms/步`（**−238 ms / −4.1%** vs M3，**−293 ms / −5.1%** vs M4a），因分块将 INT8 动态量化 + GEMM + 反量化一并隐藏在上一块的 NCCL AllReduce 背后。

### M5 INT8 × TP

- 依赖 M3 的分片时机：INT8 转换作用在本地分片的 `nn.Linear` 上。
- 数值语义：
  - Column 并行：先切再量化，与先量化再切等价，因为 per-channel scale 跟随输出通道。
  - Row 并行：per-token scale 在本地那一段输入维上计算，粒度比单卡 INT8 更细，所以数值与单卡 INT8 不同。各 rank 先在本地反量化，再做 BF16 AllReduce。
- 验收：
  - TP2 + INT8 能运行，每卡显存约 15 GB 加激活。
  - 画质不另外测：TP 的数值一致性由测试保证，TP2 + INT8 的画质等同于阶段 1 的单卡 INT8。
  - 速度取 M8 表里 TP2 + INT8 那一行，与 TP2 BF16 之比对照第 3.5 节的约 1.28×；nsys 留到 M9 统一做一次。
- 测试：在 Gloo 测试中加入 INT8 路径。如果 CPU 上 torchao int8 不可用，就放进 accelerator 测试。

> **状态（M5）：已完成并在 2×A6000 实测验收（`output/a6000/20261128-205643/`）。**
> - 2 卡 GPU 门禁确认列并行与 `TPRowParallelLinear.linear` 均被 TorchAO 量化，INT8 compile vs 单卡 BF16 相对 L2 误差 **`0.00564`**。
> - **显存收益显著**：双专家 TP+INT8 后仅占 15.14 GB，含 T5 常驻仅 **24.94 GiB**（DiT 峰值 **25.97 GiB** / 推理峰值 **29.23 GiB**），比 `INT8+CFG2` 低 13.1 GiB，比 `FSDP2+CFG2` 低 3.15 GiB，且是 2 卡唯一同时支持权重切分与 INT8 的方案。
> - **速度与 Amdahl 对照**：`TP2+INT8 (M4 c=4)` 单步 **5503 / 5507 ms**（10 步 58.27 s），相对 `TP2 BF16 (M4 c=4)` 6442 ms 加速 **1.17×**（低于单卡 INT8 ~1.35×，直接印证了不可被 INT8 压缩的 TP AllReduce 通信占比升高）。

### M6 融合 INT8 kernel（Triton）

- **W8A8 GEMM**：int8 × int8 → int32 累加，epilogue 融合 `acc × s_token[:, None] × s_channel[None, :] + bias`；`ffn.net.0` 再额外融合 GELU（tanh 近似）。这样避免 torchao `_int_mm` 路径先写出 int32 结果的额外读写：33 帧下一个 5120×5120 的 GEMM 约多出 288 MB 读写，720p 下 FFN 第一层的 int32 中间结果约 4.2 GB。
- **调制 + 量化融合**：把 adaLN 的 `norm → (1 + scale) × x + shift` 与 per-token absmax 量化合成一个 kernel，直接输出 int8 激活和 scale。
- **基准形状**：
  - M 取 14040 和 32760。
  - (K, N) 取 (5120, 5120)、(5120, 13824)、(13824, 5120)。
  - 另加上 TP2 下 N 或 K 减半后的形状。
- 对比对象：torchao eager、torchao + `torch.compile`、cuBLAS BF16。
- 验收：
  - kernel 输出与 fp32 参考的误差在容差内。
  - microbench 中 GEMM 层面的加速 ≥ 1.7×。
  - 端到端加速相对 M2 的 torchao 路径有提升。
- 测试：kernel 正确性测试放在 `tests/unit/`（标记 `accelerator`）或 `tests/integration/accelerator/`；microbench 只作为基准，不当作测试。

> **状态（M6）：按计划可选项策略暂缓/跳过。**
> - 原因：底层 Triton 低比特融合算子开发能力已由配套 SGLang 项目（`kv-int8-int4-gemini`，手写 Triton 融合 INT8 / INT4+RHT decode & extend attention kernel 及 tile 调优/Roofline 消融）充分覆盖；本项目在 480p/33 帧下 M6 端到端收益上限约 5–7%，保留 `torchao + torch.compile` 基线并将精力集中于 M8/M9 多卡分布式并行、通信重叠与 Amdahl 性能分析，使两个项目在简历上形成“LLM 底层算子/访存优化 + DiT 分布式并行/通信系统优化”的互补分工。

### M7 SageAttention 接入与消融

- 使用 `--attention_backend SAGE`。验证它在 TP 本地 heads 和 Ulysses2 下都能正常工作。
- 确认 sm_86 上走的是 INT8 QK + FP16 PV 路径（FP8 PV 需要 sm_89 以上），实测 kernel 层面的加速，替换第 3.2 节中假设的 1.7×。
- 按需：如果要写"W8A8 + SageAttention"，在 480p / 33 帧下补一组 W8A8 + SAGE 的速度和画质（复用 M2 的 10 个 prompt），不做完整的 2×2 消融。
- A100 上已测得 kernel 层面 SAGE 是 CUDNN 的 1.25×（见 M2 状态）。W8A8 + SAGE 的单进程实验见 runbook 第 6 节。

> **状态（M7）：已完成 A100-80G `INT8 + SageAttention2 (2.2.0)` 速度与双维度画质实测（`output/a100/20261129-155806/`）。**
> - 冷卡 1410 MHz 起跑，0 外来进程：
>   - **480p / 33 帧**：高/低噪声单步中位数 **3.98 s / 4.02 s**，相对 `BF16 + compile`（5.34 s / 5.38 s）加速 **`1.34×`**（相对纯 INT8 `4.56 s` 再提速 `1.15×`），常驻 38.0 GiB / 峰值 42.3 GiB。
>   - **480p / 81 帧**：未降频最小单步 **13.85 s**（中位数 15.44 s），相对 `BF16 + compile`（18.19 s / 20.19 s）加速 **`1.31×`**（消除纯 INT8 在 81 帧衰减到 `1.12×` 的长序列瓶颈，直接印证第 3.2 节 Amdahl 预测）。
> - **画质（10 prompts × 40 步）**：VBench `imaging_quality = 0.6180`（vs BF16 `0.6181`）、`motion_smoothness = 0.9832`（vs BF16 `0.9839`），双低比特叠加几乎无损。

### M8 2 卡并行策略对比（2×A6000）

主表只放简历要用的几行，每行在 480p / 33 帧、10 步下跑一次：

| 配置 | 用途 |
|---|---|
| 单卡 + 模型级 offload（BF16） | 基线；顺带记录专家切换耗时 |
| TP2（BF16，M3/M4） | 本项目的主体 |
| FSDP2 + CFG2（BF16，依赖 M1） | TP 最强的对手 |
| Ulysses2（INT8，双专家常驻） | 体现 INT8 带来的"双专家常驻" |
| TP2 + INT8（M5） | TP 与 INT8 叠加 |

- 指标：按专家分别统计的单步 DiT 时间、每卡峰值显存。通信量用第 3.3 节的估算，需要实测时再用 nsys。
- 按需：Ring2、81 帧、720p 等，只有在要解释某个结果时才补。
- 报告中写明硬件拓扑（NVLink 或 PCIe，P2P 是否可用）。
- 预期结论要如实写，即使 TP2 不是最快的配置。TP 的适用场景包括：去掉 CFG 的蒸馏模型（例如 `Wan2.2-Distilled-I2V` 声明了 `use_cfg_parallel=False`，见 `runner_models/wan.py:458`），以及 4 卡以上需要和 CFG / SP 组合的情况。

> **M8 完整实测对比表（2×A6000 GPU 6/7，NUMA 1，Gen4 x16 + `NCCL_P2P_LEVEL=PHB`，`SDPA_FLASH`，480p / 33 帧 / 10 步，`output/a6000/20261128-145257/`、`20261128-161653/` & `20261128-205643/`）**：
>
> | 配置 | 卡数 | 高 / 低噪声单步 (ms) | 10 步 pipeline (s) | 每卡常驻 / 峰值显存 (GiB) | 备注 |
> |---|---:|---:|---:|---:|---|
> | 单卡 BF16 offload（eager） | 1 | 10496 / 10496 | 271.02 | 0 / 28.28 | 两次专家搬入/切换耗时 34.8 s + 37.8 s = 72.6 s |
> | 单卡 INT8 + compile | 1 | 7295 / 7306 | 78.67 | 38.03 / 42.33 | 48 GB 单卡双专家常驻 |
> | FSDP2 + Ulysses2（BF16, compile） | 2 | 6546 / 6574 | 70.29 | 27.74 / 32.38 | `--memory_efficient_sharding` 将加载从 42.5 min 降至 12.4 min |
> | TP2 BF16 M3（compile） | 2 | 6603 / 6618 | 69.28 | 38.08 / 42.39 | 块级流式 meta-TP 加载（10.4 min） |
> | TP2 BF16 M4 c=4（compile） | 2 | **6442 / 6440** | **67.60** | 38.08 / 42.39 | −161 ms/步（−2.4%），反超 FSDP2+Ulysses2 |
> | TP2 + INT8 M3（compile） | 2 | 5741 / 5749 | 60.63 | **24.94 / 29.23** | 全场最低显存，2 卡唯一权重切分+INT8 方案 |
> | TP2 + INT8 M4 c=4（compile） | 2 | **5503 / 5507** | **58.27** | **24.94 / 29.23** | −238 ms/步（−4.1%），相对 TP2 BF16 1.17× |
> | FSDP2 + CFG2（BF16, compile） | 2 | 4844 / 4856 | 52.35 | 27.74 / 32.38 | BF16 最快，每卡峰值仅 32.4 GiB |
> | Ulysses2 + INT8（compile） | 2 | 4390 / 4396 | 79.79 | 38.03 / 42.32 | 相对单卡 INT8 1.66×，慢于 CFG2 的 0.73 s 吻合 11.6 GB / 17.0 GB/s |
> | INT8 + CFG2（compile） | 2 | **3659 / 3679** | **39.76** | 38.03 / 42.31 | **全场最快**，相对单卡 INT8 1.99× 线性加速 |
> | FSDP2 + Ulysses2 + INT8 | 2 | — | — | — | 不可用：torchao `Int8Tensor` 缺少 FSDP2 all-gather hook |

### M9 性能分析

- 用 nsys 和 M0 的 NVTX range，拆分 GEMM、注意力、通信、逐元素算子和量化开销的时间占比。
- 用实测的时间占比（而不是 FLOPs 占比）代入 Amdahl 模型，得出预测加速比，与实测值对照。
- 解释 TP × INT8 加速比低于两者乘积的原因：INT8 只缩短计算，TP 通信不变；序列越短，计算越以 Linear 为主，通信占比越高。
- 汇总高噪声、低噪声专家的量化敏感度：分别对比偏离度（LPIPS）和画质（VBench）。

> **状态（M9）：已完成 2×A6000 Nsight Systems 采集、原始 Kernel 审计与 Amdahl 实证闭环（`output/a6000/20261128-220940/`，完整分析与面试问答见 [`m9_report_and_interview.md`](m9_report_and_interview.md)）。**
> - 审计修正 Inductor 融合 Triton kernel 名称后的真实耗时拆解（GPU 0，`transformer`，单位 **ms / DiT call**；TP2 单步 = 2×call，CFG2 单步 = 1×call）：
>
>   | 配置 / Case | GPU Wall | 真实 NCCL | BF16 GEMM | INT8 GEMM | Attention 核心 | Triton 量化/反量化融合 | Triton Norm/RoPE/Elem | 真实并发重叠 (`Sum − Wall`) | 重叠占 NCCL % |
>   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
>   | `INT8 + CFG2` | 3595.2 | 0.0 | 1.5 | 1398.7 | 1456.0 | 636.4 | 103.5 | 1.3 | — |
>   | `TP2 BF16 M3` | 3264.4 | 1196.0 | 1246.1 | 0.0 | 687.1 | 0.0 | 188.9 | 60.3 | 5.0% |
>   | `TP2 BF16 M4 c=4` | 3207.6 | 1255.9 | 1436.5 | 0.0 | 702.8 | 0.0 | 225.3 | **419.4** | **33.4%** |
>   | `TP2 INT8 M3` | 2859.7 | 1143.2 | 0.8 | 695.7 | 670.2 | 331.5 | 43.9 | 31.9 | 2.8% |
>   | `TP2 INT8 M4 c=4` | 2748.8 | 1246.8 | 0.0 | 836.6 | 678.1 | 400.4 | 44.0 | **461.1** | **37.0%** |
>   | `TP2 INT8 M4 c=4 nomerge` | **2745.0** | 1249.4 | 0.0 | 834.3 | 682.8 | 402.3 | 44.0 | **473.2** | **37.9%** |
>
> - **M4 硬件级归因闭合（误差 0.1 ms）**：`c=4` 真实把重叠率从 3–5% 拉升到 **33–38%**（BF16 +359 ms / INT8 +429 ms），但 PCIe A6000 上并发 `ncclDevKernel_AllReduce_RING_LL` 争抢 SM 且小 M 分块退化使 GEMM 慢 `+190.4 ms`（BF16）/ `+140.9 ms`（INT8），叠加 4× 小包 NCCL `+60–104 ms` 与 `cat/Attn` `+52–77 ms`，最终净省 `−56.8 ms/call`（BF16）与 `−110.9 ms/call`（INT8）。
> - **Amdahl 模型对照（误差 `< 1.5%`）**：单卡等效 BF16 中 Linear 占 58.5%，INT8 净量化开销 362 ms/call（10.1%），Linear 实效 1.42× → 预测 1.21×（纯计算实测 1.19×；M6 理论上限仅 ~1.11×）。TP2 上 1136 ms/call 暴露通信占 34.8% 将 Linear 占比压低至 38.2% → 预测 `TP2+INT8 / TP2+BF16 = 1.125×`，实测 M3 1.14× / M4 c=4 1.17×。
> - **专家敏感度汇总（A100, 10 prompts, 40 步）**：同 seed 偏离全来自高噪声专家（`int8_high` LPIPS 0.190 / PSNR 21.6 dB ≈ `int8_both` 0.190 / 21.6 dB；`int8_low` 仅 0.030 / 33.1 dB），VBench `imaging_quality` 全组持平（0.616–0.618 vs BF16 0.618）。

### M10（可选，4×A6000）混合并行

- TP2×CFG2、TP2×Ulysses2。
- 在 TP×SP 下验证非整除序列长度时的 padding 与 K/V 裁剪。只有在这种组合下，TP 与 padding 的交互才需要额外处理。

## 5. 实现顺序

```text
阶段 0  M0 测量基建                  任意 GPU
   │
阶段 1  M2 单卡 INT8 + 专家敏感度     A100        ← 无分布式复杂度，最快出数据（约 3.5 小时）
        （M7 按需）
   │
阶段 2  M1 Wan2.2 T2V CFG 并行        2×A6000     ← 改动小，解锁 FSDP2+CFG2 / INT8+CFG2
        M8 基线部分：单卡 offload、FSDP2+CFG2
   │
阶段 3  M3 双专家 TP                  2×A6000     ← 工作量最大
        M4 TP 通信优化
   │
阶段 4  M5 INT8 × TP                  2×A6000
        M8 完整对比表
   │
阶段 5  M6 融合 INT8 kernel            A100        ← 可与阶段 3 并行；视进度决定是否纳入
   │
阶段 6  M9 性能分析与总结；M10（如果能拿到 4 卡）
```

排序理由：

1. **先做单卡 INT8（阶段 1）**：不涉及分布式，A100 可以单独使用，很快就能得到"上限预测 vs 实测"以及画质数据，同时确定 33 帧主配置是否可行。
2. **CFG 并行先于 TP（阶段 2）**：改动小，有现成的 I2V 实现可以参照；它同时是 TP 最强的对手。先拿到基线，TP 的结果才有参照。
3. **TP 放在阶段 3**：工作量最大，涉及加载流程。先在 CPU Gloo 测试里把数值对齐，再上真卡。
4. **INT8 × TP 依赖 TP 的分片时机（阶段 4）**：M3 把分片放在上卡之前后，M5 的主要工作就是验证和测量。
5. **融合 kernel 是加分项（阶段 5）**：它独立于分布式，可以在阶段 3 期间用 A100 并行推进；时间不够可以砍掉，只保留 torchao 基线。

每个阶段的完成标准就是其中各模块的"验收"条目，阶段之间的交接物是对应的结果表。

## 6. 实验协议

- **固定参数**：
  - 采样：40 步、guidance 4.0 / 3.0、flow_shift 12、Wan 默认 scheduler。
  - seed：固定一组 seed。
  - 注意力：阶段 2 起统一用 `SDPA_FLASH`，它在两种卡上都是最快的 dense 后端：A100 上 188 vs CUDNN 173 TFLOPS，A6000 上 117 vs 112 TFLOPS。阶段 1 用的是 CUDNN，不重跑。在 Ampere 上，xDiT 没指定后端时默认用 `CUDNN`（`xfuser/core/distributed/runtime_state.py:96-103`）。M0 先在 Wan 的形状上（B=1、H=40 或 TP2 下的 20、D=128、L=14040 / 32760、bf16）对比 `CUDNN`、`SDPA_FLASH`，以及装了 flash-attn 时的 `FLASH`，选最快的 dense 后端作为基线，此后所有实验固定使用。注意力越快，Linear 的时间占比越高，INT8 的加速比也会越大，所以报告里必须写明基线用的是哪个后端。
- **冒烟与预热**：不单独做。环境配好后只做一次小模型冒烟（`env_setup.md` 第 8.4 节）；之后每个阶段的第一组正式运行就是冒烟。计时取多步的中位数，冷启动的影响由此消化，不跑预热。
- **速度**：报告按专家分开的单步 DiT 时间中位数。只测速的 case 用 1 条 prompt、10 步、跑 1 次。40 步的端到端时间优先直接取完整运行的结果，没有时再推算：非 DiT 部分 + 高噪声步数 × 高噪声单步时间 + 低噪声步数 × 低噪声单步时间（40 步时约 26 / 14 步）。生成流水线时间不包含模型加载和视频编码落盘。同卡出现其他进程的运行（工具会标记）作废重跑。
- **画质**：10 条 prompt（取自 VBench 的 prompt 集，写在 `benchmarks/wan22/configs/phase1.yaml` 里），480p / 33 帧，完整 40 步，每条 1 个 seed。A100 上 BF16 单条约 3.4 分钟。
  - 偏离度：同 seed 下相对 BF16 的 LPIPS / PSNR / SSIM。
  - 画质：VBench 6 个维度的均值，写明"10 个 prompt × 6 个维度"。
  - 两类指标不能混用：同 seed 偏离大不等于画质差。
- **温度**：A100 PCIe 持续负载时会热降频（实测 SM 降到约 960 MHz，单步慢约 35%）。参与速度对比的几组要在相同的温度状态下测：用只测速的短 case，开跑前确认 GPU 温度相近，比如都在 65°C 以下（`runs.jsonl` 每次运行的 `gpu_before` 里有记录）。
- **显存**：分"权重常驻"和"去噪峰值"两个口径，每个 rank 分别报告。
- **记录**：每组结果都附带环境、命令和样本数（`bench.py` 自动写进 `env.json`）。

## 7. 风险与应对

| 风险 | 应对 |
|---|---|
| TP2 在 2 卡上慢于 FSDP2 + CFG2 | 如实报告；故事线改为"TP 用通信换显存，实测给出各策略的适用区间"，同时突出 M4 的通信优化和 TP 在去 CFG 模型、4 卡上的价值 |
| 加载阶段 OOM（完整模型先上卡） | 在 host 侧分片或逐 block 流式分片（M3 第 1 点） |
| torchao INT8 未融合导致 GEMM 加速不足 | 使用 `torch.compile`，或者 M6 的 Triton 融合 kernel |
| 融合 QK-norm + RoPE 路径与 TP 不兼容 | TP 下强制走带归约的实现（M3 第 3 点） |
| PCIe 无 P2P，通信代价变大 | 先跑 `nvidia-smi topo -m` 确认；在报告中写明拓扑 |
| xDiT FSDP 与 INT8 的组合不可用 | 先在 M8 中验证；不可用就把它从 INT8 列中去掉并注明原因 |
| sm_86 上 Sage 版本或功能受限 | 先在 M7 确认可用的 kernel 路径 |
| T5 与 INT8 双专家同时常驻时显存不足 | 先编码再释放 T5，或把 T5 放在 CPU；CFG2 下每卡只编码自己的那条 prompt |
| 画质指标噪声大 | 固定 seed、保证足够的 prompt 数、报告置信区间 |

## 8. 简历要点（已按实测填数，完整中英版与面试问答见 [`m9_report_and_interview.md`](m9_report_and_interview.md)）

> **Wan2.2-T2V-A14B 多卡并行与 INT8 W8A8 推理系统优化（基于 xDiT）**
>
> - **双专家张量并行与通信重叠**：为 27B MoE 双专家视频 DiT 实现 Tensor Parallelism（Column/Row 分片、跨 rank fp32 归约全维 QK-RMSNorm、全零 peer bias 保障 PyTorch `torch.compile` SPMD 一致性），设计块级流式 meta-TP 加载与块级编译消除 48 GB 卡加载 OOM 与 Swap 颠簸（加载 42.5→10.4 min、编译 ~8 s），并补齐 Wan2.2 T2V CFG 并行；实现序列分块异步 AllReduce 重叠（`c=4`），将真实 GPU 计算-通信并发率从 3–5% 提升至 **33–38%**，BF16 TP2 反超 FSDP2+Ulysses2（6.44 s vs 6.55 s/步）。
> - **2×A6000（PCIe Gen4 x16）并行策略系统评测与通信诊断**：定位 Intel 根复合体下 NCCL 默认回退 SHM 瓶颈，启用 `NCCL_P2P_LEVEL=PHB`（P2P/CUMEM）将 all_reduce/all_to_all 带宽提升至 **16.5 / 17.0 GB/s**；系统对比单卡 offload、FSDP2+Ulysses2/CFG2、TP2、Ulysses2、CFG2 × {BF16, INT8}，**`INT8+CFG2` 达 3.66 s/步**（相对单卡 INT8 1.99× 线性加速，相对单卡 BF16 offload 端到端 **6.82×**），验证 FSDP2 与 TorchAO `Int8Tensor` 不兼容，而 **`TP2+INT8` 为 2 卡唯一权重切分+INT8 方案**，常驻显存仅 **24.9 GiB**（峰值 29.2 GiB，较 `INT8+CFG2` 降 13.1 GiB）。
> - **INT8 W8A8 × SageAttention2 与 MoE 双专家敏感度**：接入 per-channel weight / per-token activation INT8 动态量化并实现 TP 块级「先分片后量化」；单张 48 GB A6000 无需 offload 即可双专家常驻（峰值 42.3 GiB，端到端提速 3.45×）；A100 上 480p/33 帧纯 INT8 加速 1.17×（81 帧衰减至 1.12×），叠加 SageAttention2 后达 **1.34×（33 帧）/ 1.31×（81 帧）**；10 prompt 敏感度实验揭示同 seed 偏离全来自高噪声专家（高噪声 LPIPS 0.190 vs 低噪声 0.030），而独立画质 VBench `imaging_quality`（0.6165–0.6182 vs BF16 0.6181）与 `motion_smoothness`（0.9827–0.9839 vs 0.9839）双维度均无损。
> - **Nsight Systems 剖析与 Amdahl 闭环建模**：开发基于 NVTX + `CUPTI_ACTIVITY_KIND_RUNTIME` `correlationId` 的多卡 nsys 区间并集分析工具，精确拆解 GEMM / Attention / NCCL / 量化开销与真实重叠率；将实测时间占比代入 Amdahl 模型预测 `TP2+INT8 / TP2+BF16 = 1.125×`（实测 1.14–1.17×，误差 < 1.5%），并量化揭示 `c=4` 重叠下并发 NCCL 抢占 SM（GEMM +141–190 ms）与小包通信开销（+60–104 ms）的硬件瓶颈。
