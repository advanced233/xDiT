# A6000 双卡带宽诊断与 M8 基准

基线 `7d4c3dc051d3b1ef1e21c57cc53a2f4a54b6b40a`。使用物理 GPU 6、7（NUMA 1，拓扑 NODE）。CUDA 逻辑卡 0、1 依次对应物理 6、7。
执行时间 2026-11-28T14:54:15.118141+08:00 至 2026-11-28T16:02:01.228406+08:00。每组启动前核对显存低于 1 GB、无计算进程。运行结束释放本组进程。
环境版本 torch 2.14.1+cu126, torchao 0.18.0+cu126, diffusers 0.41.0, transformers 5.20.2。

## 带宽诊断

| 设置 | NCCL 通道 | 消息量 (MiB) | all_reduce (GB/s) | all_to_all (GB/s) |
|---|---|---:|---:|---:|
| nccl-default | SHM/direct/direct | 64 | 15.0 | 13.5 |
| nccl-default | SHM/direct/direct | 256 | 15.2 | 13.6 |
| nccl-default | SHM/direct/direct | 1024 | 15.2 | 13.6 |
| nccl-phb | P2P/CUMEM | 64 | 16.1 | 16.8 |
| nccl-phb | P2P/CUMEM | 256 | 16.5 | 17.0 |
| nccl-phb | P2P/CUMEM | 1024 | 16.5 | 17.0 |
| nccl-no-p2p | SHM/direct/direct | 64 | 15.0 | 13.5 |
| nccl-no-p2p | SHM/direct/direct | 256 | 15.0 | 13.6 |
| nccl-no-p2p | SHM/direct/direct | 1024 | 15.0 | 13.6 |

| 裸拷贝方向 | GB/s |
|---|---:|
| GPU 6 → GPU 7 | 22.7 |
| GPU 7 → GPU 6 | 22.6 |
| CPU 锁页内存 → GPU 6 | 25.2 |
| GPU 6 → CPU 锁页内存 | 26.3 |

物理 GPU 6 在诊断命令期间采样到 Gen1 x16, Gen2 x16, Gen4 x16。

物理 GPU 7 在诊断命令期间采样到 Gen1 x16, Gen2 x16, Gen4 x16。

优先级 2 统一启用 `NCCL_P2P_LEVEL=PHB`。
PHB 有 P2P 且无报错，两个 1024 MiB collective 均须快于默认。

## M8 双卡基准

配置为 `480p_33f_speed`（480×832、33 帧、10 步、不保存视频），统一使用 `SDPA_FLASH`。显存指标来自 benchmark 写出进程（rank 1，物理 GPU 7）。

| 尝试 | 状态 | transformer / transformer_2 (ms/步) | pipeline (s) | resident / DiT peak / run peak (GiB) |
|---|---|---:|---:|---:|
| A ulysses2_int8_compile | COMPLETED | 4389.727 / 4395.770 | 79.786 | 38.033 / 39.301 / 42.323 |
| B fsdp2_ulysses2_bf16_compile | FAILED | — / — | — | 35.205 / — / — |
| C fsdp2_ulysses2_int8_compile | FAILED | — / — | — | — / — / — |

未完成和异常记录

- fsdp2_ulysses2_bf16_compile：超过运行时限 2700 秒。
- fsdp2_ulysses2_int8_compile：进程退出码 1，见完整日志。 torch.distributed.elastic.multiprocessing.errors.ChildFailedError:

首次启动时，私有诊断脚本缺少进程检查模块的导入，已修复后重新执行。原始失败日志保留在本目录。
