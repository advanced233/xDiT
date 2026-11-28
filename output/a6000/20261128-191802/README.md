# A6000 阶段 3 与阶段 4：Wan2.2 TP2 消融

代码基线 `075bf67733c81dd80a772593fd306349c8add825`。运行窗口 2026-11-28T19:18:04.828620+08:00 至 2026-11-28T19:18:41.021944+08:00。
物理 GPU 与 NUMA 见各尝试，当前和最大代际/宽度见 PCIe 采样日志。每组仅暴露所选两卡，`NCCL_P2P_LEVEL=PHB`，HF 离线。
环境包版本：torch 2.14.1+cu126, torchao 0.18.0+cu126, diffusers 0.41.0, transformers 5.20.2。

## TP 正确性门禁

状态 **FAILED**，退出码 1，GPU [6, 7]，耗时 35.22 秒。
1 failed in 29.63s

## 尝试与阶段耗时

| 尝试 | GPU | NUMA | 采样链路（按 GPU） | 状态 | 总耗时 s | 至编译 s | 至首次推理 s |
|---|---|---:|---|---|---:|---:|---:|
| pytest_tp_gpu | 6, 7 | 1 | 6: Gen1 x16; 7: Gen1 x16 | FAILED | 35.220 | — | — |

## 速度与消融

「阶段完成」是从该尝试启动到脚本首次读到该 case 结果的累计秒数，包含加载、编译和 warmup，按约 5 秒轮询采集。推理计时来自 benchmark，排除切换配置触发的不计时 warmup。

| Run | case | 尝试 | transformer ms/步 | transformer_2 ms/步 | DiT ms | pipeline s | 阶段完成 s | 外来进程 |
|---|---|---|---:|---:|---:|---:|---:|---|
| BF16 | 480p_33f_tp_m3 | 未取得结果 | — | — | — | — | — | — |
| BF16 | 480p_33f_tp_m4_qk | 未取得结果 | — | — | — | — | — | — |
| BF16 | 480p_33f_tp_m4_c2 | 未取得结果 | — | — | — | — | — | — |
| BF16 | 480p_33f_tp_m4_c4 | 未取得结果 | — | — | — | — | — | — |
| INT8 | 480p_33f_tp_m3 | 未取得结果 | — | — | — | — | — | — |
| INT8 | 480p_33f_tp_m4_qk | 未取得结果 | — | — | — | — | — | — |
| INT8 | 480p_33f_tp_m4_c2 | 未取得结果 | — | — | — | — | — | — |
| INT8 | 480p_33f_tp_m4_c4 | 未取得结果 | — | — | — | — | — | — |

## 各 rank 显存（GiB）

| 尝试 | case | rank | 物理 GPU | resident | load peak | DiT peak | run peak |
|---|---|---:|---:|---:|---:|---:|---:|
未取得逐 rank 显存指标。

## 异常与退路

- pytest_tp_gpu：1 failed。两个 worker 均在导入时退出，`xfuser.core.distributed` 未导出测试引用的 `destroy_distributed_environment`。因此未取得 BF16 数值误差或 INT8 量化与有限值结果。完整 traceback 见 pytest_tp_gpu.log。
- TP 正确性门禁未通过，A14B 未加载

完整命令日志、PCIe 采样与产生的原始指标均随报告保存。
