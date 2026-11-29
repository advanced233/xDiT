# A100 阶段 1 尾项报告

实验提交：`ebf0d24cfc22e53610fc58beb571fc1960525d8d`；状态：`complete`。

## 环境与资源

```json
{
  "python": "3.10.22 | packaged by conda-forge | (main, Oct  6 2026, 23:02:24) [GCC 14.4.0]",
  "torch": "2.14.1+cu126",
  "cuda": "12.6",
  "hip": null,
  "packages": {
    "diffusers": "0.41.0",
    "transformers": "5.20.2",
    "torchao": "0.18.0+cu126",
    "sageattention": "2.2.0",
    "lpips": "0.1.4"
  },
  "vbench_environment_packages": {
    "numpy": "1.26.4",
    "torch": "2.6.0",
    "vbench": "0.1.5",
    "torchvision": "0.21.0",
    "pyiqa": "0.1.10"
  }
}
```

| 任务 | 物理 GPU | 型号 | 启动前温度 °C | 随机端口 | 退出码 |
|---|---|---|---|---|---|
| vbench_motion_bf16 | 1.0000 | NVIDIA A100 80GB PCIe | 39.0000 | 29935.0000 | 0.0000 |
| vbench_motion_int8_both | 1.0000 | NVIDIA A100 80GB PCIe | 39.0000 | 29929.0000 | 0.0000 |
| vbench_motion_int8_high | 1.0000 | NVIDIA A100 80GB PCIe | 40.0000 | 30194.0000 | 0.0000 |
| vbench_motion_int8_low | 1.0000 | NVIDIA A100 80GB PCIe | 41.0000 | 30287.0000 | 0.0000 |
| int8_sage_compile_speed | 1.0000 | NVIDIA A100 80GB PCIe | 41.0000 | 29873.0000 | 0.0000 |
| int8_sage_compile_quality | 1.0000 | NVIDIA A100 80GB PCIe | 67.0000 | 30389.0000 | 0.0000 |
| compare_int8_sage_vs_bf16 | 1.0000 | NVIDIA A100 80GB PCIe | 74.0000 | 29807.0000 | 0.0000 |
| vbench_int8_sage_imaging_quality | 1.0000 | NVIDIA A100 80GB PCIe | 39.0000 | 30267.0000 | 0.0000 |
| vbench_int8_sage_motion_smoothness | 1.0000 | NVIDIA A100 80GB PCIe | 40.0000 | 30135.0000 | 0.0000 |

每次启动前检查无计算进程、显存低于 1 GiB，并额外要求利用率为 0。任务 2A 与诊断退路要求温度严格低于 65°C；图形进程不视为计算占用。
基线与本轮 bench 记录中有外来计算进程的运行数：0。原始前置查询与完整执行日志在 logs。VBench 不提供逐帧外来进程监控，启动空闲检查不能证明运行全过程独占。

## VBench 与同 seed 偏离度

| 组别 | imaging_quality | motion_smoothness | LPIPS | PSNR dB | SSIM |
|---|---|---|---|---|---|
| bf16 | 0.6181 | 0.9839 | reference | reference | reference |
| int8_both | 0.6165 | 0.9827 | 0.1900 | 21.6351 | 0.7392 |
| int8_high | 0.6182 | 0.9827 | 0.1902 | 21.6065 | 0.7411 |
| int8_low | 0.6173 | 0.9839 | 0.0295 | 33.0910 | 0.9391 |
| int8_sage_compile | 0.6180 | 0.9832 | 0.2088 | 20.3634 | 0.7254 |

已有四组 imaging_quality 和三组偏离度复用历史结果，来源副本在 baseline；motion_smoothness 是本轮补测。BF16 是参考，不将其视为重复生成的确定性测试。N/A 表示缺失或失败，绝非零分。SAGE 画质组使用 compile，历史 BF16 参考使用 eager，偏离还包含执行路径的舍入差异。

## A100 单步速度与显存

| 组别 | case | 高噪声中位 ms | 高噪声最小 ms | 低噪声中位 ms | 低噪声最小 ms | 常驻 GiB | 运行峰值 GiB | 高噪声加速比 | 低噪声加速比 |
|---|---|---|---|---|---|---|---|---|---|
| bf16_compile | 480p_33f_speed | 5337.3572 | 5297.2012 | 5382.9468 | 5365.1865 | 64.3333 | 68.6245 | 1.0000 | 1.0000 |
| bf16_compile | 480p_81f | 20193.8936 | 18185.6953 | 25282.6621 | 24749.0361 | 64.3333 | 68.7658 | 1.0000 | 1.0000 |
| int8_compile | 480p_33f_speed | 4564.7983 | 4532.1819 | 4603.0991 | 4596.6091 | 38.0339 | 42.3331 | 1.1692 | 1.1694 |
| int8_compile | 480p_81f | 16599.4170 | 16186.6392 | 20819.2939 | 19762.4775 | 38.0339 | 43.8679 | 1.2165 | 1.2144 |
| int8_sage_compile | 480p_33f_speed | 3975.8397 | 3958.6171 | 4024.5485 | 4014.5090 | 38.0342 | 42.3310 | 1.3424 | 1.3375 |
| int8_sage_compile | 480p_81f | 15443.7427 | 13854.2041 | 17040.2344 | 17029.3945 | 38.0342 | 43.1658 | 1.3076 | 1.4837 |

加速比 = 对应 BF16 compile 的单步中位数 / 本组单步中位数。最小单步取 runs.jsonl 的 step_ms_min；显存为 torch 分配器读数。81 帧初次形状编译可能影响首步与总时长，不把含编译的 pipeline 总时间当作稳态推理速度。两组基线来自历史 Phase 1，版本、温度和硬件状态见 baseline/env.json 与原始证据；不同提交和时段的比较不是严格控制变量实验。

## 告警、失败与退路

没有记录到任务失败。

环境告警及完整 traceback 保留在 logs。若 task 2A 失败，仅尝试一次 BF16 + SAGE eager 的 33 帧速度诊断，并跳过全部 2B；不修改源码。视频只留在本地工作目录，不提交。主机名、用户名、本地绝对路径及 GPU UUID 在发布前统一脱敏。
