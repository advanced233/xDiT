# A6000 M9 · Nsight Systems GPU 时间线

基线 `2f601d8aa7339a127871dd275756fc91aa44a4e9`，时间窗 2026-11-28T22:09:42.023295+08:00 至 2026-11-28T22:54:14.004132+08:00。
NVIDIA Nsight Systems version 2025.3.2.474-253236389321v0。`perf_event_paranoid=4`。采集 CUDA 与 NVTX，CPU 采样和上下文切换均关闭。
双卡启用 `NCCL_P2P_LEVEL=PHB`，使用本地离线权重。每次启动前复查空卡，GPU 2 排除。原始 .nsys-rep、.sqlite 均留在本机私有临时目录。

## 采集任务

| 尝试 | 模式 | 物理 GPU（NUMA） | 采样 PCIe 状态 | 状态 | 总耗时 s |
|---|---|---|---|---|---:|
| tp2_bf16 | repeat | [6, 7] (1) | 6: Gen1 x16, Gen4 x16; 7: Gen1 x16, Gen4 x16 | COMPLETED | 869.810 |
| tp2_int8 | repeat | [6, 7] (1) | 6: Gen1 x16, Gen4 x16; 7: Gen1 x16, Gen4 x16 | COMPLETED | 956.430 |
| int8_cfg2 | stop | [6, 7] (1) | 6: Gen1 x16, Gen4 x16; 7: Gen1 x16, Gen4 x16 | COMPLETED | 793.560 |

## 4 步 benchmark

| Profile | case | 尝试 | transformer ms/步 | transformer_2 ms/步 | DiT ms | pipeline s | 外来进程 |
|---|---|---|---:|---:|---:|---:|---|
| tp2_bf16 | 480p_33f_prof_tp_m3 | tp2_bf16 | 6528.830 | 6533.928 | 26123.702 | 29.296 | 无 |
| tp2_bf16 | 480p_33f_prof_tp_m4_c4 | tp2_bf16 | 6415.426 | 6411.577 | 25658.890 | 28.850 | 无 |
| tp2_int8 | 480p_33f_prof_tp_m3 | tp2_int8 | 5720.505 | 5721.752 | 22884.337 | 26.046 | 无 |
| tp2_int8 | 480p_33f_prof_tp_m4_c4 | tp2_int8 | 5498.064 | 5497.716 | 21983.081 | 25.163 | 无 |
| tp2_int8 | 480p_33f_prof_tp_m4_c4_nomerge | tp2_int8 | 5490.433 | 5492.903 | 21963.648 | 25.142 | 无 |
| int8_cfg2 | 480p_33f_prof_baseline | int8_cfg2 | 3647.217 | 3650.543 | 14589.313 | 17.667 | 无 |

## CUDA 与 NVTX 拆解

| Trace | CUDA kernel 数 | case | NVTX 关联 GPU device |
|---|---:|---|---|
| tp2_bf16.1 | 38616 | 480p_33f_prof_tp_m3 | 480p_33f_prof_tp_m3: 0, 1 |
| tp2_bf16.2 | 48856 | 480p_33f_prof_tp_m4_c4 | 480p_33f_prof_tp_m4_c4: 0, 1 |
| tp2_int8.1 | 43736 | 480p_33f_prof_tp_m3 | 480p_33f_prof_tp_m3: 0, 1 |
| tp2_int8.2 | 66136 | 480p_33f_prof_tp_m4_c4 | 480p_33f_prof_tp_m4_c4: 0, 1 |
| tp2_int8.3 | 67416 | 480p_33f_prof_tp_m4_c4_nomerge | 480p_33f_prof_tp_m4_c4_nomerge: 0, 1 |
| int8_cfg2 | 24254 | 480p_33f_prof_baseline | 480p_33f_prof_baseline: 0, 1 |

完整拆解见 [nsys_breakdown.md](nsys_breakdown.md)。下表为每次 DiT forward 的中位数，单位 ms。每个 profile、case、expert、device 使用覆盖调用数最多的 trace；相同调用数优先保留首个 trace。

| Profile | case | Expert | Device | Calls | GPU wall | Compute union | Comm union | overlap_ms | comm_exposed_ms | Quant / wall |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| int8_cfg2 | 480p_33f_prof_baseline | transformer | 0 | 3 | 3595.214 | 3594.293 | 0.000 | 0.000 | 0.000 | 11.5% |
| int8_cfg2 | 480p_33f_prof_baseline | transformer | 1 | 3 | 3639.560 | 3638.616 | 0.000 | 0.000 | 0.000 | 11.4% |
| int8_cfg2 | 480p_33f_prof_baseline | transformer_2 | 0 | 1 | 3590.505 | 3589.596 | 0.000 | 0.000 | 0.000 | 11.6% |
| int8_cfg2 | 480p_33f_prof_baseline | transformer_2 | 1 | 1 | 3643.733 | 3642.790 | 0.000 | 0.000 | 0.000 | 11.4% |
| tp2_bf16 | 480p_33f_prof_tp_m3 | transformer | 0 | 6 | 3264.381 | 2126.991 | 1194.251 | 64.935 | 1135.344 | 0.0% |
| tp2_bf16 | 480p_33f_prof_tp_m3 | transformer | 1 | 6 | 3264.546 | 2160.230 | 1156.962 | 53.749 | 1101.890 | 0.0% |
| tp2_bf16 | 480p_33f_prof_tp_m3 | transformer_2 | 0 | 2 | 3266.481 | 2129.026 | 1201.404 | 66.555 | 1134.849 | 0.0% |
| tp2_bf16 | 480p_33f_prof_tp_m3 | transformer_2 | 1 | 2 | 3266.875 | 2162.245 | 1156.948 | 55.022 | 1101.926 | 0.0% |
| tp2_bf16 | 480p_33f_prof_tp_m4_c4 | transformer | 0 | 6 | 3207.613 | 2342.825 | 1281.449 | 420.926 | 860.069 | 0.0% |
| tp2_bf16 | 480p_33f_prof_tp_m4_c4 | transformer | 1 | 6 | 3208.431 | 2381.905 | 1233.220 | 409.353 | 823.638 | 0.0% |
| tp2_bf16 | 480p_33f_prof_tp_m4_c4 | transformer_2 | 0 | 2 | 3205.447 | 2353.317 | 1276.774 | 427.584 | 849.190 | 0.0% |
| tp2_bf16 | 480p_33f_prof_tp_m4_c4 | transformer_2 | 1 | 2 | 3205.715 | 2385.761 | 1225.759 | 408.902 | 816.857 | 0.0% |
| tp2_int8 | 480p_33f_prof_tp_m3 | transformer | 0 | 6 | 2859.744 | 1675.155 | 1219.360 | 34.495 | 1182.454 | 6.8% |
| tp2_int8 | 480p_33f_prof_tp_m3 | transformer | 1 | 6 | 2860.525 | 1682.134 | 1208.902 | 32.699 | 1175.487 | 6.8% |
| tp2_int8 | 480p_33f_prof_tp_m3 | transformer_2 | 0 | 2 | 2860.544 | 1667.390 | 1219.016 | 28.551 | 1190.465 | 6.8% |
| tp2_int8 | 480p_33f_prof_tp_m3 | transformer_2 | 1 | 2 | 2860.823 | 1685.045 | 1205.895 | 33.027 | 1172.867 | 6.8% |
| tp2_int8 | 480p_33f_prof_tp_m4_c4 | transformer | 0 | 6 | 2748.822 | 1856.514 | 1294.801 | 403.293 | 888.365 | 7.6% |
| tp2_int8 | 480p_33f_prof_tp_m4_c4 | transformer | 1 | 6 | 2747.655 | 1883.379 | 1265.406 | 404.534 | 859.273 | 7.7% |
| tp2_int8 | 480p_33f_prof_tp_m4_c4 | transformer_2 | 0 | 2 | 2748.608 | 1857.380 | 1293.982 | 405.771 | 888.210 | 7.7% |
| tp2_int8 | 480p_33f_prof_tp_m4_c4 | transformer_2 | 1 | 2 | 2748.809 | 1881.232 | 1269.032 | 404.632 | 864.400 | 7.6% |
| tp2_int8 | 480p_33f_prof_tp_m4_c4_nomerge | transformer | 0 | 6 | 2745.003 | 1885.661 | 1269.247 | 412.436 | 855.115 | 7.7% |
| tp2_int8 | 480p_33f_prof_tp_m4_c4_nomerge | transformer | 1 | 6 | 2745.272 | 1909.570 | 1241.878 | 411.625 | 832.021 | 7.7% |
| tp2_int8 | 480p_33f_prof_tp_m4_c4_nomerge | transformer_2 | 0 | 2 | 2746.224 | 1884.892 | 1264.103 | 406.106 | 857.997 | 7.6% |
| tp2_int8 | 480p_33f_prof_tp_m4_c4_nomerge | transformer_2 | 1 | 2 | 2746.403 | 1911.532 | 1246.858 | 415.450 | 831.408 | 7.7% |

下表为同一 profile、expert 和 device 的差值（后一配置减前一配置，ms/forward）。

| Profile | 对比 | Expert | Device | Δ GPU wall | Δ overlap | Δ exposed comm |
|---|---|---|---|---:|---:|---:|
| tp2_bf16 | m3 → m4_c4 | transformer | 0 | -56.768 | 355.991 | -275.275 |
| tp2_bf16 | m3 → m4_c4 | transformer | 1 | -56.115 | 355.604 | -278.252 |
| tp2_bf16 | m3 → m4_c4 | transformer_2 | 0 | -61.033 | 361.029 | -285.659 |
| tp2_bf16 | m3 → m4_c4 | transformer_2 | 1 | -61.160 | 353.880 | -285.069 |
| tp2_int8 | m3 → m4_c4 | transformer | 0 | -110.922 | 368.798 | -294.089 |
| tp2_int8 | m3 → m4_c4 | transformer | 1 | -112.869 | 371.834 | -316.214 |
| tp2_int8 | m3 → m4_c4 | transformer_2 | 0 | -111.936 | 377.221 | -302.255 |
| tp2_int8 | m3 → m4_c4 | transformer_2 | 1 | -112.014 | 371.604 | -308.467 |
| tp2_int8 | m4_c4 → m4_c4_nomerge | transformer | 0 | -3.819 | 9.143 | -33.250 |
| tp2_int8 | m4_c4 → m4_c4_nomerge | transformer | 1 | -2.383 | 7.091 | -27.252 |
| tp2_int8 | m4_c4 → m4_c4_nomerge | transformer_2 | 0 | -2.383 | 0.335 | -30.213 |
| tp2_int8 | m4_c4 → m4_c4_nomerge | transformer_2 | 1 | -2.406 | 10.818 | -32.992 |

## 异常与退路

- tp2_bf16 日志共 4 条相关告警或错误，首条：W1128 22:09:51.643000 2667073 site-packages/torch/utils/_pytree.py:630] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.。
- tp2_int8 日志共 4 条相关告警或错误，首条：W1128 22:24:32.108000 2699799 site-packages/torch/utils/_pytree.py:630] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.。
- int8_cfg2 日志共 4 条相关告警或错误，首条：W1128 22:40:45.111000 2765920 site-packages/torch/utils/_pytree.py:630] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.。
