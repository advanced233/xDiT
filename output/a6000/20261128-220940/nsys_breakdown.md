# M9 Nsight Systems Kernel & Overlap Breakdown

单位均为单次 DiT forward call 的中位数（ms）；CFG 串行（TP2）下单步耗时 = 2 × call，CFG 并行（CFG2）下单步耗时 = 1 × call。

## 1. 按 Case / Expert / GPU 拆解（ms / DiT call）

| Source | Case | Component | GPU | Calls | Wall | Busy | Idle | Compute | Comm | Overlap | Exposed Comm | Overlap % | GEMM BF16 | GEMM INT8 | Attn | Quant/Dequant | Elem/Norm | Other |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| int8_cfg2 | 480p_33f_prof_baseline | transformer | 0 | 3 | 3595.2 | 3594.3 | 0.9 | 3594.3 | 0.0 | 0.0 | 0.0 | 0.0% | 1.5 | 1398.0 | 1606.4 | 415.1 | 172.8 | 0.6 |
| int8_cfg2 | 480p_33f_prof_baseline | transformer | 1 | 3 | 3639.6 | 3638.6 | 0.9 | 3638.6 | 0.0 | 0.0 | 0.0 | 0.0% | 1.5 | 1417.7 | 1631.5 | 415.1 | 172.2 | 0.6 |
| int8_cfg2 | 480p_33f_prof_baseline | transformer_2 | 0 | 1 | 3590.5 | 3589.6 | 0.9 | 3589.6 | 0.0 | 0.0 | 0.0 | 0.0% | 1.5 | 1394.6 | 1604.9 | 415.3 | 172.8 | 0.6 |
| int8_cfg2 | 480p_33f_prof_baseline | transformer_2 | 1 | 1 | 3643.7 | 3642.8 | 0.9 | 3642.8 | 0.0 | 0.0 | 0.0 | 0.0% | 1.5 | 1419.3 | 1634.2 | 415.1 | 172.1 | 0.6 |
| tp2_bf16.1 | 480p_33f_prof_tp_m3 | transformer | 0 | 6 | 3264.4 | 3261.9 | 2.6 | 2127.0 | 1194.3 | 64.9 | 1135.3 | 5.4% | 1245.0 | 0.0 | 695.4 | 0.0 | 185.9 | 0.6 |
| tp2_bf16.1 | 480p_33f_prof_tp_m3 | transformer | 1 | 6 | 3264.5 | 3261.8 | 2.7 | 2160.2 | 1157.0 | 53.7 | 1101.9 | 4.6% | 1265.4 | 0.0 | 707.6 | 0.0 | 186.1 | 0.6 |
| tp2_bf16.1 | 480p_33f_prof_tp_m3 | transformer_2 | 0 | 2 | 3266.5 | 3263.9 | 2.6 | 2129.0 | 1201.4 | 66.6 | 1134.8 | 5.5% | 1246.4 | 0.0 | 695.9 | 0.0 | 186.2 | 0.6 |
| tp2_bf16.1 | 480p_33f_prof_tp_m3 | transformer_2 | 1 | 2 | 3266.9 | 3264.2 | 2.7 | 2162.2 | 1156.9 | 55.0 | 1101.9 | 4.8% | 1267.2 | 0.0 | 708.4 | 0.0 | 186.1 | 0.6 |
| tp2_bf16.2 | 480p_33f_prof_tp_m4_c4 | transformer | 0 | 6 | 3207.6 | 3204.7 | 2.9 | 2342.8 | 1281.4 | 420.9 | 860.1 | 32.9% | 1436.0 | 0.0 | 702.5 | 0.0 | 203.8 | 0.6 |
| tp2_bf16.2 | 480p_33f_prof_tp_m4_c4 | transformer | 1 | 6 | 3208.4 | 3205.4 | 3.0 | 2381.9 | 1233.2 | 409.4 | 823.6 | 33.3% | 1459.9 | 0.0 | 714.8 | 0.0 | 203.7 | 0.6 |
| tp2_bf16.2 | 480p_33f_prof_tp_m4_c4 | transformer_2 | 0 | 2 | 3205.4 | 3202.5 | 2.9 | 2353.3 | 1276.8 | 427.6 | 849.2 | 33.5% | 1439.6 | 0.0 | 708.8 | 0.0 | 204.3 | 0.6 |
| tp2_bf16.2 | 480p_33f_prof_tp_m4_c4 | transformer_2 | 1 | 2 | 3205.7 | 3202.6 | 3.1 | 2385.8 | 1225.8 | 408.9 | 816.9 | 33.4% | 1462.7 | 0.0 | 718.8 | 0.0 | 203.7 | 0.6 |
| tp2_int8.1 | 480p_33f_prof_tp_m3 | transformer | 0 | 6 | 2859.7 | 2856.9 | 2.8 | 1675.2 | 1219.4 | 34.5 | 1182.5 | 2.8% | 1.4 | 696.7 | 692.8 | 195.1 | 88.2 | 0.6 |
| tp2_int8.1 | 480p_33f_prof_tp_m3 | transformer | 1 | 6 | 2860.5 | 2857.6 | 2.8 | 1682.1 | 1208.9 | 32.7 | 1175.5 | 2.7% | 1.4 | 699.6 | 696.8 | 195.4 | 88.2 | 0.6 |
| tp2_int8.1 | 480p_33f_prof_tp_m3 | transformer_2 | 0 | 2 | 2860.5 | 2857.9 | 2.7 | 1667.4 | 1219.0 | 28.6 | 1190.5 | 2.3% | 1.4 | 693.0 | 689.0 | 195.0 | 88.4 | 0.6 |
| tp2_int8.1 | 480p_33f_prof_tp_m3 | transformer_2 | 1 | 2 | 2860.8 | 2857.9 | 2.9 | 1685.0 | 1205.9 | 33.0 | 1172.9 | 2.7% | 1.4 | 700.4 | 699.1 | 195.3 | 88.3 | 0.6 |
| tp2_int8.2 | 480p_33f_prof_tp_m4_c4 | transformer | 0 | 6 | 2748.8 | 2745.8 | 3.1 | 1856.5 | 1294.8 | 403.3 | 888.4 | 31.2% | 1.4 | 836.8 | 690.9 | 210.0 | 116.6 | 0.6 |
| tp2_int8.2 | 480p_33f_prof_tp_m4_c4 | transformer | 1 | 6 | 2747.7 | 2744.4 | 3.2 | 1883.4 | 1265.4 | 404.5 | 859.3 | 32.0% | 1.4 | 849.4 | 704.6 | 211.1 | 116.8 | 0.6 |
| tp2_int8.2 | 480p_33f_prof_tp_m4_c4 | transformer_2 | 0 | 2 | 2748.6 | 2745.6 | 3.0 | 1857.4 | 1294.0 | 405.8 | 888.2 | 31.4% | 1.4 | 837.2 | 691.1 | 210.6 | 116.5 | 0.6 |
| tp2_int8.2 | 480p_33f_prof_tp_m4_c4 | transformer_2 | 1 | 2 | 2748.8 | 2745.6 | 3.2 | 1881.2 | 1269.0 | 404.6 | 864.4 | 31.9% | 1.4 | 847.4 | 705.3 | 209.6 | 116.8 | 0.6 |
| tp2_int8.3 | 480p_33f_prof_tp_m4_c4_nomerge | transformer | 0 | 6 | 2745.0 | 2741.6 | 3.4 | 1885.7 | 1269.2 | 412.4 | 855.1 | 32.5% | 1.4 | 834.3 | 704.8 | 210.3 | 134.3 | 0.6 |
| tp2_int8.3 | 480p_33f_prof_tp_m4_c4_nomerge | transformer | 1 | 6 | 2745.3 | 2741.7 | 3.5 | 1909.6 | 1241.9 | 411.6 | 832.0 | 33.2% | 1.4 | 846.9 | 714.8 | 211.2 | 134.3 | 0.6 |
| tp2_int8.3 | 480p_33f_prof_tp_m4_c4_nomerge | transformer_2 | 0 | 2 | 2746.2 | 2742.9 | 3.3 | 1884.9 | 1264.1 | 406.1 | 858.0 | 32.1% | 1.4 | 833.9 | 705.0 | 209.7 | 134.3 | 0.6 |
| tp2_int8.3 | 480p_33f_prof_tp_m4_c4_nomerge | transformer_2 | 1 | 2 | 2746.4 | 2742.9 | 3.5 | 1911.5 | 1246.9 | 415.4 | 831.4 | 33.3% | 1.4 | 848.1 | 715.9 | 211.3 | 134.3 | 0.6 |

## 2. 各配置 Top-15 GPU Kernel（取 GPU 0 / 首卡 `transformer`）

### int8_cfg2 / 480p_33f_prof_baseline (`transformer`, GPU 0, 3 calls)

| # | Category | ms / call | Calls | Kernel |
|---:|---|---:|---:|---|
| 1 | attention | 1456.00 | 240 | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)32, (int)4,...` |
| 2 | gemm_int8 | 1383.13 | 960 | `void cutlass::Kernel2<cutlass_80_tensorop_i16832gemm_s8_256x128_64x3_tn_align16>(T1::Params)` |
| 3 | quant_dequant | 111.30 | 117 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_expand_maximum_minimum_mul_native_layer_norm_ne...` |
| 4 | quant_dequant | 106.15 | 120 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_expand_gelu_maximum_minimum_mul_neg_view_zeros_...` |
| 5 | norm_rope_act_elem | 103.44 | 120 | `triton_poi_fused__fused_rms_norm_cat_expand_mul_slice_split_with_sizes_unbind_view_5` |
| 6 | quant_dequant | 87.66 | 117 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_expand_maximum_minimum_mul_native_layer_norm_ne...` |
| 7 | attention | 81.91 | 240 | `triton_poi_fused__scaled_dot_product_flash_attention__to_copy_add_clamp_copy_div_expand_maximum_m...` |
| 8 | quant_dequant | 76.99 | 117 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_expand_maximum_minimum_mul_native_layer_norm_ne...` |
| 9 | norm_rope_act_elem | 67.51 | 240 | `triton_red_fused__fused_rms_norm__to_copy_add_clamp_div_expand_maximum_minimum_mul_neg_view_zeros...` |
| 10 | attention | 42.27 | 120 | `triton_red_fused__fused_rms_norm__scaled_dot_product_flash_attention__to_copy_add_clamp_div_expan...` |
| 11 | quant_dequant | 26.70 | 240 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_maximum_minimum_mul_neg_transpose_view_zeros_li...` |
| 12 | attention | 25.26 | 120 | `triton_poi_fused__scaled_dot_product_flash_attention__to_copy_add_clamp_copy_div_expand_maximum_m...` |
| 13 | gemm_int8 | 15.52 | 240 | `void cutlass::Kernel2<cutlass_80_tensorop_i16832gemm_s8_64x64_64x6_tn_align16>(T1::Params)` |
| 14 | quant_dequant | 2.33 | 3 | `triton_red_fused__to_copy_add_amax_amin_clamp_clone_convolution_div_expand_maximum_minimum_mul_na...` |
| 15 | quant_dequant | 1.99 | 3 | `triton_red_fused__to_copy_add_amax_amin_clamp_clone_convolution_div_expand_maximum_minimum_mul_na...` |

### tp2_bf16.1 / 480p_33f_prof_tp_m3 (`transformer`, GPU 0, 6 calls)

| # | Category | ms / call | Calls | Kernel |
|---:|---|---:|---:|---|
| 1 | gemm_bf16 | 1244.96 | 2412 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::P...` |
| 2 | comm_nccl | 1130.85 | 720 | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 3 | attention | 687.15 | 480 | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)32, (int)4,...` |
| 4 | comm_nccl | 65.19 | 960 | `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 5 | norm_rope_act_elem | 43.98 | 240 | `triton_red_fused__to_copy_add_mul_native_layer_norm_split_view_7` |
| 6 | norm_rope_act_elem | 39.30 | 240 | `triton_red_fused__to_copy_add_mul_native_layer_norm_split_view_3` |
| 7 | norm_rope_act_elem | 25.27 | 240 | `triton_poi_fused__to_copy_add_mul_split_view_9` |
| 8 | norm_rope_act_elem | 22.82 | 240 | `triton_poi_fused_gelu_view_8` |
| 9 | norm_rope_act_elem | 18.48 | 240 | `triton_poi_fused__to_copy_add_copy_div_mul_rsqrt_slice_sub_unbind_view_2` |
| 10 | norm_rope_act_elem | 17.78 | 240 | `triton_red_fused__to_copy_add_mul_native_layer_norm_split_0` |
| 11 | norm_rope_act_elem | 12.27 | 720 | `triton_red_fused__to_copy_pow_sum_view_1` |
| 12 | attention | 8.50 | 240 | `triton_poi_fused__scaled_dot_product_flash_attention__to_copy_add_div_mul_rsqrt_transpose_view_5` |
| 13 | norm_rope_act_elem | 1.27 | 6 | `void at::native::<unnamed>::vectorized_layer_norm_kernel<float, float, (bool)0>(int, T2, const T1...` |
| 14 | norm_rope_act_elem | 1.18 | 12 | `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at:...` |
| 15 | norm_rope_act_elem | 0.84 | 12 | `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at:...` |

### tp2_bf16.2 / 480p_33f_prof_tp_m4_c4 (`transformer`, GPU 0, 6 calls)

| # | Category | ms / call | Calls | Kernel |
|---:|---|---:|---:|---|
| 1 | comm_nccl | 1216.88 | 2880 | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 2 | gemm_bf16 | 1112.84 | 2652 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::P...` |
| 3 | attention | 702.76 | 480 | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)32, (int)4,...` |
| 4 | gemm_bf16 | 322.60 | 1920 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_relu_f2f_stages_32x3_tn` |
| 5 | norm_rope_act_elem | 65.15 | 240 | `triton_red_fused__to_copy_add_cat_mul_native_layer_norm_split_view_5` |
| 6 | norm_rope_act_elem | 52.30 | 240 | `triton_red_fused__to_copy_add_cat_mul_native_layer_norm_split_view_8` |
| 7 | comm_nccl | 38.99 | 480 | `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 8 | norm_rope_act_elem | 25.40 | 240 | `triton_poi_fused__to_copy_add_cat_mul_split_view_10` |
| 9 | norm_rope_act_elem | 22.83 | 240 | `triton_poi_fused_gelu_view_9` |
| 10 | comm_nccl | 18.50 | 240 | `triton_poi_fused__to_copy_add_all_reduce_copy_div_mul_rsqrt_slice_sub_unbind_view_3` |
| 11 | norm_rope_act_elem | 17.81 | 240 | `triton_red_fused__to_copy_add_mul_native_layer_norm_split_0` |
| 12 | comm_nccl | 8.51 | 240 | `triton_poi_fused__scaled_dot_product_flash_attention__to_copy_add_all_reduce_div_mul_rsqrt_slice_...` |
| 13 | norm_rope_act_elem | 8.19 | 480 | `triton_red_fused__to_copy_pow_sum_view_1` |
| 14 | norm_rope_act_elem | 4.09 | 240 | `triton_red_fused__to_copy_pow_sum_view_2` |
| 15 | norm_rope_act_elem | 2.15 | 240 | `triton_red_fused__to_copy_pow_sum_view_4` |

### tp2_int8.1 / 480p_33f_prof_tp_m3 (`transformer`, GPU 0, 6 calls)

| # | Category | ms / call | Calls | Kernel |
|---:|---|---:|---:|---|
| 1 | comm_nccl | 1107.41 | 720 | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 2 | gemm_int8 | 687.81 | 1920 | `void cutlass::Kernel2<cutlass_80_tensorop_i16832gemm_s8_256x128_64x3_tn_align16>(T1::Params)` |
| 3 | attention | 670.19 | 480 | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)32, (int)4,...` |
| 4 | comm_nccl | 76.01 | 720 | `triton_poi_fused__to_copy_add_all_reduce_clamp_div_expand_maximum_minimum_mul_neg_view_zeros_like_5` |
| 5 | quant_dequant | 51.74 | 240 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_expand_gelu_maximum_minimum_mul_neg_view_zeros_...` |
| 6 | quant_dequant | 48.87 | 240 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_maximum_minimum_mul_native_layer_norm_neg_split...` |
| 7 | quant_dequant | 44.24 | 240 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_maximum_minimum_mul_native_layer_norm_neg_split...` |
| 8 | norm_rope_act_elem | 38.06 | 720 | `triton_red_fused__to_copy_add_clamp_div_expand_maximum_minimum_mul_neg_pow_sum_view_zeros_like_1` |
| 9 | quant_dequant | 36.75 | 240 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_maximum_minimum_mul_native_layer_norm_neg_split...` |
| 10 | comm_nccl | 35.76 | 960 | `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 11 | norm_rope_act_elem | 25.29 | 240 | `triton_poi_fused__to_copy_add_mul_split_14` |
| 12 | norm_rope_act_elem | 18.57 | 240 | `triton_poi_fused__to_copy_add_copy_div_mul_rsqrt_slice_sub_unbind_view_3` |
| 13 | quant_dequant | 12.81 | 480 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_maximum_minimum_mul_neg_transpose_view_zeros_li...` |
| 14 | attention | 12.64 | 240 | `triton_poi_fused__scaled_dot_product_flash_attention__to_copy_add_clamp_div_expand_maximum_minimu...` |
| 15 | attention | 8.48 | 240 | `triton_poi_fused__scaled_dot_product_flash_attention__to_copy_add_clamp_div_expand_maximum_minimu...` |

### tp2_int8.2 / 480p_33f_prof_tp_m4_c4 (`transformer`, GPU 0, 6 calls)

| # | Category | ms / call | Calls | Kernel |
|---:|---|---:|---:|---|
| 1 | comm_nccl | 1225.99 | 2880 | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 2 | gemm_int8 | 821.86 | 4080 | `void cutlass::Kernel2<cutlass_80_tensorop_i16832gemm_s8_256x128_64x3_tn_align16>(T1::Params)` |
| 3 | attention | 678.06 | 480 | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)32, (int)4,...` |
| 4 | comm_nccl | 83.84 | 2880 | `triton_poi_fused__to_copy_add_all_reduce_clamp_div_expand_maximum_minimum_mul_neg_view_zeros_like_6` |
| 5 | quant_dequant | 59.55 | 240 | `triton_red_fused__to_copy_add_amax_amin_cat_clamp_div_maximum_minimum_mul_native_layer_norm_neg_s...` |
| 6 | quant_dequant | 56.87 | 240 | `triton_red_fused__to_copy_add_amax_amin_cat_clamp_div_maximum_minimum_mul_native_layer_norm_neg_s...` |
| 7 | norm_rope_act_elem | 45.86 | 240 | `triton_poi_fused__to_copy_add_clamp_div_expand_gelu_maximum_minimum_mul_neg_view_zeros_like_17` |
| 8 | quant_dequant | 36.80 | 240 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_maximum_minimum_mul_native_layer_norm_neg_split...` |
| 9 | norm_rope_act_elem | 25.38 | 240 | `triton_poi_fused__to_copy_add_cat_mul_split_22` |
| 10 | norm_rope_act_elem | 25.37 | 480 | `triton_red_fused__to_copy_add_clamp_div_expand_maximum_minimum_mul_neg_pow_sum_view_zeros_like_1` |
| 11 | comm_nccl | 20.81 | 480 | `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 12 | comm_nccl | 18.59 | 240 | `triton_poi_fused__to_copy_add_all_reduce_copy_div_mul_rsqrt_slice_sub_unbind_view_4` |
| 13 | gemm_int8 | 14.73 | 480 | `void cutlass::Kernel2<cutlass_80_tensorop_i16832gemm_s8_64x64_64x6_tn_align16>(T1::Params)` |
| 14 | attention | 12.69 | 240 | `triton_poi_fused__scaled_dot_product_flash_attention__to_copy_add_clamp_div_expand_maximum_minimu...` |
| 15 | norm_rope_act_elem | 12.68 | 240 | `triton_red_fused__to_copy_add_clamp_div_expand_maximum_minimum_mul_neg_pow_sum_view_zeros_like_2` |

### tp2_int8.3 / 480p_33f_prof_tp_m4_c4_nomerge (`transformer`, GPU 0, 6 calls)

| # | Category | ms / call | Calls | Kernel |
|---:|---|---:|---:|---|
| 1 | comm_nccl | 1212.13 | 2880 | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 2 | gemm_int8 | 826.39 | 4080 | `void cutlass::Kernel2<cutlass_80_tensorop_i16832gemm_s8_256x128_64x3_tn_align16>(T1::Params)` |
| 3 | attention | 682.82 | 480 | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)32, (int)4,...` |
| 4 | comm_nccl | 87.00 | 2880 | `triton_poi_fused__to_copy_add_all_reduce_clamp_div_expand_maximum_minimum_mul_neg_view_zeros_like_5` |
| 5 | quant_dequant | 59.58 | 240 | `triton_red_fused__to_copy_add_amax_amin_cat_clamp_div_maximum_minimum_mul_native_layer_norm_neg_s...` |
| 6 | quant_dequant | 56.89 | 240 | `triton_red_fused__to_copy_add_amax_amin_cat_clamp_div_maximum_minimum_mul_native_layer_norm_neg_s...` |
| 7 | norm_rope_act_elem | 45.87 | 240 | `triton_poi_fused__to_copy_add_clamp_div_expand_gelu_maximum_minimum_mul_neg_view_zeros_like_16` |
| 8 | norm_rope_act_elem | 38.08 | 720 | `triton_red_fused__to_copy_add_clamp_div_expand_maximum_minimum_mul_neg_pow_sum_view_zeros_like_1` |
| 9 | comm_nccl | 37.29 | 960 | `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` |
| 10 | quant_dequant | 36.79 | 240 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_maximum_minimum_mul_native_layer_norm_neg_split...` |
| 11 | norm_rope_act_elem | 25.39 | 240 | `triton_poi_fused__to_copy_add_cat_mul_split_21` |
| 12 | norm_rope_act_elem | 18.59 | 240 | `triton_poi_fused__to_copy_add_copy_div_mul_rsqrt_slice_sub_unbind_view_3` |
| 13 | attention | 12.64 | 240 | `triton_poi_fused__scaled_dot_product_flash_attention__to_copy_add_clamp_div_expand_maximum_minimu...` |
| 14 | quant_dequant | 9.20 | 240 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_gelu_maximum_minimum_mul_neg_split_zeros_like_19` |
| 15 | quant_dequant | 9.18 | 240 | `triton_red_fused__to_copy_add_amax_amin_clamp_div_gelu_maximum_minimum_mul_neg_split_zeros_like_20` |

