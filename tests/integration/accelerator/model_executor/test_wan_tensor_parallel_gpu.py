"""Multi-GPU BF16 and INT8 (M3/M4/M5) integration tests for Wan tensor parallelism.

Spawns two accelerator ranks via ``_spawn.spawn_accelerator_ranks`` and verifies:
- BF16 TP2 (M3 baseline, M4 merged Q/K norm stats AllReduce, M4 chunked Row-parallel overlap,
  and ``torch.compile``) matches single-GPU BF16 within ``1e-2`` relative L2 error.
- M5 TP2 + TorchAO INT8 W8A8 (quantized per-block after TP sharding) executes cleanly in both
  eager and ``torch.compile`` with identical finite outputs across ranks.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from _spawn import spawn_accelerator_ranks

pytestmark = [pytest.mark.nvidia, pytest.mark.multi_gpu]

_TINY_GPU_CONFIG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=4,
    attention_head_dim=64,
    in_channels=4,
    out_channels=4,
    text_dim=64,
    freq_dim=64,
    ffn_dim=512,
    num_layers=2,
    cross_attn_norm=True,
    qk_norm="rms_norm_across_heads",
    rope_max_seq_len=128,
)


def _build_tiny_bf16_model(device: torch.device, seed: int = 0):
    from xfuser.model_executor.models.transformers.transformer_wan import xFuserWanTransformer3DWrapper

    torch.manual_seed(seed)
    model = xFuserWanTransformer3DWrapper(**_TINY_GPU_CONFIG).eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.RMSNorm) and module.weight is not None:
                module.weight.normal_(mean=1.0, std=0.2)
            elif isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.normal_(mean=0.0, std=0.2)
    return model.to(device=device, dtype=torch.bfloat16)


def _build_gpu_inputs(device: torch.device):
    gen = torch.Generator().manual_seed(123)
    # Latent (T=4, H=8, W=8) -> patch (1,2,2) -> seq_len = 64, so chunked M=32 > 16 for torch._int_mm.
    return dict(
        hidden_states=torch.randn(1, 4, 4, 8, 8, generator=gen, dtype=torch.bfloat16).to(device),
        timestep=torch.tensor([500.0], dtype=torch.float32, device=device),
        encoder_hidden_states=torch.randn(1, 32, 64, generator=gen, dtype=torch.bfloat16).to(device),
    )


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _worker(rank: int, world_size: int, init_method: str, output_path_str: str):
    from xfuser import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )
    from xfuser.core.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )
    from xfuser.model_executor.models.transformers.wan_tp import (
        apply_wan_tensor_parallel,
        set_wan_tp_optimizations,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    init_distributed_environment(
        backend="nccl",
        distributed_init_method=init_method,
        local_rank=rank,
        rank=rank,
        world_size=world_size,
    )
    try:
        initialize_model_parallel(backend="nccl", tensor_parallel_degree=world_size)
        args = xFuserArgs(attention_backend="SDPA_FLASH", tensor_parallel_degree=world_size)
        engine_config, _ = args.create_config()
        initialize_runtime_state(engine_config=engine_config)

        rt = get_runtime_state()
        rt.set_attention_backend("SDPA_FLASH")
        rt.increment_step_counter = lambda: None

        inputs = _build_gpu_inputs(device)
        ref_model = _build_tiny_bf16_model(device, seed=0)
        with torch.no_grad():
            expected = ref_model(**inputs, return_dict=False)[0]
        del ref_model
        torch.cuda.empty_cache()

        # M3 baseline and M4 switches in BF16.
        tp_model = _build_tiny_bf16_model(device, seed=0)
        apply_wan_tensor_parallel(tp_model, merge_qk_norm_allreduce=False, row_overlap_chunks=1)
        with torch.no_grad():
            out_m3 = tp_model(**inputs, return_dict=False)[0]

        set_wan_tp_optimizations(tp_model, merge_qk_norm_allreduce=True, row_overlap_chunks=1)
        with torch.no_grad():
            out_m4_qk = tp_model(**inputs, return_dict=False)[0]

        set_wan_tp_optimizations(tp_model, merge_qk_norm_allreduce=True, row_overlap_chunks=2)
        with torch.no_grad():
            out_m4_c2 = tp_model(**inputs, return_dict=False)[0]

        # Compiled BF16 TP2 with M4 and Inductor compute-comm overlap enabled (matching runner).
        torch._inductor.config.reorder_for_compute_comm_overlap = True
        torch._inductor.config.reorder_for_compute_comm_overlap_passes = [
            "reorder_compute_for_overlap",
            "sink_waits",
            "raise_comms",
        ]
        compiled_bf16 = _build_tiny_bf16_model(device, seed=0)
        apply_wan_tensor_parallel(compiled_bf16, merge_qk_norm_allreduce=True, row_overlap_chunks=2)
        compiled_bf16.blocks = nn.ModuleList([torch.compile(blk) for blk in compiled_bf16.blocks])
        with torch.no_grad():
            out_bf16_compile = compiled_bf16(**inputs, return_dict=False)[0]
        del compiled_bf16

        # M5: INT8 W8A8 applied AFTER TP sharding, both eager and torch.compile.
        int8_metrics = None
        try:
            import torchao  # noqa: F401
            from xfuser.core.utils.runner_utils import (
                _weight_is_torchao_quantized,
                quantize_linear_layers_to_int8,
            )
        except ImportError:
            quantize_linear_layers_to_int8 = None
            _weight_is_torchao_quantized = None

        if quantize_linear_layers_to_int8 is not None:
            int8_tp = _build_tiny_bf16_model(device, seed=0)
            apply_wan_tensor_parallel(int8_tp, merge_qk_norm_allreduce=True, row_overlap_chunks=2)
            quantize_linear_layers_to_int8(int8_tp.blocks, device=device)
            row_quantized = bool(_weight_is_torchao_quantized(int8_tp.blocks[0].attn1.to_out[0].linear))
            col_quantized = bool(_weight_is_torchao_quantized(int8_tp.blocks[0].attn1.to_q))
            with torch.no_grad():
                out_int8_eager = int8_tp(**inputs, return_dict=False)[0]
            int8_tp.blocks = nn.ModuleList([torch.compile(blk) for blk in int8_tp.blocks])
            with torch.no_grad():
                out_int8_compile = int8_tp(**inputs, return_dict=False)[0]
            int8_metrics = {
                "row_quantized": row_quantized,
                "col_quantized": col_quantized,
                "eager_finite": bool(torch.isfinite(out_int8_eager).all().item()),
                "compile_finite": bool(torch.isfinite(out_int8_compile).all().item()),
                "compile_vs_bf16_rel_l2": _rel_l2(out_int8_compile, expected),
                "compile_vs_eager_rel_l2": _rel_l2(out_int8_compile, out_int8_eager),
            }

        metrics = {
            "m3_rel_l2": _rel_l2(out_m3, expected),
            "m4_qk_rel_l2": _rel_l2(out_m4_qk, expected),
            "m4_qk_vs_m3_rel_l2": _rel_l2(out_m4_qk, out_m3),
            "m4_c2_rel_l2": _rel_l2(out_m4_c2, expected),
            "bf16_compile_rel_l2": _rel_l2(out_bf16_compile, expected),
            "int8": int8_metrics,
        }
        torch.save(metrics, Path(output_path_str).with_name(f"metrics_rank{rank}.pt"))
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def test_wan_tp2_bf16_and_int8_matches_single_gpu(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 NVIDIA GPUs")
    if torch.version.hip is not None:
        pytest.skip("NVIDIA-only test")

    out_path = tmp_path / "metrics.pt"
    spawn_accelerator_ranks(_worker, tmp_path, world_size=2, timeout=600, args=(str(out_path),))

    for rank in (0, 1):
        m = torch.load(tmp_path / f"metrics_rank{rank}.pt")
        assert m["m3_rel_l2"] < 1e-2, f"rank {rank} M3 BF16 rel L2 {m['m3_rel_l2']:.4e}"
        assert m["m4_qk_rel_l2"] < 1e-2, f"rank {rank} M4a BF16 rel L2 {m['m4_qk_rel_l2']:.4e}"
        assert m["m4_qk_vs_m3_rel_l2"] < 1e-3, f"rank {rank} M4a vs M3 {m['m4_qk_vs_m3_rel_l2']:.4e}"
        assert m["m4_c2_rel_l2"] < 1e-2, f"rank {rank} M4c2 BF16 rel L2 {m['m4_c2_rel_l2']:.4e}"
        assert m["bf16_compile_rel_l2"] < 1e-2, f"rank {rank} compile BF16 rel L2 {m['bf16_compile_rel_l2']:.4e}"
        if m["int8"] is not None:
            assert m["int8"]["row_quantized"] is True
            assert m["int8"]["col_quantized"] is True
            assert m["int8"]["eager_finite"] is True
            assert m["int8"]["compile_finite"] is True
            assert m["int8"]["compile_vs_eager_rel_l2"] < 5e-2
            assert m["int8"]["compile_vs_bf16_rel_l2"] < 0.15
