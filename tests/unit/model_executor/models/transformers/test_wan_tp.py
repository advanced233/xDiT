"""Unit tests for Wan tensor parallel layers, sharding helpers, and placement order."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from xfuser.model_executor.models.transformers.transformer_wan import xFuserWanTransformer3DWrapper
from xfuser.model_executor.models.transformers.wan_tp import (
    TPRMSNorm,
    TPRowParallelLinear,
    apply_wan_tensor_parallel,
    set_wan_tp_optimizations,
    shard_wan_block_for_tp,
    tp_qk_rms_norm,
)


def _tiny_wan_transformer(seed: int = 0) -> xFuserWanTransformer3DWrapper:
    torch.manual_seed(seed)
    model = xFuserWanTransformer3DWrapper(
        patch_size=(1, 2, 2),
        num_attention_heads=4,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        text_dim=32,
        freq_dim=32,
        ffn_dim=96,
        num_layers=2,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        rope_max_seq_len=64,
    ).eval()
    # Give RMSNorms and output biases non-trivial random values so slicing and bias-once logic are exercised.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.RMSNorm) and module.weight is not None:
                module.weight.normal_(mean=1.0, std=0.2)
            elif isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.normal_(mean=0.0, std=0.2)
    return model


class _RecordingGroup:
    def __init__(self, world_size: int = 2):
        self.world_size = world_size
        self.device_group = None
        self.calls: list[tuple[int, ...]] = []

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        self.calls.append(tuple(tensor.shape))
        return tensor


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tp_rmsnorm_matches_pytorch_rmsnorm_bit_exact(dtype):
    torch.manual_seed(11)
    full_dim = 64
    x = torch.randn(2, 12, full_dim, dtype=dtype)
    ref_norm = nn.RMSNorm(full_dim, eps=1e-6, elementwise_affine=True).to(dtype)
    with torch.no_grad():
        ref_norm.weight.copy_(torch.randn(full_dim, dtype=dtype))

    expected = ref_norm(x)

    # Simulate 2-rank split manually: sum local squared norms across both halves.
    x0, x1 = x.chunk(2, dim=-1)
    w0, w1 = ref_norm.weight.chunk(2, dim=0)
    norm0 = TPRMSNorm(full_dim=full_dim, eps=1e-6, weight=w0)
    norm1 = TPRMSNorm(full_dim=full_dim, eps=1e-6, weight=w1)
    global_sq = norm0.local_sq_sum(x0) + norm1.local_sq_sum(x1)
    actual = torch.cat(
        [
            norm0.apply_with_global_sq_sum(x0, global_sq),
            norm1.apply_with_global_sq_sum(x1, global_sq),
        ],
        dim=-1,
    )
    if dtype == torch.bfloat16:
        assert torch.equal(actual, expected)
    else:
        assert torch.allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("len_q", "len_k"), [(16, 16), (16, 7)])
def test_tp_qk_rms_norm_merged_reduces_allreduce_count_and_matches_unmerged(len_q, len_k):
    torch.manual_seed(7)
    group_unmerged = _RecordingGroup(world_size=2)
    group_merged = _RecordingGroup(world_size=2)

    q = torch.randn(2, len_q, 32)
    k = torch.randn(2, len_k, 32)
    wq = torch.randn(32)
    wk = torch.randn(32)

    nq_u = TPRMSNorm(full_dim=64, eps=1e-6, weight=wq, tp_group=group_unmerged)
    nk_u = TPRMSNorm(full_dim=64, eps=1e-6, weight=wk, tp_group=group_unmerged)
    q_u, k_u = tp_qk_rms_norm(q, k, nq_u, nk_u, merge_allreduce=False)

    nq_m = TPRMSNorm(full_dim=64, eps=1e-6, weight=wq, tp_group=group_merged)
    nk_m = TPRMSNorm(full_dim=64, eps=1e-6, weight=wk, tp_group=group_merged)
    q_m, k_m = tp_qk_rms_norm(q, k, nq_m, nk_m, merge_allreduce=True)

    assert len(group_unmerged.calls) == 2
    assert len(group_merged.calls) == 1
    assert group_merged.calls[0] == (2, len_q + len_k, 1)
    assert torch.equal(q_u, q_m)
    assert torch.equal(k_u, k_m)


def test_apply_wan_tensor_parallel_shards_shapes_heads_biases_and_unfused_projections():
    ref = _tiny_wan_transformer(seed=3)
    ref_block0_attn1_bias = ref.blocks[0].attn1.to_out[0].bias.detach().clone()
    ref_block0_ffn_bias = ref.blocks[0].ffn.net[2].bias.detach().clone()

    # Fuse projections on rank 0 copy to verify sharding unfuses them cleanly.
    m0 = _tiny_wan_transformer(seed=3)
    m0.blocks[0].attn1.fuse_projections()
    assert m0.blocks[0].attn1.fused_projections is True

    m1 = _tiny_wan_transformer(seed=3)
    group = _RecordingGroup(world_size=2)

    apply_wan_tensor_parallel(
        m0, tp_rank=0, tp_size=2, tp_group=group, merge_qk_norm_allreduce=True, row_overlap_chunks=2
    )
    apply_wan_tensor_parallel(
        m1, tp_rank=1, tp_size=2, tp_group=group, merge_qk_norm_allreduce=True, row_overlap_chunks=2
    )

    for rank, model in ((0, m0), (1, m1)):
        for block in model.blocks:
            assert block.attn1.fused_projections is False
            assert block.attn1.heads == 2
            assert block.attn2.heads == 2
            assert block.attn1.inner_dim == 32
            assert block.attn1.head_perm.tolist() == [0, 1]
            assert block.attn1.to_q.weight.shape == (32, 64)
            assert block.attn1.to_k.weight.shape == (32, 64)
            assert block.attn1.to_v.weight.shape == (32, 64)
            assert isinstance(block.attn1.norm_q, TPRMSNorm)
            assert block.attn1.norm_q.full_dim == 64
            assert block.attn1.norm_q.weight.shape == (32,)
            assert isinstance(block.attn1.to_out[0], TPRowParallelLinear)
            assert block.attn1.to_out[0].linear.weight.shape == (64, 32)
            assert block.attn1.to_out[0].overlap_chunks == 2
            assert block.attn1.processor.tp_merge_qk_norm_allreduce is True
            assert block.attn2.processor.tp_merge_qk_norm_allreduce is True
            assert block.ffn.net[0].proj.weight.shape == (48, 64)
            assert isinstance(block.ffn.net[2], TPRowParallelLinear)
            assert block.ffn.net[2].linear.weight.shape == (64, 48)
            assert block.ffn.net[2].overlap_chunks == 2
            # Both ranks keep a bias parameter of identical shape for SPMD torch.compile; only rank 0 is non-zero.
            assert block.attn1.to_out[0].linear.bias is not None
            assert block.ffn.net[2].linear.bias is not None
            if rank == 1:
                assert torch.count_nonzero(block.attn1.to_out[0].linear.bias) == 0
                assert torch.count_nonzero(block.ffn.net[2].linear.bias) == 0

    assert torch.equal(m0.blocks[0].attn1.to_out[0].linear.bias, ref_block0_attn1_bias)
    assert torch.equal(m0.blocks[0].ffn.net[2].linear.bias, ref_block0_ffn_bias)

    # M4 toggle helper updates all blocks in-place and reports whether anything changed.
    assert set_wan_tp_optimizations(m0, merge_qk_norm_allreduce=False, row_overlap_chunks=4) is True
    assert set_wan_tp_optimizations(m0, merge_qk_norm_allreduce=False, row_overlap_chunks=4) is False
    for block in m0.blocks:
        assert block.attn1.processor.tp_merge_qk_norm_allreduce is False
        assert block.attn2.processor.tp_merge_qk_norm_allreduce is False
        assert block.attn1.to_out[0].overlap_chunks == 4
        assert block.attn2.to_out[0].overlap_chunks == 4
        assert block.ffn.net[2].overlap_chunks == 4


def test_shard_wan_block_rejects_indivisible_heads():
    model = _tiny_wan_transformer(seed=0)
    with pytest.raises(ValueError, match="not divisible by tp_size"):
        shard_wan_block_for_tp(model.blocks[0], tp_rank=0, tp_size=3)


def test_place_pipeline_components_runs_tp_sharding_before_device_move_and_int8(monkeypatch):
    from xfuser.model_executor.models.runner_models.loading import placement

    events: list[str] = []

    class _FakePipe:
        def to(self, device):
            events.append(f"pipe.to:{device}")
            return self

    class _FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(
                enable_model_cpu_offload=False,
                enable_sequential_cpu_offload=False,
                enable_group_cpu_offload=False,
                tensor_parallel_degree=2,
                use_fp4_gemms=False,
                use_fp6_gemms=False,
                use_a6w4_gemms=False,
                use_int8_gemms=True,
            )
            self.pipe = _FakePipe()

        def _materialize_tensor_parallel(self, local_rank, offload_requested):
            events.append(f"tp:{local_rank}:{offload_requested}")

    loader = SimpleNamespace(
        model=_FakeModel(),
        backends=SimpleNamespace(fp8=None),
        fill_eager_transformers=lambda: events.append("fill_eager"),
        replicated_broadcast_load=lambda: False,
    )
    monkeypatch.setattr(placement, "get_world_group", lambda: SimpleNamespace(local_rank=0))
    monkeypatch.setattr(
        placement,
        "_convert_int8_on_device",
        lambda _loader, local_rank: events.append(f"int8:{local_rank}"),
    )

    placement.place_pipeline_components(loader)

    assert events == ["fill_eager", "tp:0:False", "pipe.to:cuda:0", "int8:0"]
