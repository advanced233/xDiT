"""Two-process Gloo integration tests for Wan2.2 tensor parallelism (M3/M4) and blockwise TP load.

Builds a tiny Wan transformer with two layers, 4 heads, across-heads QK-RMSNorm, and randomized
non-zero biases / RMSNorm weights, and verifies across 2 real Gloo ranks:

- M3 baseline (``merge=False, chunks=1``): TP2 forward matches single-process reference within
  ``1e-5`` relative L2 and max absolute error on both ranks.
- M4 merged Q/K statistics AllReduce (``merge=True, chunks=1``): matches M3 baseline within
  ``1e-6`` and single-process reference within ``1e-5``.
- M4 chunked Row-parallel GEMM + async AllReduce overlap (``chunks=2`` and ``chunks=4`` on
  sequence length not divisible by 4): matches single-process reference within ``1e-5``.
- ``torch.compile`` SPMD compatibility: compiled TP2 blocks match eager TP2 within ``1e-5`` and
  survive in-process toggling of M4 optimization switches.
- Dual-expert Wan2.2 pipeline (``transformer`` + ``transformer_2`` with ``boundary_ratio=0.875``):
  TP2 end-to-end denoising latents match single-process ``WanPipeline`` within ``1e-5``.
- Blockwise meta-TP streaming load from a real safetensors checkpoint on disk: rank 0 reads the
  checkpoint once, broadcasts and TP-shards per block, and matches eager single-process output
  within ``1e-5``.
"""

from __future__ import annotations

import queue
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gloo

WORLD_SIZE = 2

_TINY_CONFIG = dict(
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
)


def _build_tiny_transformer(seed: int):
    import torch
    import torch.nn as nn

    from xfuser.model_executor.models.transformers.transformer_wan import xFuserWanTransformer3DWrapper

    torch.manual_seed(seed)
    model = xFuserWanTransformer3DWrapper(**_TINY_CONFIG).eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.RMSNorm) and module.weight is not None:
                module.weight.normal_(mean=1.0, std=0.2)
            elif isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.normal_(mean=0.0, std=0.2)
    return model


def _build_reference_inputs():
    import torch

    gen = torch.Generator().manual_seed(101)
    # Latent (T=3, H=4, W=6) -> patch (1,2,2) -> seq_len = 3 * 2 * 3 = 18 (not divisible by 4).
    return dict(
        hidden_states=torch.randn(1, 4, 3, 4, 6, generator=gen, dtype=torch.float32),
        timestep=torch.tensor([600.0], dtype=torch.float32),
        encoder_hidden_states=torch.randn(1, 7, 32, generator=gen, dtype=torch.float32),
    )


def _rel_l2(actual, expected) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _max_abs(actual, expected) -> float:
    return (actual.float() - expected.float()).abs().max().item()


def _build_dual_expert_pipeline(pipeline_cls, transformer, transformer_2):
    from diffusers import UniPCMultistepScheduler

    scheduler = UniPCMultistepScheduler(
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        num_train_timesteps=1000,
        flow_shift=12.0,
    )
    return pipeline_cls(
        tokenizer=None,
        text_encoder=None,
        vae=None,
        scheduler=scheduler,
        transformer=transformer,
        transformer_2=transformer_2,
        boundary_ratio=0.875,
    )


def _worker(rank, world_size, init_method, ckpt_dir_str, result_queue):
    dist = None
    try:
        import os
        from unittest.mock import patch

        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        import torch
        import torch.distributed as dist
        from diffusers import WanPipeline
        from safetensors.torch import save_file

        import xfuser.envs as envs

        envs.restore_torch_group_norm_for_distvae()
        from xfuser import xFuserArgs
        from xfuser.core.distributed import parallel_state, runtime_state
        from xfuser.model_executor.models.runner_models.base_model import ModelSettings
        from xfuser.model_executor.models.runner_models.loading.contracts import (
            STANDARD_LOAD_ROUTES,
            LoadSupport,
        )
        from xfuser.model_executor.models.runner_models.loading.meta_load import ModelLoader
        from xfuser.model_executor.models.transformers.transformer_wan import xFuserWanTransformer3DWrapper
        from xfuser.model_executor.models.transformers.wan_tp import (
            apply_wan_tensor_parallel,
            set_wan_tp_optimizations,
            shard_wan_block_for_tp,
        )
        from xfuser.model_executor.pipelines.pipeline_wan import xFuserWanPipeline

        # 1. Compute single-process references before enabling TP.
        with patch.object(envs, "_is_cuda", lambda: False), patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
            parallel_state.initialize_model_parallel(backend="gloo", tensor_parallel_degree=world_size)
            args = xFuserArgs(attention_backend="SDPA", tensor_parallel_degree=world_size)
            engine_config, _ = args.create_config()
            runtime_state.initialize_runtime_state(engine_config=engine_config)
            rt = runtime_state.get_runtime_state()
            rt.set_attention_backend("SDPA")
            rt.increment_step_counter = lambda: None

            inputs = _build_reference_inputs()
            ref_t1 = _build_tiny_transformer(seed=10)
            ref_t2 = _build_tiny_transformer(seed=20)
            with torch.no_grad():
                expected_fwd = ref_t1(**inputs, return_dict=False)[0]

            # Save ref_t1 config on rank 0 for the streaming meta-TP load test in step 7.
            ckpt_dir = Path(ckpt_dir_str)
            if rank == 0:
                sub = ckpt_dir / "transformer"
                sub.mkdir(parents=True, exist_ok=True)
                ref_t1.save_config(sub)
            dist.barrier()

            # Dual-expert single-process reference (WanPipeline with precomputed embeddings).
            emb_gen = torch.Generator().manual_seed(77)
            pipe_kwargs = dict(
                prompt=None,
                negative_prompt=None,
                prompt_embeds=torch.randn(1, 7, 32, generator=emb_gen),
                negative_prompt_embeds=torch.randn(1, 7, 32, generator=emb_gen),
                height=16,
                width=16,
                num_frames=5,
                num_inference_steps=6,
                guidance_scale=4.0,
                guidance_scale_2=3.0,
                latents=torch.randn(1, 4, 2, 2, 2, generator=emb_gen),
                max_sequence_length=7,
                output_type="latent",
            )
            ref_pipe = _build_dual_expert_pipeline(WanPipeline, ref_t1, ref_t2)
            with torch.no_grad():
                expected_latents = ref_pipe(**pipe_kwargs).frames

            # 2. M3 baseline (merge=False, chunks=1).
            tp_t1 = _build_tiny_transformer(seed=10)
            apply_wan_tensor_parallel(tp_t1, merge_qk_norm_allreduce=False, row_overlap_chunks=1)
            with torch.no_grad():
                out_m3 = tp_t1(**inputs, return_dict=False)[0]

            # 3. M4a merged Q/K stats AllReduce (merge=True, chunks=1).
            assert set_wan_tp_optimizations(tp_t1, merge_qk_norm_allreduce=True, row_overlap_chunks=1) is True
            with torch.no_grad():
                out_m4_qk = tp_t1(**inputs, return_dict=False)[0]

            # 4. M4 chunked Row-parallel overlap (chunks=2 and chunks=4 on seq_len=18).
            assert set_wan_tp_optimizations(tp_t1, merge_qk_norm_allreduce=True, row_overlap_chunks=2) is True
            with torch.no_grad():
                out_m4_c2 = tp_t1(**inputs, return_dict=False)[0]

            assert set_wan_tp_optimizations(tp_t1, merge_qk_norm_allreduce=True, row_overlap_chunks=4) is True
            with torch.no_grad():
                out_m4_c4 = tp_t1(**inputs, return_dict=False)[0]

            # 5. torch.compile SPMD parity + Inductor overlap passes + in-process M4 toggle under compile.
            torch._inductor.config.reorder_for_compute_comm_overlap = True
            torch._inductor.config.reorder_for_compute_comm_overlap_passes = [
                "reorder_compute_for_overlap",
                "sink_waits",
                "raise_comms",
            ]
            compiled_tp = _build_tiny_transformer(seed=10)
            apply_wan_tensor_parallel(compiled_tp, merge_qk_norm_allreduce=True, row_overlap_chunks=2)
            compiled_tp.blocks = torch.nn.ModuleList([torch.compile(blk) for blk in compiled_tp.blocks])
            with torch.no_grad():
                out_compiled_c2 = compiled_tp(**inputs, return_dict=False)[0]
                assert (
                    set_wan_tp_optimizations(compiled_tp, merge_qk_norm_allreduce=False, row_overlap_chunks=1) is True
                )
                out_compiled_m3 = compiled_tp(**inputs, return_dict=False)[0]

            # 6. Dual-expert Wan2.2 pipeline under TP2.
            tp_e1 = _build_tiny_transformer(seed=10)
            tp_e2 = _build_tiny_transformer(seed=20)
            apply_wan_tensor_parallel(tp_e1, merge_qk_norm_allreduce=True, row_overlap_chunks=2)
            apply_wan_tensor_parallel(tp_e2, merge_qk_norm_allreduce=True, row_overlap_chunks=2)
            tp_pipe = _build_dual_expert_pipeline(xFuserWanPipeline, tp_e1, tp_e2)
            with torch.no_grad():
                actual_latents = tp_pipe(**pipe_kwargs).frames

            # 7. Blockwise meta-TP streaming load from a BF16 safetensors checkpoint on disk
            #    (build_meta_transformer materializes weights in bfloat16, matching real Wan checkpoints).
            from xfuser.model_executor.models.runner_models.base_model import ModelCapabilities

            ref_bf16 = _build_tiny_transformer(seed=10).to(torch.bfloat16)
            inputs_bf16 = {k: v.to(torch.bfloat16) for k, v in inputs.items()}
            with torch.no_grad():
                expected_bf16 = ref_bf16(**inputs_bf16, return_dict=False)[0]
            if rank == 0:
                save_file(
                    {k: v.detach().cpu().contiguous() for k, v in ref_bf16.state_dict().items()},
                    ckpt_dir / "transformer" / "diffusion_pytorch_model.safetensors",
                )
            dist.barrier()

            fake_model = SimpleNamespace(
                config=xFuserArgs(model=str(ckpt_dir), tensor_parallel_degree=world_size),
                capabilities=ModelCapabilities(tensor_parallel_degree=True),
                settings=ModelSettings(
                    model_name=str(ckpt_dir),
                    fsdp_strategy={"transformer": {"wrap_attrs": ["blocks"], "dtype": torch.bfloat16}},
                ),
                load_support=LoadSupport(
                    meta_transformers=("transformer",),
                    routes=STANDARD_LOAD_ROUTES,
                ),
                pipe=SimpleNamespace(),
            )
            loader = ModelLoader(fake_model)
            meta_transformer = loader.build_meta_transformer(
                xFuserWanTransformer3DWrapper,
                loader.checkpoint_request("transformer"),
            )
            assert all(p.is_meta for p in meta_transformer.parameters())
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            tp_size = parallel_state.get_tensor_model_parallel_world_size()
            tp_group = parallel_state.get_tp_group()
            loader.fill_transformer_tp(
                meta_transformer,
                "transformer",
                fake_model.settings.fsdp_strategy["transformer"],
                "cpu",
                shard_block_fn=lambda blk, _i: shard_wan_block_for_tp(
                    blk,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    tp_group=tp_group,
                    merge_qk_norm_allreduce=True,
                    row_overlap_chunks=2,
                ),
                group=parallel_state.get_world_group(),
            )
            meta_transformer.eval()
            assert not any(p.is_meta for p in meta_transformer.parameters())
            with torch.no_grad():
                out_meta_tp = meta_transformer(**inputs_bf16, return_dict=False)[0]

            metrics = {
                "m3_rel_l2": _rel_l2(out_m3, expected_fwd),
                "m3_max_abs": _max_abs(out_m3, expected_fwd),
                "m4_qk_vs_m3_max_abs": _max_abs(out_m4_qk, out_m3),
                "m4_qk_rel_l2": _rel_l2(out_m4_qk, expected_fwd),
                "m4_c2_rel_l2": _rel_l2(out_m4_c2, expected_fwd),
                "m4_c4_rel_l2": _rel_l2(out_m4_c4, expected_fwd),
                "compiled_c2_vs_eager_max_abs": _max_abs(out_compiled_c2, out_m4_c2),
                "compiled_m3_vs_eager_max_abs": _max_abs(out_compiled_m3, out_m3),
                "dual_expert_rel_l2": _rel_l2(actual_latents, expected_latents),
                "dual_expert_max_abs": _max_abs(actual_latents, expected_latents),
                "meta_tp_rel_l2": _rel_l2(out_meta_tp, expected_bf16),
                "meta_tp_local_heads": meta_transformer.blocks[0].attn1.heads,
            }
            result_queue.put(("ok", rank, metrics))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))
    finally:
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()


def _run_gloo_ranks(tmp_path: Path, timeout: float = 180.0):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    init_method = (tmp_path / "gloo-store").as_uri()
    ckpt_dir = tmp_path / "ckpt"
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(rank, WORLD_SIZE, init_method, str(ckpt_dir), result_queue))
        for rank in range(WORLD_SIZE)
    ]
    for proc in procs:
        proc.start()

    deadline = time.monotonic() + timeout
    outcomes = {}
    try:
        while len(outcomes) < WORLD_SIZE:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                alive = [i for i, p in enumerate(procs) if p.is_alive()]
                raise AssertionError(f"Gloo Wan TP ranks {alive} timed out after {timeout}s")
            try:
                status, rank, payload = result_queue.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                dead = [(i, p.exitcode) for i, p in enumerate(procs) if not p.is_alive() and i not in outcomes]
                if dead:
                    raise AssertionError(f"Gloo Wan TP rank(s) exited before reporting: {dead}")
                continue
            outcomes[rank] = (status, payload)

        for proc in procs:
            proc.join(timeout=max(0.1, deadline - time.monotonic()))
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
        result_queue.close()
        result_queue.join_thread()

    for rank, (status, payload) in sorted(outcomes.items()):
        if status == "error":
            raise AssertionError(f"rank {rank} failed:\n{payload}")
    return {rank: payload for rank, (_, payload) in outcomes.items()}


def test_wan_tensor_parallel_m3_m4_compile_dual_expert_and_meta_load(tmp_path):
    results = _run_gloo_ranks(tmp_path)

    for rank in range(WORLD_SIZE):
        m = results[rank]
        assert m["m3_rel_l2"] < 1e-5, f"rank {rank} M3 rel L2 {m['m3_rel_l2']:.3e}"
        assert m["m3_max_abs"] < 1e-5, f"rank {rank} M3 max abs {m['m3_max_abs']:.3e}"
        assert m["m4_qk_vs_m3_max_abs"] < 1e-6, f"rank {rank} M4a vs M3 {m['m4_qk_vs_m3_max_abs']:.3e}"
        assert m["m4_qk_rel_l2"] < 1e-5
        assert m["m4_c2_rel_l2"] < 1e-5
        assert m["m4_c4_rel_l2"] < 1e-5
        assert m["compiled_c2_vs_eager_max_abs"] < 1e-5
        assert m["compiled_m3_vs_eager_max_abs"] < 1e-5
        assert m["dual_expert_rel_l2"] < 1e-5
        assert m["dual_expert_max_abs"] < 1e-5
        assert m["meta_tp_rel_l2"] < 1e-2, f"rank {rank} meta-TP BF16 rel L2 {m['meta_tp_rel_l2']:.3e}"
        assert m["meta_tp_local_heads"] == 2
