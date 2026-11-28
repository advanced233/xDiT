"""Two-process Gloo integration tests for Wan2.2 T2V CFG parallel and multi-rank bench helpers.

Builds a tiny Wan2.2 T2V pipeline with two distinct tiny WanTransformer3DModel
experts (``transformer`` and ``transformer_2``), a real UniPCMultistepScheduler
with flow_shift=12, boundary_ratio=0.875 (splitting steps across both experts),
and guidance_scale != guidance_scale_2. Verifies:

- 2-rank CFG parallel output latents match single-process diffusers WanPipeline
  within tight float32 tolerance on both ranks.
- Both experts run for the exact same step counts and timesteps in single-process
  and CFG2 runs (half as many transformer calls per rank in CFG2).
- In CFG2, rank 0 encodes only the negative prompt and rank 1 encodes only the
  positive prompt, while keeping ``text_encoder`` intact for subsequent calls.
- Pre-supplied embeddings and guidance_scale <= 1.0 bypass encoding / CFG parallel
  and still match single-process WanPipeline.
- ``benchmarks/wan22/bench.py`` per-rank gathering works over 2 real Gloo ranks
  and preserves single-rank behavior.
"""

import importlib.util
import queue
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gloo

WORLD_SIZE = 2
REPO_ROOT = Path(__file__).resolve().parents[5]


def _load_bench_module():
    bench_path = REPO_ROOT / "benchmarks" / "wan22" / "bench.py"
    spec = importlib.util.spec_from_file_location("wan22_bench", bench_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _RecordingTokenizer:
    """Minimal deterministic tokenizer that records every prompt batch it encodes."""

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        prompts,
        *,
        padding="max_length",
        max_length=8,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    ):
        import torch

        self.calls.append(list(prompts))
        ids = []
        masks = []
        for text in prompts:
            codes = [((ord(ch) % 61) + 1) for ch in text[:max_length]] or [1]
            length = len(codes)
            ids.append(codes + [0] * (max_length - length))
            masks.append([1] * length + [0] * (max_length - length))
        return SimpleNamespace(
            input_ids=torch.tensor(ids, dtype=torch.long),
            attention_mask=torch.tensor(masks, dtype=torch.long),
        )


def _build_tiny_wan22_pipeline(pipeline_cls):
    import torch
    from diffusers import UniPCMultistepScheduler, WanTransformer3DModel

    class _TinyTextEncoder(torch.nn.Module):
        def __init__(self, vocab_size=64, hidden_dim=32):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab_size, hidden_dim)
            self.call_count = 0

        @property
        def dtype(self):
            return self.embed.weight.dtype

        @property
        def device(self):
            return self.embed.weight.device

        def forward(self, input_ids, attention_mask=None):
            self.call_count += 1
            return SimpleNamespace(last_hidden_state=self.embed(input_ids))

    model_kwargs = dict(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=12,
        in_channels=4,
        out_channels=4,
        text_dim=32,
        freq_dim=32,
        ffn_dim=64,
        num_layers=1,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        rope_max_seq_len=64,
    )

    torch.manual_seed(0)
    transformer = WanTransformer3DModel(**model_kwargs).eval()
    torch.manual_seed(1)
    transformer_2 = WanTransformer3DModel(**model_kwargs).eval()
    torch.manual_seed(2)
    text_encoder = _TinyTextEncoder(vocab_size=64, hidden_dim=32).eval()
    tokenizer = _RecordingTokenizer()
    scheduler = UniPCMultistepScheduler(
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        num_train_timesteps=1000,
        flow_shift=12.0,
    )
    pipe = pipeline_cls(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=None,
        scheduler=scheduler,
        transformer=transformer,
        transformer_2=transformer_2,
        boundary_ratio=0.875,
    )
    return pipe


def _attach_step_recorders(pipe):
    recorded = {"transformer": [], "transformer_2": []}
    handles = []
    for name in ("transformer", "transformer_2"):
        module = getattr(pipe, name)

        def _hook(_mod, _args, kwargs, target=name):
            t = kwargs["timestep"]
            recorded[target].append(float(t.reshape(-1)[0].item()))

        handles.append(module.register_forward_pre_hook(_hook, with_kwargs=True))
    return recorded, handles


def _unique_in_order(values):
    seen = []
    for v in values:
        if not seen or seen[-1] != v:
            seen.append(v)
    return seen


def _base_call_kwargs(torch, *, prompt="a happy corgi", negative_prompt="blurry low quality", seed=17):
    generator = torch.Generator().manual_seed(seed)
    latents = torch.randn(1, 4, 2, 2, 2, generator=generator, dtype=torch.float32)
    return {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "height": 16,
        "width": 16,
        "num_frames": 5,
        "num_inference_steps": 6,
        "guidance_scale": 4.0,
        "guidance_scale_2": 3.0,
        "latents": latents,
        "max_sequence_length": 8,
        "output_type": "latent",
    }


def _worker(rank, world_size, init_method, result_queue):
    dist = None
    try:
        from unittest.mock import patch

        import torch
        import torch.distributed as dist
        from diffusers import WanPipeline

        import xfuser.envs as envs

        # Importing xDiT on ROCm replaces GroupNorm with an accelerator kernel.
        envs.restore_torch_group_norm_for_distvae()
        from xfuser.core.distributed import parallel_state
        from xfuser.model_executor.pipelines.pipeline_wan import xFuserWanPipeline

        # 1. Single-process reference (before distributed/model-parallel init):
        #    also verifies xFuserWanPipeline works cleanly without model parallel.
        ref_pipe = _build_tiny_wan22_pipeline(WanPipeline)
        ref_calls, _ = _attach_step_recorders(ref_pipe)
        kwargs_1 = _base_call_kwargs(torch, prompt="a happy corgi", negative_prompt="blurry low quality", seed=17)
        expected_1 = ref_pipe(**kwargs_1).frames
        run1_ref_steps = {k: list(v) for k, v in ref_calls.items()}

        single_xfuser_pipe = _build_tiny_wan22_pipeline(xFuserWanPipeline)
        actual_single = single_xfuser_pipe(**kwargs_1).frames
        single_fallback_diff = (actual_single - expected_1).abs().max().item()

        kwargs_2 = _base_call_kwargs(torch, prompt="an astronaut in space", negative_prompt="noisy artifacts", seed=23)
        expected_2 = ref_pipe(**kwargs_2).frames

        kwargs_nocfg = _base_call_kwargs(torch, prompt="a happy corgi", negative_prompt="blurry low quality", seed=29)
        kwargs_nocfg["guidance_scale"] = 1.0
        kwargs_nocfg["guidance_scale_2"] = 1.0
        expected_nocfg = ref_pipe(**kwargs_nocfg).frames

        emb_gen = torch.Generator().manual_seed(31)
        kwargs_embeds = {
            "prompt": None,
            "negative_prompt": None,
            "prompt_embeds": torch.randn(1, 8, 32, generator=emb_gen),
            "negative_prompt_embeds": torch.randn(1, 8, 32, generator=emb_gen),
            "height": 16,
            "width": 16,
            "num_frames": 5,
            "num_inference_steps": 6,
            "guidance_scale": 4.0,
            "guidance_scale_2": 3.0,
            "latents": torch.randn(1, 4, 2, 2, 2, generator=emb_gen),
            "max_sequence_length": 8,
            "output_type": "latent",
        }
        expected_embeds = ref_pipe(**kwargs_embeds).frames

        # 2. Initialize 2-rank Gloo CFG parallel group and run xFuserWanPipeline.
        with patch.object(envs, "_is_cuda", lambda: False), patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
            parallel_state.initialize_model_parallel(backend="gloo", classifier_free_guidance_degree=world_size)

            cfg_pipe = _build_tiny_wan22_pipeline(xFuserWanPipeline)
            cfg_calls, _ = _attach_step_recorders(cfg_pipe)

            # Case 1: Dual-expert Wan2.2 T2V with string prompts + boundary_ratio + guidance_scale != guidance_scale_2.
            actual_1 = cfg_pipe(**kwargs_1).frames
            run1_tokenizer_calls = list(cfg_pipe.tokenizer.calls)
            run1_encoder_calls = cfg_pipe.text_encoder.call_count
            run1_cfg_steps = {k: list(v) for k, v in cfg_calls.items()}
            text_encoder_intact_after_run1 = cfg_pipe.text_encoder is not None

            # Case 2: Second invocation on the same pipeline instance (multi-prompt reuse as in bench.py).
            cfg_pipe.tokenizer.calls.clear()
            cfg_pipe.text_encoder.call_count = 0
            actual_2 = cfg_pipe(**kwargs_2).frames
            run2_tokenizer_calls = list(cfg_pipe.tokenizer.calls)
            run2_encoder_calls = cfg_pipe.text_encoder.call_count

            # Case 3: Pre-supplied embeddings skip text encoding on both ranks.
            cfg_pipe.tokenizer.calls.clear()
            cfg_pipe.text_encoder.call_count = 0
            actual_embeds = cfg_pipe(**kwargs_embeds).frames
            embeds_encoder_calls = cfg_pipe.text_encoder.call_count

            # Case 4: CFG disabled (guidance_scale=1.0) bypasses CFG parallel cleanly.
            actual_nocfg = cfg_pipe(**kwargs_nocfg).frames

            # Case 5: Real 2-rank Gloo test of bench.py per-rank gather + merge helpers.
            bench = _load_bench_module()
            local_mem = {
                "resident_gib": 28.0 + rank,
                "load_peak_gib": 30.0 + rank,
                "pre_dit_peak_gib": 31.0 + rank,
                "dit_peak_gib": 33.0 + rank,
                "run_peak_gib": 34.0 + rank,
            }
            local_foreign = [{"pid": 999, "gpu_uuid": "GPU-0"}] if rank == 0 else []
            gathered_load = bench._gather_to_last_rank(
                {"rank": rank, "device": {"uuid": f"GPU-{rank}"}, "load": {"resident_gib": 28.0 + rank}}
            )
            gathered_run = bench._gather_to_last_rank(
                {"rank": rank, "memory": local_mem, "foreign_processes": local_foreign}
            )
            merged_mem, merged_foreign = bench._merge_rank_run_metrics(local_mem, local_foreign, gathered_run)

        report = {
            "single_fallback_diff": single_fallback_diff,
            "run1_diff": (actual_1 - expected_1).abs().max().item(),
            "run2_diff": (actual_2 - expected_2).abs().max().item(),
            "embeds_diff": (actual_embeds - expected_embeds).abs().max().item(),
            "nocfg_diff": (actual_nocfg - expected_nocfg).abs().max().item(),
            "ref_high_timesteps": _unique_in_order(run1_ref_steps["transformer"]),
            "ref_low_timesteps": _unique_in_order(run1_ref_steps["transformer_2"]),
            "ref_high_calls": len(run1_ref_steps["transformer"]),
            "ref_low_calls": len(run1_ref_steps["transformer_2"]),
            "cfg_high_timesteps": run1_cfg_steps["transformer"],
            "cfg_low_timesteps": run1_cfg_steps["transformer_2"],
            "run1_tokenizer_calls": run1_tokenizer_calls,
            "run1_encoder_calls": run1_encoder_calls,
            "run2_tokenizer_calls": run2_tokenizer_calls,
            "run2_encoder_calls": run2_encoder_calls,
            "embeds_encoder_calls": embeds_encoder_calls,
            "text_encoder_intact": text_encoder_intact_after_run1,
            "gathered_load": gathered_load,
            "merged_mem": merged_mem,
            "merged_foreign": merged_foreign,
        }
        result_queue.put(("returned", rank, report))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))
    finally:
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()


def _run_ranks(torch, init_method, timeout=300):
    context = torch.multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    processes = [
        context.Process(target=_worker, args=(rank, WORLD_SIZE, init_method, result_queue))
        for rank in range(WORLD_SIZE)
    ]
    for process in processes:
        process.start()
    deadline = time.monotonic() + timeout
    results = []
    while len(results) < WORLD_SIZE and time.monotonic() < deadline:
        try:
            results.append(result_queue.get(timeout=1))
        except queue.Empty:
            if not any(process.is_alive() for process in processes):
                break
    for process in processes:
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
    return results


@pytest.mark.slow
def test_wan22_t2v_cfg_parallel_matches_single_process(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")

    results = _run_ranks(torch, f"file://{tmp_path / 'dist-init'}")

    assert len(results) == WORLD_SIZE, f"only {len(results)} of {WORLD_SIZE} ranks reported: {results}"
    by_rank = {}
    for status, rank, payload in results:
        assert status == "returned", f"rank {rank} failed:\n{payload}"
        by_rank[rank] = payload

    for rank, report in by_rank.items():
        # Numerical parity in float32 across all cases.
        assert report["single_fallback_diff"] < 1e-5, f"rank {rank}: {report['single_fallback_diff']}"
        assert report["run1_diff"] < 1e-5, f"rank {rank}: {report['run1_diff']}"
        assert report["run2_diff"] < 1e-5, f"rank {rank}: {report['run2_diff']}"
        assert report["embeds_diff"] < 1e-5, f"rank {rank}: {report['embeds_diff']}"
        assert report["nocfg_diff"] < 1e-5, f"rank {rank}: {report['nocfg_diff']}"

        # Both experts must have run (non-zero steps each) for the exact same timesteps
        # and step counts as single-process WanPipeline, with 1 call/step per rank in CFG2
        # vs 2 calls/step in single-process.
        assert len(report["ref_high_timesteps"]) > 0
        assert len(report["ref_low_timesteps"]) > 0
        assert report["ref_high_calls"] == 2 * len(report["ref_high_timesteps"])
        assert report["ref_low_calls"] == 2 * len(report["ref_low_timesteps"])
        assert report["cfg_high_timesteps"] == report["ref_high_timesteps"]
        assert report["cfg_low_timesteps"] == report["ref_low_timesteps"]

        # text_encoder must stay intact across calls, and pre-supplied embeddings skip it.
        assert report["text_encoder_intact"] is True
        assert report["embeds_encoder_calls"] == 0

    # Per-rank prompt encoding: rank 0 encodes only negative_prompt; rank 1 encodes only prompt.
    assert by_rank[0]["run1_tokenizer_calls"] == [["blurry low quality"]]
    assert by_rank[0]["run1_encoder_calls"] == 1
    assert by_rank[1]["run1_tokenizer_calls"] == [["a happy corgi"]]
    assert by_rank[1]["run1_encoder_calls"] == 1

    # Second prompt on the same pipeline instance also encodes per rank cleanly.
    assert by_rank[0]["run2_tokenizer_calls"] == [["noisy artifacts"]]
    assert by_rank[0]["run2_encoder_calls"] == 1
    assert by_rank[1]["run2_tokenizer_calls"] == [["an astronaut in space"]]
    assert by_rank[1]["run2_encoder_calls"] == 1

    # Multi-rank bench.py gather: writer rank (rank 1) receives both ranks; rank 0 receives None.
    assert by_rank[0]["gathered_load"] is None
    assert [entry["rank"] for entry in by_rank[1]["gathered_load"]] == [0, 1]
    assert [entry["device"]["uuid"] for entry in by_rank[1]["gathered_load"]] == ["GPU-0", "GPU-1"]

    writer_mem = by_rank[1]["merged_mem"]
    assert writer_mem["dit_peak_gib"] == 34.0
    assert [entry["rank"] for entry in writer_mem["per_rank"]] == [0, 1]
    assert [entry["dit_peak_gib"] for entry in writer_mem["per_rank"]] == [33.0, 34.0]
    assert [entry["run_peak_gib"] for entry in writer_mem["per_rank"]] == [34.0, 35.0]
    assert by_rank[1]["merged_foreign"] == [{"pid": 999, "gpu_uuid": "GPU-0", "rank": 0}]
