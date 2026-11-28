"""Runner contract for the Wan2.1 text-to-video 1.3B checkpoint.

Everything here builds the runner model from a parsed config only; nothing loads
weights or touches the network.
"""

import pytest

# transformer/config.json of the 1.3B checkpoint.
WAN21_T2V_1_3B_HEADS = 12


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def _build(model_name="Wan2.1-T2V-1.3B", **config):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    return MODEL_REGISTRY[model_name](xFuserArgs(model=model_name, **config))


@pytest.mark.parametrize(
    "parallel",
    [
        {"ulysses_degree": 2},
        {"ulysses_degree": 3},
        {"ulysses_degree": 4},
        {"ring_degree": 2},
        {"ulysses_degree": 4, "ring_degree": 2},
    ],
)
def test_wan21_t2v_1_3b_accepts_ulysses_degrees_that_divide_its_heads(parallel):
    _build(**parallel)


def test_wan21_t2v_1_3b_rejects_ulysses_degree_that_splits_a_head():
    with pytest.raises(ValueError, match=rf"{WAN21_T2V_1_3B_HEADS} attention heads.*got 8.*--ring_degree"):
        _build(ulysses_degree=8)


def test_wan21_t2v_14b_keeps_accepting_ulysses_degree_8():
    _build("Wan2.1-T2V", ulysses_degree=8)


@pytest.mark.parametrize(
    ("model_name", "extra"),
    [
        ("Wan2.2-T2V", {}),
        ("Wan2.2-T2V", {"fully_shard_degree": 2}),
        ("Wan2.1-T2V", {}),
        ("Wan2.1-T2V-1.3B", {}),
    ],
)
def test_wan_t2v_accepts_cfg_parallel(model_name, extra):
    model = _build(model_name, use_cfg_parallel=True, **extra)
    assert model._calculate_hybrid_attention_step_multiplier({"guidance_scale": 4.0}) == 1
    assert model._calculate_hybrid_attention_step_multiplier({"guidance_scale": 1.0}) == 1


def test_wan_t2v_hybrid_attention_step_multiplier_doubles_without_cfg_parallel():
    model = _build("Wan2.2-T2V", use_cfg_parallel=False)
    assert model._calculate_hybrid_attention_step_multiplier({"guidance_scale": 4.0}) == 2
    assert model._calculate_hybrid_attention_step_multiplier({"guidance_scale": 1.0}) == 1


def test_wan22_t2v_load_model_uses_xfuser_wan_pipeline(monkeypatch):
    from unittest.mock import MagicMock

    from xfuser.model_executor.models.runner_models import wan

    model = _build("Wan2.2-T2V", use_cfg_parallel=True)
    t1, t2 = object(), object()
    model.loader = MagicMock()
    model.loader.load_transformer.side_effect = [t1, t2]
    model.loader.plan_text_encoders.return_value = ({}, None)

    sentinel_pipe = object()
    from_pretrained = MagicMock(return_value=sentinel_pipe)
    monkeypatch.setattr(wan.xFuserWanPipeline, "from_pretrained", from_pretrained)

    pipe = model._load_model()

    assert pipe is sentinel_pipe
    from_pretrained.assert_called_once()
    kwargs = from_pretrained.call_args.kwargs
    assert kwargs["transformer"] is t1
    assert kwargs["transformer_2"] is t2


@pytest.mark.parametrize("model_name", ["Wan2.2-T2V", "Wan2.1-T2V", "Wan2.1-T2V-1.3B"])
def test_wan_t2v_accepts_tensor_parallel_degree(model_name):
    model = _build(
        model_name,
        tensor_parallel_degree=2,
        tp_merge_qk_norm_allreduce=True,
        tp_row_overlap_chunks=4,
    )
    assert model.config.tensor_parallel_degree == 2
    assert model.config.tp_merge_qk_norm_allreduce is True
    assert model.config.tp_row_overlap_chunks == 4
    assert model._prefer_blockwise_compile() is True
    assert _build(model_name)._prefer_blockwise_compile() is False


def test_wan_tp_cli_flags_and_phase3_config():
    import importlib.util
    from pathlib import Path

    from xfuser import xFuserArgs
    from xfuser.config import FlexibleArgumentParser

    parser = xFuserArgs.add_runner_args(FlexibleArgumentParser())
    ns = parser.parse_args(
        [
            "--model",
            "Wan2.2-T2V",
            "--tensor_parallel_degree",
            "2",
            "--tp_merge_qk_norm_allreduce",
            "--tp_row_overlap_chunks",
            "2",
        ]
    )
    assert ns.tensor_parallel_degree == 2
    assert ns.tp_merge_qk_norm_allreduce is True
    assert ns.tp_row_overlap_chunks == 2

    repo_root = Path(__file__).resolve().parents[4]
    bench_path = repo_root / "benchmarks" / "wan22" / "bench.py"
    spec = importlib.util.spec_from_file_location("wan22_bench_phase3", bench_path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    cfg = bench._load_config(repo_root / "benchmarks" / "wan22" / "configs" / "phase3_tp.yaml", [])
    assert cfg["runner_args"]["tensor_parallel_degree"] == 2
    assert cfg["runner_args"]["attention_backend"] == "SDPA_FLASH"
    assert [c["name"] for c in cfg["cases"]] == [
        "480p_33f_tp_m3",
        "480p_33f_tp_m4_qk",
        "480p_33f_tp_m4_c2",
        "480p_33f_tp_m4_c4",
    ]
