"""Unit tests for the benchmark timing and GPU snapshot helpers.

CUDA events and nvidia-smi are replaced by a fake clock and a fake process runner,
so the step grouping and the shared-GPU checks are exercised on CPU.

Run with:
    python -m pytest tests/unit/core/utils/test_measurement.py -v
"""

import subprocess
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from xfuser.core.utils.measurement import (  # noqa: E402
    COMPUTE_APP_QUERY_FIELDS,
    GPU_QUERY_FIELDS,
    ComponentCallTimer,
    gpu_snapshot,
    parse_nvidia_smi_csv,
)


class _Clock:
    def __init__(self):
        self.now = 0.0


class _Event:
    def __init__(self, clock):
        self._clock = clock
        self.time = None

    def record(self):
        self.time = self._clock.now

    def elapsed_time(self, end):
        return end.time - self.time


class _Transformer(torch.nn.Module):
    """Advances the fake clock by a fixed cost per call."""

    def __init__(self, clock, cost_ms):
        super().__init__()
        self._clock = clock
        self._cost_ms = cost_ms

    def forward(self, hidden_states, timestep=None):
        self._clock.now += self._cost_ms
        return hidden_states


def _timer(clock, components, **kwargs):
    return ComponentCallTimer(
        components,
        event_factory=lambda: _Event(clock),
        synchronize=lambda: None,
        **kwargs,
    )


def test_cfg_pairs_group_into_steps_per_expert():
    clock = _Clock()
    high, low = _Transformer(clock, 10.0), _Transformer(clock, 4.0)
    timer = _timer(clock, {"transformer": high, "transformer_2": low})
    x = torch.zeros(1)

    for t in (999.0, 950.0, 900.0):
        high(x, timestep=torch.tensor([t]))  # conditional
        high(x, timestep=torch.tensor([t]))  # unconditional
    for t in (500.0, 100.0):
        low(x, timestep=torch.tensor([t]))
        low(x, timestep=torch.tensor([t]))

    steps = timer.steps()
    assert [(step["component"], step["timestep"], step["calls"], step["ms"]) for step in steps] == [
        ("transformer", 999.0, 2, 20.0),
        ("transformer", 950.0, 2, 20.0),
        ("transformer", 900.0, 2, 20.0),
        ("transformer_2", 500.0, 2, 8.0),
        ("transformer_2", 100.0, 2, 8.0),
    ]
    summary = timer.summary()
    assert summary["total_ms"] == 76.0
    assert summary["components"]["transformer"]["steps"] == 3
    assert summary["components"]["transformer"]["calls"] == 6
    assert summary["components"]["transformer"]["step_ms_median"] == 20.0
    assert summary["components"]["transformer_2"]["total_ms"] == 16.0


def test_positional_timestep_and_a_component_that_never_ran():
    clock = _Clock()
    used, unused = _Transformer(clock, 3.0), _Transformer(clock, 1.0)
    timer = _timer(clock, {"transformer": used, "transformer_2": unused})

    used(torch.zeros(1), torch.tensor([7.0]))

    assert timer.calls() == [{"component": "transformer", "timestep": 7.0, "ms": 3.0}]
    assert timer.summary()["components"]["transformer_2"] == {"steps": 0, "calls": 0, "total_ms": 0.0}


def test_disabled_timer_records_nothing_and_reset_clears_and_detach_unhooks():
    clock = _Clock()
    module = _Transformer(clock, 2.0)
    timer = _timer(clock, {"transformer": module})
    x = torch.zeros(1)

    timer.enabled = False
    module(x, timestep=1.0)
    assert timer.calls() == []

    timer.enabled = True
    module(x, timestep=1.0)
    assert len(timer.calls()) == 1
    timer.reset()
    assert timer.calls() == []

    timer.detach()
    module(x, timestep=1.0)
    assert timer.calls() == []


def test_peak_memory_is_split_at_the_first_timed_call():
    clock = _Clock()
    module = _Transformer(clock, 1.0)
    memory = SimpleNamespace(peak=50, resets=0)

    def reset():
        memory.resets += 1
        memory.peak = 0

    timer = _timer(
        clock,
        {"transformer": module},
        track_peak_memory=True,
        max_memory_allocated=lambda: memory.peak,
        reset_peak_memory_stats=reset,
    )
    x = torch.zeros(1)

    module(x, timestep=1.0)  # the pre-call peak (50) is read, then the counter resets
    memory.peak = 30
    module(x, timestep=2.0)

    summary = timer.summary()
    assert memory.resets == 1
    assert summary["pre_call_peak_bytes"] == 50
    assert summary["call_peak_bytes"] == 30


def test_nvidia_smi_csv_numbers_and_missing_values():
    text = "0, GPU-aaa, NVIDIA A100 80GB PCIe, 15, 81920, 0, 1410, 1410, [N/A], 35\n\n"

    (row,) = parse_nvidia_smi_csv(text, GPU_QUERY_FIELDS)

    assert row["index"] == 0
    assert row["uuid"] == "GPU-aaa"
    assert row["name"] == "NVIDIA A100 80GB PCIe"
    assert row["memory.total"] == 81920
    assert row["power.draw"] is None


def test_nvidia_smi_csv_rejects_a_column_mismatch():
    with pytest.raises(ValueError, match="expected 3 nvidia-smi columns"):
        parse_nvidia_smi_csv("GPU-aaa, 1\n", COMPUTE_APP_QUERY_FIELDS)


def _fake_nvidia_smi(gpu_rows, app_rows):
    def run(command, **kwargs):
        rows = gpu_rows if command[1].startswith("--query-gpu=") else app_rows
        return SimpleNamespace(stdout="\n".join(rows))

    return run


def test_snapshot_keeps_the_requested_gpus_and_flags_other_users_processes():
    run = _fake_nvidia_smi(
        [
            "1, GPU-one, NVIDIA A100 80GB PCIe, 30000, 81920, 99, 1410, 1410, 250.5, 60",
            "2, GPU-two, NVIDIA A100 80GB PCIe, 70000, 81920, 100, 1410, 1410, 290.0, 70",
        ],
        ["GPU-one, 4242, 29000", "GPU-one, 777, 1000", "GPU-two, 888, 70000"],
    )

    snapshot = gpu_snapshot(uuids=["GPU-one"], own_pids=[4242], run=run)

    assert [gpu["index"] for gpu in snapshot["gpus"]] == [1]
    assert [process["pid"] for process in snapshot["processes"]] == [4242, 777]
    assert [process["pid"] for process in snapshot["foreign_processes"]] == [777]


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError("nvidia-smi"), subprocess.CalledProcessError(9, "nvidia-smi")],
)
def test_snapshot_reports_a_missing_or_failing_nvidia_smi(error):
    def run(command, **kwargs):
        raise error

    snapshot = gpu_snapshot(run=run)

    assert set(snapshot) == {"error"}
    assert type(error).__name__ in snapshot["error"]


@pytest.fixture
def wan22_bench(monkeypatch):
    import importlib.util
    from pathlib import Path

    # bench.py imports xfuser.runner, which fills RANK/WORLD_SIZE when unset.
    for key in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)
    repo_root = Path(__file__).resolve().parents[4]
    bench_path = repo_root / "benchmarks" / "wan22" / "bench.py"
    spec = importlib.util.spec_from_file_location("wan22_bench_unit", bench_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, repo_root


def test_phase2_yaml_config_loads_for_m8_speed_benchmark(wan22_bench):
    bench, repo_root = wan22_bench
    config = bench._load_config(repo_root / "benchmarks" / "wan22" / "configs" / "phase2.yaml", overrides=[])

    assert config["runner_args"]["model"] == "Wan2.2-T2V"
    assert config["runner_args"]["attention_backend"] == "SDPA_FLASH"
    assert config["runner_args"]["guidance_scale"] == 4.0
    assert config["runner_args"]["guidance_scale_2"] == 3.0
    assert config["runner_args"]["flow_shift"] == 12
    assert len(config["cases"]) == 1
    case = config["cases"][0]
    assert case["name"] == "480p_33f_speed"
    assert (case["height"], case["width"], case["num_frames"], case["num_inference_steps"]) == (480, 832, 33, 10)
    assert case["save_videos"] == "none"
    assert len(case["prompts"]) == 1


def test_bench_single_rank_metrics_and_summary_keep_existing_schema(wan22_bench):
    bench, _ = wan22_bench
    local_mem = {
        "resident_gib": 28.0,
        "load_peak_gib": 30.0,
        "pre_dit_peak_gib": 31.0,
        "dit_peak_gib": 33.0,
        "run_peak_gib": 34.0,
    }
    memory, foreign = bench._merge_rank_run_metrics(
        local_mem,
        [],
        [{"rank": 0, "memory": local_mem, "foreign_processes": []}],
    )
    assert memory == local_mem
    assert "per_rank" not in memory
    assert foreign == []

    env = bench._environment(
        {"prompts": ["p"], "cases": []},
        {"model": "Wan2.2-T2V"},
        device_info={"name": "A6000", "uuid": "GPU-0"},
        rank_info=[{"rank": 0, "device": {"uuid": "GPU-0"}, "load": {"resident_gib": 28.0}}],
    )
    assert env["device"] == {"name": "A6000", "uuid": "GPU-0"}
    assert "ranks" not in env

    record = {
        "case": "480p_33f_speed",
        "prompt_index": 0,
        "seed": 42,
        "pipeline_s": 50.0,
        "dit": {
            "total_ms": 45000.0,
            "components": {"transformer": {"steps": 6, "calls": 12, "total_ms": 30000.0, "step_ms_median": 5000.0}},
        },
        "memory": memory,
        "foreign_processes": foreign,
    }
    (row,) = bench._summarize([record])
    assert row["dit_peak_gib_max"] == 33.0
    assert row["run_peak_gib_max"] == 34.0
    assert not any(key.startswith("rank") for key in row)


def test_bench_multi_rank_env_memory_and_summary_record_every_rank(wan22_bench):
    bench, _ = wan22_bench
    mem0 = {
        "resident_gib": 28.0,
        "load_peak_gib": 30.0,
        "pre_dit_peak_gib": 31.5,
        "dit_peak_gib": 36.0,
        "run_peak_gib": 37.5,
    }
    mem1 = {
        "resident_gib": 28.5,
        "load_peak_gib": 30.5,
        "pre_dit_peak_gib": 31.0,
        "dit_peak_gib": 34.0,
        "run_peak_gib": 35.0,
    }
    gathered = [
        {"rank": 0, "memory": mem0, "foreign_processes": [{"pid": 123, "gpu_uuid": "GPU-0"}]},
        {"rank": 1, "memory": mem1, "foreign_processes": []},
    ]
    memory, foreign = bench._merge_rank_run_metrics(mem1, [], gathered)

    assert memory["dit_peak_gib"] == 34.0
    assert memory["run_peak_gib"] == 35.0
    assert memory["per_rank"] == [{"rank": 0, **mem0}, {"rank": 1, **mem1}]
    assert foreign == [{"pid": 123, "gpu_uuid": "GPU-0", "rank": 0}]

    rank_info = [
        {"rank": 0, "device": {"uuid": "GPU-0"}, "load": {"resident_gib": 28.0, "load_peak_gib": 30.0}},
        {"rank": 1, "device": {"uuid": "GPU-1"}, "load": {"resident_gib": 28.5, "load_peak_gib": 30.5}},
    ]
    env = bench._environment(
        {"prompts": ["p"], "cases": []},
        {"model": "Wan2.2-T2V"},
        device_info={"uuid": "GPU-1"},
        rank_info=rank_info,
    )
    assert env["device"] == {"uuid": "GPU-1"}
    assert env["ranks"] == rank_info

    record = {
        "case": "480p_33f_speed",
        "prompt_index": 0,
        "seed": 42,
        "pipeline_s": 25.0,
        "dit": {
            "total_ms": 22000.0,
            "components": {"transformer": {"steps": 6, "calls": 6, "total_ms": 14000.0, "step_ms_median": 2300.0}},
        },
        "memory": memory,
        "foreign_processes": [],
    }
    (row,) = bench._summarize([record])
    assert row["dit_peak_gib_max"] == 36.0
    assert row["run_peak_gib_max"] == 37.5
    assert row["rank0_dit_peak_gib_max"] == 36.0
    assert row["rank0_run_peak_gib_max"] == 37.5
    assert row["rank1_dit_peak_gib_max"] == 34.0
    assert row["rank1_run_peak_gib_max"] == 35.0


def test_phase_m9_nsys_yaml_config_loads(wan22_bench):
    bench, repo_root = wan22_bench
    config = bench._load_config(repo_root / "benchmarks" / "wan22" / "configs" / "phase_m9_nsys.yaml", overrides=[])

    assert config["runner_args"]["model"] == "Wan2.2-T2V"
    assert config["runner_args"]["attention_backend"] == "SDPA_FLASH"
    assert [case["name"] for case in config["cases"]] == [
        "480p_33f_prof_baseline",
        "480p_33f_prof_tp_m3",
        "480p_33f_prof_tp_m4_c4",
        "480p_33f_prof_tp_m4_c4_nomerge",
    ]
    assert all(case["num_inference_steps"] == 4 and case["save_videos"] == "none" for case in config["cases"])


def test_analyze_nsys_multi_rank_overlap_and_classification(tmp_path):
    import importlib.util
    import json
    import sqlite3
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[4]
    script_path = repo_root / "benchmarks" / "wan22" / "analyze_nsys.py"
    spec = importlib.util.spec_from_file_location("wan22_analyze_nsys_unit", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Classification priority: Inductor fused Triton kernels before NCCL/attention,
    # attention before cutlass/gemm, int8 before bf16 gemm.
    assert mod.classify_kernel("ncclDevKernel_AllReduce_Sum_bf16_RING_LL") == "comm_nccl"
    assert mod.classify_kernel("cutlass_flash_fwd_kernel_bf16_hdim128") == "attention"
    assert mod.classify_kernel("ampere_i16832gemm_128x128_ldg8_tn") == "gemm_int8"
    assert mod.classify_kernel("nvjet_tst_256x128_64x4_2x1_v_bz_TNT") == "gemm_bf16"
    assert mod.classify_kernel("triton_red_fused__to_copy_abs_clamp_div_max_round_0") == "quant_dequant"
    assert (
        mod.classify_kernel(
            "triton_poi_fused__to_copy_add_all_reduce_clamp_div_expand_maximum_minimum_mul_neg_view_zeros_like_5"
        )
        == "quant_dequant"
    )
    assert (
        mod.classify_kernel(
            "triton_poi_fused__scaled_dot_product_flash_attention__to_copy_add_clamp_copy_div_expand_maximum_minimum_0"
        )
        == "quant_dequant"
    )
    assert (
        mod.classify_kernel("triton_poi_fused__to_copy_add_all_reduce_copy_div_mul_rsqrt_slice_sub_unbind_view_3")
        == "norm_rope_act_elem"
    )
    assert mod.classify_kernel("triton_poi_fused_gelu_add_0") == "norm_rope_act_elem"

    db_path = tmp_path / "trace.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, deviceId INTEGER, streamId INTEGER,
            correlationId INTEGER, globalPid INTEGER, demangledName INTEGER, shortName INTEGER
        );
        """
    )
    strings = [
        (1, "case:tp_m4_c4"),
        (2, "transformer"),
        (3, "ampere_i16832gemm_128x128_tn"),
        (4, "flash_fwd_kernel_bf16"),
        (5, "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"),
        (6, "triton_red_fused__to_copy_abs_clamp_div_max_round_0"),
        (7, "triton_poi_fused_add_0"),
        (8, "unrelated_vae_conv_gemm"),
    ]
    conn.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)

    # Two ranks (pid 100 on GPU 0, pid 200 on GPU 1) reuse identical correlationIds 1..4.
    pid0 = 100 << 24
    pid1 = 200 << 24
    tid0 = pid0 | 1
    tid1 = pid1 | 1
    ms = 1_000_000

    # NVTX on CPU: case wraps transformer (CPU launch 0..5ms, GPU execution 10..26ms).
    conn.executemany(
        "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?)",
        [
            (0, 30 * ms, tid0, None, 1),
            (1 * ms, 6 * ms, tid0, "transformer", None),
            (0, 30 * ms, tid1, None, 1),
            (1 * ms, 6 * ms, tid1, "transformer", None),
        ],
    )
    # Runtime launches on each rank's main thread inside [1ms, 6ms].
    conn.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)",
        [
            (2 * ms, 2 * ms + 100, tid0, 1),
            (3 * ms, 3 * ms + 100, tid0, 2),
            (4 * ms, 4 * ms + 100, tid0, 3),
            (5 * ms, 5 * ms + 100, tid0, 4),
            (2 * ms, 2 * ms + 100, tid1, 1),
            (3 * ms, 3 * ms + 100, tid1, 2),
            (4 * ms, 4 * ms + 100, tid1, 3),
            (5 * ms, 5 * ms + 100, tid1, 4),
        ],
    )
    # GPU 0 (rank 0):
    #   [10, 12] quant (2ms)
    #   [12, 18] int8 gemm (6ms)
    #   [16, 22] nccl allreduce launched from helper thread (no runtime corr match, overlaps [16,18]=2ms & [19,21]=2ms? -> total 4ms overlap!)
    #   [19, 21] attention (2ms) -- gap [18, 19] covered by NCCL; gap [22, 24] idle (2ms)
    #   [24, 26] elem (2ms)
    #   [40, 50] unrelated kernel outside transformer -> must be excluded.
    # Totals on GPU 0 inside [10, 26] (wall = 16ms):
    #   compute union = [10,18] (8ms) U [19,21] (2ms) U [24,26] (2ms) = 12ms
    #   comm union    = [16,22] (6ms)
    #   busy union    = [10,22] (12ms) U [24,26] (2ms) = 14ms
    #   idle          = 16 - 14 = 2ms
    #   overlap       = 12 + 6 - 14 = 4ms (overlap_ratio = 4/6)
    #   exposed comm  = 6 - 4 = 2ms
    conn.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (10 * ms, 12 * ms, 0, 7, 1, pid0, 6, 6),
            (12 * ms, 18 * ms, 0, 7, 2, pid0, 3, 3),
            (16 * ms, 22 * ms, 0, 99, 999, pid0, 5, 5),  # helper-thread NCCL
            (19 * ms, 21 * ms, 0, 7, 3, pid0, 4, 4),
            (24 * ms, 26 * ms, 0, 7, 4, pid0, 7, 7),
            (40 * ms, 50 * ms, 0, 7, 50, pid0, 8, 8),  # outside transformer
            # GPU 1 (rank 1): different wall (10ms) to verify pid disambiguation doesn't leak GPU 0 <-> GPU 1.
            (10 * ms, 14 * ms, 1, 7, 1, pid1, 3, 3),
            (14 * ms, 16 * ms, 1, 7, 2, pid1, 4, 4),
            (16 * ms, 18 * ms, 1, 7, 3, pid1, 6, 6),
            (18 * ms, 20 * ms, 1, 7, 4, pid1, 7, 7),
        ],
    )
    conn.commit()
    conn.close()

    json_out = tmp_path / "out.json"
    md_out = tmp_path / "out.md"
    mod.main([f"tp2_int8={db_path}", "--json-out", str(json_out), "--md-out", str(md_out)])

    report = json.loads(json_out.read_text())["traces"][0]
    assert report["source"] == "tp2_int8"
    dev0 = report["cases"]["tp_m4_c4"]["components"]["transformer"]["devices"]["0"]["per_call_median"]
    dev1 = report["cases"]["tp_m4_c4"]["components"]["transformer"]["devices"]["1"]["per_call_median"]

    assert dev0["gpu_wall_ms"] == pytest.approx(16.0)
    assert dev0["gpu_busy_ms"] == pytest.approx(14.0)
    assert dev0["idle_gap_ms"] == pytest.approx(2.0)
    assert dev0["compute_union_ms"] == pytest.approx(12.0)
    assert dev0["comm_union_ms"] == pytest.approx(6.0)
    assert dev0["overlap_ms"] == pytest.approx(4.0)
    assert dev0["comm_exposed_ms"] == pytest.approx(2.0)
    assert dev0["overlap_ratio"] == pytest.approx(4.0 / 6.0)
    assert dev0["categories_union_ms"]["gemm_int8"] == pytest.approx(6.0)
    assert dev0["categories_union_ms"]["attention"] == pytest.approx(2.0)
    assert dev0["categories_union_ms"]["quant_dequant"] == pytest.approx(2.0)
    assert dev0["categories_union_ms"]["norm_rope_act_elem"] == pytest.approx(2.0)
    assert dev0["categories_union_ms"]["gemm_bf16"] == pytest.approx(0.0)

    assert dev1["gpu_wall_ms"] == pytest.approx(10.0)
    assert dev1["comm_union_ms"] == pytest.approx(0.0)
    assert "tp_m4_c4" in md_out.read_text()
    assert "ncclDevKernel_AllReduce_Sum_bf16_RING_LL" in md_out.read_text()
