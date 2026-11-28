"""Analyze Nsight Systems SQLite exports from ``benchmarks/wan22/bench.py --nsys-capture``.

Workflow on GPU host:
    nsys export --type sqlite --force-overwrite=true -o trace.sqlite trace.nsys-rep
    python benchmarks/wan22/analyze_nsys.py trace.sqlite \
        --json-out nsys_breakdown.json --md-out nsys_breakdown.md

For each ``case:<name>`` NVTX window (or the whole trace if no ``case:`` range is present)
and each DiT expert forward call (``transformer`` / ``transformer_2`` NVTX ranges pushed by
``ComponentCallTimer``), this script:

1. Maps CPU NVTX intervals to launched GPU kernels via ``CUPTI_ACTIVITY_KIND_RUNTIME``
   ``correlationId`` (falling back to GPU timestamp overlap when runtime rows are absent),
   and captures any concurrent NCCL kernels on the same GPU inside the call's GPU span.
2. Categorizes kernels into ``gemm_bf16``, ``gemm_int8``, ``attention``, ``comm_nccl``,
   ``quant_dequant``, ``norm_rope_act_elem``, and ``other``.
3. Computes exact 1D interval unions per GPU to separate ``compute_union_ms``,
   ``comm_union_ms``, ``overlap_ms``, ``comm_exposed_ms``, and ``idle_gap_ms``.
4. Exports privacy-safe JSON and Markdown summaries plus the top-30 raw kernel names so
   every Inductor/cuBLAS/SDPA/NCCL kernel classification can be audited directly.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

CATEGORIES = (
    "gemm_bf16",
    "gemm_int8",
    "attention",
    "comm_nccl",
    "quant_dequant",
    "norm_rope_act_elem",
    "other",
)

_INDUCTOR_TRITON_FUSED_RE = re.compile(r"^triton_(?:poi|red|per)_fused_", re.IGNORECASE)
_INDUCTOR_QUANT_RE = re.compile(r"quant|dequant|amax|amin|absmax|zeros_like|clamp(?:_copy)?_div", re.IGNORECASE)
_NCCL_RE = re.compile(
    r"nccl|allreduce|all_reduce|allgather|all_gather|alltoall|all_to_all|reducescatter|reduce_scatter",
    re.IGNORECASE,
)
_ATTENTION_RE = re.compile(
    r"flash_fwd|flash_bwd|fmha|sdpa|scaled_dot_product|efficient_attention|pytorch_flash|sage_?attn|cudnn.*attn",
    re.IGNORECASE,
)
_INT8_GEMM_RE = re.compile(
    r"i8816|i16832|imma|_int_mm|int_mm|int8.*gemm|gemm.*int8|gemm_s8|cutlass.*(?:s8|i8)|cublas.*i8|ampere_i16832|xmma.*i8|nvjet.*(?:s8|i8)",
    re.IGNORECASE,
)
_BF16_GEMM_RE = re.compile(
    r"gemm|gemv|cutlass|cublas|nvjet|xmma|splitkreduce|triton_tem_fused_.*mm",
    re.IGNORECASE,
)
_QUANT_RE = re.compile(
    r"quant|dequant|amax|absmax",
    re.IGNORECASE,
)
_ELEM_RE = re.compile(
    r"triton_|rmsnorm|rms_norm|layernorm|layer_norm|elementwise|reduce_kernel|rotary|rope|gelu|silu|"
    r"catarray|batchedcopy|direct_copy|copykernel|transpose|softmax|index_|distribution_|unrolled_|vectorized_",
    re.IGNORECASE,
)


def classify_kernel(name: str) -> str:
    """Classify a CUDA kernel name into one of the M9 breakdown categories."""
    # Inductor names fused pointwise/reduction Triton kernels after adjacent ops
    # (e.g. ``triton_poi_fused__to_copy_add_all_reduce_...`` or ``..._scaled_dot_product_...``);
    # classify those as quant/dequant or elementwise before NCCL / attention matching.
    if _INDUCTOR_TRITON_FUSED_RE.match(name):
        if _INDUCTOR_QUANT_RE.search(name):
            return "quant_dequant"
        return "norm_rope_act_elem"
    if _NCCL_RE.search(name):
        return "comm_nccl"
    if _ATTENTION_RE.search(name):
        return "attention"
    if _INT8_GEMM_RE.search(name):
        return "gemm_int8"
    if _BF16_GEMM_RE.search(name):
        return "gemm_bf16"
    if _QUANT_RE.search(name):
        return "quant_dequant"
    if _ELEM_RE.search(name):
        return "norm_rope_act_elem"
    return "other"


def merge_intervals(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping [start, end] integer intervals and return sorted disjoint spans."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def union_duration_ns(intervals: Iterable[Tuple[int, int]]) -> int:
    return sum(end - start for start, end in merge_intervals(intervals))


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def _has_table(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def _load_strings(conn: sqlite3.Connection) -> Dict[int, str]:
    if not _has_table(conn, "StringIds"):
        return {}
    return {int(row[0]): str(row[1]) for row in conn.execute("SELECT id, value FROM StringIds")}


def _load_nvtx_ranges(conn: sqlite3.Connection, strings: Dict[int, str]) -> List[dict]:
    if not _has_table(conn, "NVTX_EVENTS"):
        return []
    cols = _table_columns(conn, "NVTX_EVENTS")
    text_expr = "text" if "text" in cols else "NULL"
    text_id_expr = "textId" if "textId" in cols else "NULL"
    tid_expr = "globalTid" if "globalTid" in cols else "0"
    query = (
        f"SELECT start, end, {tid_expr}, {text_expr}, {text_id_expr} "
        "FROM NVTX_EVENTS WHERE end IS NOT NULL AND end > start ORDER BY start"
    )
    ranges = []
    for start, end, tid, text, text_id in conn.execute(query):
        label = text if text else strings.get(text_id, "")
        if label:
            ranges.append({"start": int(start), "end": int(end), "globalTid": int(tid or 0), "text": str(label)})
    return ranges


def _load_kernels(conn: sqlite3.Connection, strings: Dict[int, str]) -> List[dict]:
    if not _has_table(conn, "CUPTI_ACTIVITY_KIND_KERNEL"):
        return []
    cols = _table_columns(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
    demangled_expr = "demangledName" if "demangledName" in cols else "NULL"
    short_expr = "shortName" if "shortName" in cols else "NULL"
    corr_expr = "correlationId" if "correlationId" in cols else "NULL"
    dev_expr = "deviceId" if "deviceId" in cols else "0"
    stream_expr = "streamId" if "streamId" in cols else "0"
    pid_expr = "globalPid" if "globalPid" in cols else "NULL"
    query = (
        f"SELECT start, end, {dev_expr}, {stream_expr}, {corr_expr}, {pid_expr}, {demangled_expr}, {short_expr} "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end > start ORDER BY start"
    )
    kernels = []
    for start, end, dev_id, stream_id, corr_id, global_pid, demangled_id, short_id in conn.execute(query):
        name = strings.get(demangled_id) or strings.get(short_id) or f"kernel_{short_id or demangled_id}"
        kernels.append(
            {
                "start": int(start),
                "end": int(end),
                "deviceId": int(dev_id),
                "streamId": int(stream_id),
                "correlationId": int(corr_id) if corr_id is not None else None,
                "globalPid": int(global_pid) if global_pid is not None else None,
                "name": name,
                "category": classify_kernel(name),
            }
        )
    return kernels


def _same_process(global_tid: int, global_pid: Optional[int]) -> bool:
    """Match an NVTX/Runtime globalTid against a kernel globalPid across nsys versions."""
    if global_pid is None or global_tid == 0:
        return True
    return global_pid == (global_tid & ~0xFFFFFF) or global_pid == (global_tid >> 24) or global_pid == global_tid


def _load_runtime_rows(conn: sqlite3.Connection) -> List[Tuple[int, int, int, int]]:
    """Return (globalTid, start, end, correlationId) sorted by start."""
    if not _has_table(conn, "CUPTI_ACTIVITY_KIND_RUNTIME"):
        return []
    cols = _table_columns(conn, "CUPTI_ACTIVITY_KIND_RUNTIME")
    if not {"start", "end", "correlationId"}.issubset(cols):
        return []
    tid_expr = "globalTid" if "globalTid" in cols else "0"
    rows = conn.execute(
        f"SELECT {tid_expr}, start, end, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start"
    ).fetchall()
    return [(int(tid or 0), int(s), int(e), int(c)) for tid, s, e, c in rows if c is not None]


def _summarize_kernel_set(kernels: Sequence[dict], clip: Optional[Tuple[int, int]] = None) -> dict:
    """Compute exact 1D interval-union breakdown and per-category sums for a set of kernels."""
    clipped: List[Tuple[int, int, str, str]] = []
    for k in kernels:
        s, e = k["start"], k["end"]
        if clip is not None:
            s = max(s, clip[0])
            e = min(e, clip[1])
        if e > s:
            clipped.append((s, e, k["category"], k["name"]))

    if not clipped:
        return {
            "kernel_count": 0,
            "gpu_wall_ms": 0.0,
            "gpu_busy_ms": 0.0,
            "idle_gap_ms": 0.0,
            "compute_union_ms": 0.0,
            "comm_union_ms": 0.0,
            "overlap_ms": 0.0,
            "comm_exposed_ms": 0.0,
            "overlap_ratio": 0.0,
            "categories_sum_ms": {cat: 0.0 for cat in CATEGORIES},
            "categories_union_ms": {cat: 0.0 for cat in CATEGORIES},
            "categories_share_of_wall": {cat: 0.0 for cat in CATEGORIES},
            "kernel_totals_ns": {},
        }

    wall_ns = max(e for _, e, _, _ in clipped) - min(s for s, _, _, _ in clipped)
    busy_ns = union_duration_ns((s, e) for s, e, _, _ in clipped)
    compute_ns = union_duration_ns((s, e) for s, e, cat, _ in clipped if cat != "comm_nccl")
    comm_ns = union_duration_ns((s, e) for s, e, cat, _ in clipped if cat == "comm_nccl")
    overlap_ns = max(0, compute_ns + comm_ns - busy_ns)
    comm_exposed_ns = max(0, comm_ns - overlap_ns)
    idle_ns = max(0, wall_ns - busy_ns)

    by_cat_intervals: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    by_cat_sum_ns: Dict[str, int] = defaultdict(int)
    kernel_totals: Dict[str, List[int]] = {}
    for s, e, cat, name in clipped:
        dur = e - s
        by_cat_intervals[cat].append((s, e))
        by_cat_sum_ns[cat] += dur
        entry = kernel_totals.get(name)
        if entry is None:
            kernel_totals[name] = [dur, 1, cat]
        else:
            entry[0] += dur
            entry[1] += 1

    cat_sum_ms = {cat: by_cat_sum_ns[cat] / 1e6 for cat in CATEGORIES}
    cat_union_ms = {cat: union_duration_ns(by_cat_intervals[cat]) / 1e6 for cat in CATEGORIES}
    wall_ms = wall_ns / 1e6
    cat_share = {cat: (cat_union_ms[cat] / wall_ms if wall_ms > 0 else 0.0) for cat in CATEGORIES}

    return {
        "kernel_count": len(clipped),
        "gpu_wall_ms": wall_ms,
        "gpu_busy_ms": busy_ns / 1e6,
        "idle_gap_ms": idle_ns / 1e6,
        "compute_union_ms": compute_ns / 1e6,
        "comm_union_ms": comm_ns / 1e6,
        "overlap_ms": overlap_ns / 1e6,
        "comm_exposed_ms": comm_exposed_ns / 1e6,
        "overlap_ratio": (overlap_ns / comm_ns) if comm_ns > 0 else 0.0,
        "categories_sum_ms": cat_sum_ms,
        "categories_union_ms": cat_union_ms,
        "categories_share_of_wall": cat_share,
        "kernel_totals_ns": kernel_totals,
    }


def _extract_call_kernels(
    nvtx_range: dict,
    runtime_by_tid: Dict[int, List[Tuple[int, int, int]]],
    kernels_by_corr: Dict[int, List[dict]],
    kernels_by_dev: Dict[int, List[dict]],
) -> Dict[int, Tuple[List[dict], Tuple[int, int]]]:
    """Resolve GPU kernels belonging to one CPU NVTX forward range, grouped by deviceId."""
    tid = nvtx_range["globalTid"]
    n_start, n_end = nvtx_range["start"], nvtx_range["end"]

    correlated_by_dev: Dict[int, List[dict]] = defaultdict(list)
    for r_start, r_end, corr_id in runtime_by_tid.get(tid, ()):
        if r_end < n_start:
            continue
        if r_start > n_end:
            break
        for k in kernels_by_corr.get(corr_id, ()):
            if _same_process(tid, k["globalPid"]):
                correlated_by_dev[k["deviceId"]].append(k)

    result: Dict[int, Tuple[List[dict], Tuple[int, int]]] = {}
    if correlated_by_dev:
        for dev_id, corr_kernels in correlated_by_dev.items():
            gpu_start = min(k["start"] for k in corr_kernels)
            gpu_end = max(k["end"] for k in corr_kernels)
            seen = {id(k) for k in corr_kernels}
            merged_kernels = list(corr_kernels)
            # Also capture concurrent NCCL/helper-thread kernels on the same device inside the call's GPU span.
            for k in kernels_by_dev.get(dev_id, ()):
                if k["end"] <= gpu_start:
                    continue
                if k["start"] >= gpu_end:
                    break
                if _same_process(tid, k["globalPid"]) and id(k) not in seen:
                    merged_kernels.append(k)
                    seen.add(id(k))
            result[dev_id] = (merged_kernels, (gpu_start, gpu_end))
        return result

    # Fallback when CUPTI_ACTIVITY_KIND_RUNTIME is absent: match GPU intervals overlapping the NVTX span.
    for dev_id, dev_kernels in kernels_by_dev.items():
        matched = [
            k for k in dev_kernels if _same_process(tid, k["globalPid"]) and k["end"] > n_start and k["start"] < n_end
        ]
        if matched:
            result[dev_id] = (matched, (n_start, n_end))
    return result


def analyze_sqlite(sqlite_path: Path, *, label: Optional[str] = None, top_k: int = 30) -> dict:
    """Analyze one Nsight Systems SQLite database and return a structured breakdown dict."""
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        strings = _load_strings(conn)
        nvtx_ranges = _load_nvtx_ranges(conn, strings)
        kernels = _load_kernels(conn, strings)
        runtime_rows = _load_runtime_rows(conn)
    finally:
        conn.close()

    runtime_by_tid: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for tid, s, e, corr_id in runtime_rows:
        runtime_by_tid[tid].append((s, e, corr_id))

    kernels_by_corr: Dict[int, List[dict]] = defaultdict(list)
    kernels_by_dev: Dict[int, List[dict]] = defaultdict(list)
    for k in kernels:
        if k["correlationId"] is not None:
            kernels_by_corr[k["correlationId"]].append(k)
        kernels_by_dev[k["deviceId"]].append(k)

    case_ranges = [r for r in nvtx_ranges if r["text"].startswith("case:")]
    component_ranges = [r for r in nvtx_ranges if r["text"] in {"transformer", "transformer_2"}]

    def _case_for_range(r: dict) -> str:
        # Match enclosing case:<name> on the same thread first, then any thread by timestamp.
        for cr in case_ranges:
            if cr["globalTid"] == r["globalTid"] and cr["start"] <= r["start"] and r["end"] <= cr["end"]:
                return cr["text"][len("case:") :]
        for cr in case_ranges:
            if cr["start"] <= r["start"] and r["end"] <= cr["end"]:
                return cr["text"][len("case:") :]
        return label or sqlite_path.stem

    grouped_calls: Dict[Tuple[str, str, int], List[dict]] = defaultdict(list)
    for comp_range in component_ranges:
        case_name = _case_for_range(comp_range)
        comp_name = comp_range["text"]
        per_dev = _extract_call_kernels(comp_range, runtime_by_tid, kernels_by_corr, kernels_by_dev)
        for dev_id, (call_kernels, clip) in per_dev.items():
            grouped_calls[(case_name, comp_name, dev_id)].append(_summarize_kernel_set(call_kernels, clip=clip))

    # Also summarize full trace per device when no NVTX transformer ranges were captured.
    full_device_summary = {}
    for dev_id, dev_kernels in sorted(kernels_by_dev.items()):
        s = _summarize_kernel_set(dev_kernels)
        s.pop("kernel_totals_ns", None)
        full_device_summary[str(dev_id)] = s

    cases_out: Dict[str, dict] = {}
    for (case_name, comp_name, dev_id), call_list in sorted(grouped_calls.items()):
        case_bucket = cases_out.setdefault(case_name, {"components": {}})
        comp_bucket = case_bucket["components"].setdefault(comp_name, {"devices": {}})

        # Aggregate raw kernel totals across all calls of this (case, component, device).
        agg_kernels: Dict[str, List[object]] = {}
        for call in call_list:
            for kname, (dur_ns, cnt, cat) in call["kernel_totals_ns"].items():
                if kname not in agg_kernels:
                    agg_kernels[kname] = [dur_ns, cnt, cat]
                else:
                    agg_kernels[kname][0] += dur_ns
                    agg_kernels[kname][1] += cnt

        num_calls = len(call_list)
        top_kernels = [
            {
                "name": kname,
                "category": str(cat),
                "calls_total": int(cnt),
                "total_ms": dur_ns / 1e6,
                "ms_per_dit_call": (dur_ns / 1e6) / num_calls,
            }
            for kname, (dur_ns, cnt, cat) in sorted(agg_kernels.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        ]

        scalar_keys = (
            "gpu_wall_ms",
            "gpu_busy_ms",
            "idle_gap_ms",
            "compute_union_ms",
            "comm_union_ms",
            "overlap_ms",
            "comm_exposed_ms",
            "overlap_ratio",
        )
        median_metrics = {key: statistics.median(c[key] for c in call_list) for key in scalar_keys}
        mean_metrics = {key: statistics.fmean(c[key] for c in call_list) for key in scalar_keys}
        cat_union_median = {
            cat: statistics.median(c["categories_union_ms"][cat] for c in call_list) for cat in CATEGORIES
        }
        cat_sum_median = {cat: statistics.median(c["categories_sum_ms"][cat] for c in call_list) for cat in CATEGORIES}
        wall_med = median_metrics["gpu_wall_ms"]
        cat_share_of_wall = {cat: (cat_union_median[cat] / wall_med if wall_med > 0 else 0.0) for cat in CATEGORIES}

        comp_bucket["devices"][str(dev_id)] = {
            "num_calls": num_calls,
            "per_call_median": {
                **median_metrics,
                "categories_union_ms": cat_union_median,
                "categories_sum_ms": cat_sum_median,
                "categories_share_of_wall": cat_share_of_wall,
            },
            "per_call_mean": mean_metrics,
            "calls_gpu_wall_ms": [round(c["gpu_wall_ms"], 3) for c in call_list],
            "top_kernels": top_kernels,
        }

    return {
        "source": label or sqlite_path.name,
        "total_kernels": len(kernels),
        "nvtx_case_ranges": sorted({r["text"][len("case:") :] for r in case_ranges}),
        "nvtx_component_range_count": len(component_ranges),
        "cases": cases_out,
        "full_device_summary": full_device_summary,
    }


def render_markdown(reports: Sequence[dict]) -> str:
    """Render a concise Markdown summary table across one or more analyzed traces."""
    lines = [
        "# M9 Nsight Systems Kernel & Overlap Breakdown",
        "",
        "单位均为单次 DiT forward call 的中位数（ms）；CFG 串行（TP2）下单步耗时 = 2 × call，CFG 并行（CFG2）下单步耗时 = 1 × call。",
        "",
        "## 1. 按 Case / Expert / GPU 拆解（ms / DiT call）",
        "",
        "| Source | Case | Component | GPU | Calls | Wall | Busy | Idle | Compute | Comm | Overlap | Exposed Comm | Overlap % | GEMM BF16 | GEMM INT8 | Attn | Quant/Dequant | Elem/Norm | Other |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rep in reports:
        src = rep["source"]
        for case_name, case_data in rep["cases"].items():
            for comp_name, comp_data in case_data["components"].items():
                for dev_id, dev_data in comp_data["devices"].items():
                    m = dev_data["per_call_median"]
                    cu = m["categories_union_ms"]
                    lines.append(
                        f"| {src} | {case_name} | {comp_name} | {dev_id} | {dev_data['num_calls']} "
                        f"| {m['gpu_wall_ms']:.1f} | {m['gpu_busy_ms']:.1f} | {m['idle_gap_ms']:.1f} "
                        f"| {m['compute_union_ms']:.1f} | {m['comm_union_ms']:.1f} | {m['overlap_ms']:.1f} "
                        f"| {m['comm_exposed_ms']:.1f} | {m['overlap_ratio'] * 100:.1f}% "
                        f"| {cu['gemm_bf16']:.1f} | {cu['gemm_int8']:.1f} | {cu['attention']:.1f} "
                        f"| {cu['quant_dequant']:.1f} | {cu['norm_rope_act_elem']:.1f} | {cu['other']:.1f} |"
                    )

    lines.extend(["", "## 2. 各配置 Top-15 GPU Kernel（取 GPU 0 / 首卡 `transformer`）", ""])
    for rep in reports:
        src = rep["source"]
        for case_name, case_data in rep["cases"].items():
            comp_data = case_data["components"].get("transformer")
            if not comp_data or not comp_data["devices"]:
                continue
            first_dev = sorted(comp_data["devices"].keys())[0]
            dev_data = comp_data["devices"][first_dev]
            lines.append(f"### {src} / {case_name} (`transformer`, GPU {first_dev}, {dev_data['num_calls']} calls)")
            lines.append("")
            lines.append("| # | Category | ms / call | Calls | Kernel |")
            lines.append("|---:|---|---:|---:|---|")
            for idx, item in enumerate(dev_data["top_kernels"][:15], start=1):
                safe_name = item["name"].replace("|", "\\|")
                if len(safe_name) > 100:
                    safe_name = safe_name[:97] + "..."
                lines.append(
                    f"| {idx} | {item['category']} | {item['ms_per_dit_call']:.2f} | {item['calls_total']} | `{safe_name}` |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Nsight Systems SQLite exports for Wan2.2 M9 profiling.")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more SQLite paths (optionally prefixed with LABEL=PATH for readable report names).",
    )
    parser.add_argument("--json-out", type=Path, help="Write structured JSON report to this path.")
    parser.add_argument("--md-out", type=Path, help="Write Markdown tables to this path.")
    parser.add_argument("--top-k", type=int, default=30, help="Number of top raw kernels to keep in JSON per device.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    reports = []
    for raw in args.inputs:
        if "=" in raw and not Path(raw).exists():
            label, path_str = raw.split("=", 1)
        else:
            label, path_str = None, raw
        reports.append(analyze_sqlite(Path(path_str), label=label, top_k=args.top_k))

    md = render_markdown(reports)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"traces": reports}, indent=2))
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md)
    else:
        print(md)


if __name__ == "__main__":
    main()
