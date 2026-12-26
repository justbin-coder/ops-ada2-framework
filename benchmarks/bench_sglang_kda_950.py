#!/usr/bin/env python3
"""Ascend 950 (A5) Single-Op Benchmark: SGLang KDA & CausalConv1d vs fla_npu (Ascend C).

用途：
  在昇腾 950 真机上，使用 GLM-5.3-Flash (TP8) 与 Kimi-K3.1-Pro (TP8) 的真实模型 Shape，
  对比 SGLang 当前默认 Triton / sgl_kernel_npu 路径 与 flash-linear-attention-npu (fla_npu)
  Ascend C 算子的：
    1. 数值精度（max_abs_err / rel_l2 / cosine_similarity）
    2. 纯 Device Kernel 耗时（torch.npu.Event）
    3. Host+Device 端到端下发耗时（wall-clock，真实反映多 Triton 小核调度开销）
    4. ACLGraph 图捕获兼容性（torch.npu.graph Capture + Replay）

用法示例（在 950 容器内运行）：
  python benchmarks/bench_sglang_kda_950.py --model glm5 --ops all --warmup 10 --iters 50 --check-graph
  python benchmarks/bench_sglang_kda_950.py --model kimi --ops decode,prefill,conv_update
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
from dataclasses import asdict, dataclass
from typing import Callable

import torch

try:
    import torch_npu  # noqa: F401
except ImportError as exc:
    raise RuntimeError(
        "本脚本必须在昇腾 Ascend 950 (torch_npu) 环境中运行。"
    ) from exc


def _ensure_sglang_kernels_importable() -> None:
    """允许在未装全 sglang 前端依赖的精简 950 容器中直接导入 sglang.kernels.*."""
    try:
        import sglang  # noqa: F401
        return
    except ModuleNotFoundError:
        for p in sys.path:
            pkg_dir = os.path.join(p, "sglang")
            if os.path.isdir(os.path.join(pkg_dir, "kernels")):
                pkg = types.ModuleType("sglang")
                pkg.__path__ = [pkg_dir]
                sys.modules["sglang"] = pkg
                return


MODEL_PRESETS = {
    # GLM-5.3-Flash: 34层 KDA, num_heads=64, head_dim=128, conv_k=4, TP8 -> local_heads=8
    "glm5": {
        "name": "GLM-5.3-Flash (TP8)",
        "num_heads": 8,
        "head_dim": 128,
        "conv_k": 4,
        "lower_bound": -5.0,
        "decode_batches": [1, 8, 32, 64, 128],
        "prefill_lens": [512, 2048, 8192, 16384],
    },
    # Kimi-K3.1-Pro: 69层 KDA, num_heads=96, head_dim=128, conv_k=4, TP8 -> local_heads=12
    "kimi": {
        "name": "Kimi-K3.1-Pro (TP8)",
        "num_heads": 12,
        "head_dim": 128,
        "conv_k": 4,
        "lower_bound": -5.0,
        "decode_batches": [1, 8, 32, 64, 128],
        "prefill_lens": [512, 2048, 8192, 16384],
    },
}


@dataclass
class BenchResult:
    op: str
    model: str
    case: str
    baseline_name: str
    candidate_name: str
    base_dev_us: float
    cand_dev_us: float
    dev_speedup: float
    base_wall_us: float
    cand_wall_us: float
    wall_speedup: float
    max_abs_err: float
    cos_sim: float
    graph_ok: str


def check_accuracy(ref: torch.Tensor, cand: torch.Tensor) -> tuple[float, float]:
    a = ref.float().reshape(-1)
    b = cand.float().reshape(-1)
    max_abs = float((a - b).abs().max().item())
    cos = float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    return max_abs, cos


def measure_fn(fn: Callable[[], None], warmup: int, iters: int) -> tuple[float, float]:
    """返回 (device_event_us, wall_clock_us)."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    start_ev = torch.npu.Event(enable_timing=True)
    end_ev = torch.npu.Event(enable_timing=True)

    t0 = time.perf_counter()
    start_ev.record()
    for _ in range(iters):
        fn()
    end_ev.record()
    torch.npu.synchronize()
    t1 = time.perf_counter()

    dev_us = start_ev.elapsed_time(end_ev) * 1000.0 / iters
    wall_us = (t1 - t0) * 1e6 / iters
    return dev_us, wall_us


def check_aclgraph(fn: Callable[[], None]) -> str:
    """验证算子在 torch.npu.graph 下能否完成 Capture + Replay."""
    try:
        # 预热一次确保 workspace / JIT 初始化完成
        fn()
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            fn()
        for _ in range(5):
            g.replay()
        torch.npu.synchronize()
        return "PASS"
    except Exception as exc:  # noqa: BLE001
        return f"FAIL({type(exc).__name__}: {str(exc)[:60]})"


def bench_kda_decode(cfg: dict, warmup: int, iters: int, do_graph: bool) -> list[BenchResult]:
    """对比 SGLang Triton decode (fused_sigmoid_gating_delta_rule_update) vs fla_npu.recurrent_kda."""
    from fla_npu.ops.ascendc import recurrent_kda
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    H = cfg["num_heads"]
    D = cfg["head_dim"]
    lower_bound = cfg["lower_bound"]
    scale = D**-0.5
    results: list[BenchResult] = []

    for B in cfg["decode_batches"]:
        num_slots = max(B * 2, 256)
        q = torch.randn((B, 1, H, D), dtype=torch.bfloat16, device="npu")
        k = torch.randn((B, 1, H, D), dtype=torch.bfloat16, device="npu")
        v = torch.randn((B, 1, H, D), dtype=torch.bfloat16, device="npu")
        raw_g = torch.randn((B, 1, H, D), dtype=torch.bfloat16, device="npu")
        raw_b = torch.randn((B, 1, H), dtype=torch.bfloat16, device="npu")
        beta_sig = torch.sigmoid(raw_b.float()).to(torch.bfloat16)

        A_log = torch.randn((H,), dtype=torch.float32, device="npu")
        dt_bias = torch.randn((H * D,), dtype=torch.float32, device="npu")
        cu_seqlens = torch.arange(0, B + 1, dtype=torch.int32, device="npu")
        # 模拟 SGLang 真实非连续间接寻址 state pool
        state_indices = torch.randperm(num_slots, dtype=torch.int32, device="npu")[:B].contiguous()

        state_init = torch.randn((num_slots, H, D, D), dtype=torch.float32, device="npu") * 0.05
        state_base = state_init.clone()
        state_cand = state_init.clone()

        def run_base():
            return fused_sigmoid_gating_delta_rule_update(
                A_log=A_log,
                a=raw_g.reshape(1, B, H, D),
                dt_bias=dt_bias.reshape(H, D),
                softplus_beta=1.0,
                softplus_threshold=20.0,
                q=q.reshape(1, B, H, D),
                k=k.reshape(1, B, H, D),
                v=v.reshape(1, B, H, D),
                b=raw_b.reshape(B, H),
                initial_state_source=state_base,
                initial_state_indices=state_indices,
                scale=scale,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
                is_kda=True,
                lower_bound=lower_bound,
            )

        def run_cand():
            out, _ = recurrent_kda(
                q.reshape(1, B, H, D),
                k.reshape(1, B, H, D),
                v.reshape(1, B, H, D),
                raw_g.reshape(1, B, H, D),
                beta_sig.reshape(1, B, H),
                state_cand,
                cu_seqlens=cu_seqlens,
                ssm_state_indices=state_indices,
                A_log=A_log,
                dt_bias=dt_bias,
                layout="BSND",
                scale=scale,
                output_final_state=False,
                inplace_final_state=True,
                state_v_first=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=False,
                allow_neg_eigval=False,
                safe_gate=lower_bound is not None,
                lower_bound=lower_bound,
            )
            return out

        out_base = run_base()
        out_cand = run_cand()
        torch.npu.synchronize()
        max_abs, cos = check_accuracy(out_base.reshape(B, H, D), out_cand.reshape(B, H, D))

        base_dev, base_wall = measure_fn(run_base, warmup, iters)
        cand_dev, cand_wall = measure_fn(run_cand, warmup, iters)
        g_status = check_aclgraph(run_cand) if do_graph else "SKIP"

        results.append(
            BenchResult(
                op="kda_decode",
                model=cfg["name"],
                case=f"B={B},H={H},D={D}",
                baseline_name="sglang.triton.fused_sigmoid_gating",
                candidate_name="fla_npu.ascendc.recurrent_kda",
                base_dev_us=base_dev,
                cand_dev_us=cand_dev,
                dev_speedup=base_dev / max(cand_dev, 1e-6),
                base_wall_us=base_wall,
                cand_wall_us=cand_wall,
                wall_speedup=base_wall / max(cand_wall, 1e-6),
                max_abs_err=max_abs,
                cos_sim=cos,
                graph_ok=g_status,
            )
        )
    return results


def bench_kda_prefill(cfg: dict, warmup: int, iters: int, do_graph: bool) -> list[BenchResult]:
    """对比 SGLang 拷贝的 Triton chunk_kda（含17子核）vs fla_npu.chunk_kda_fwd (+ l2norm_fwd)."""
    from fla_npu.ops.ascendc import chunk_kda_fwd
    from fla_npu.ops.triton import l2norm_fwd
    from sglang.kernels.ops.attention.fla.kda import chunk_kda

    H = cfg["num_heads"]
    D = cfg["head_dim"]
    lower_bound = cfg["lower_bound"]
    scale = D**-0.5
    chunk_size = 64
    results: list[BenchResult] = []

    for T in cfg["prefill_lens"]:
        q = torch.randn((1, T, H, D), dtype=torch.bfloat16, device="npu")
        k = torch.randn((1, T, H, D), dtype=torch.bfloat16, device="npu")
        v = torch.randn((1, T, H, D), dtype=torch.bfloat16, device="npu")
        raw_g = torch.randn((1, T, H, D), dtype=torch.bfloat16, device="npu")
        beta = torch.sigmoid(torch.randn((1, T, H), dtype=torch.float32, device="npu")).to(
            torch.bfloat16
        )
        A_log = torch.randn((H,), dtype=torch.float32, device="npu")
        dt_bias = torch.randn((H * D,), dtype=torch.float32, device="npu")
        cu_seqlens_t = torch.tensor([0, T], dtype=torch.int32, device="npu")
        cu_seqlens_py = [0, T]
        num_chunks = math.ceil(T / chunk_size)
        chunk_indices_py = [x for c in range(num_chunks) for x in (0, c)]
        init_state = torch.zeros((1, H, D, D), dtype=torch.float32, device="npu")

        v_base = v.clone()
        s_base = init_state.clone()
        s_idx_base = torch.tensor([0], dtype=torch.int32, device="npu")

        def run_base():
            # 注意: SGLang chunk_kda 会原地覆写 v (o=v)，精度校验必须独立拷贝 v_base
            res = chunk_kda(
                q=q,
                k=k,
                v=v_base,
                g=raw_g,
                beta=beta,
                initial_state=s_base,
                initial_state_indices=s_idx_base,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens_t,
                A_log=A_log,
                dt_bias=dt_bias.reshape(H, D),
                lower_bound=lower_bound,
                beta_is_raw=False,
            )
            return res[0] if isinstance(res, tuple) else res

        def run_cand():
            qn = l2norm_fwd(q)
            kn = l2norm_fwd(k)
            if isinstance(qn, tuple):
                qn = qn[0]
            if isinstance(kn, tuple):
                kn = kn[0]
            out, _, *_ = chunk_kda_fwd(
                qn,
                kn,
                v,
                raw_g,
                beta,
                scale,
                chunk_size,
                layout="BSND",
                initial_state=init_state,
                output_final_state=True,
                cu_seqlens=cu_seqlens_py,
                chunk_indices=chunk_indices_py,
                safe_gate=lower_bound is not None,
                lower_bound=lower_bound,
                use_gate_in_kernel=True,
                A_log=A_log,
                dt_bias=dt_bias,
                disable_recompute=False,
                return_intermediate_states=False,
                state_v_first=True,
            )
            return out

        out_base = run_base()
        out_cand = run_cand()
        torch.npu.synchronize()
        max_abs, cos = check_accuracy(out_base, out_cand)

        base_dev, base_wall = measure_fn(run_base, warmup, iters)
        cand_dev, cand_wall = measure_fn(run_cand, warmup, iters)
        g_status = "N/A(Prefill)" if not do_graph else check_aclgraph(run_cand)

        results.append(
            BenchResult(
                op="kda_prefill",
                model=cfg["name"],
                case=f"T={T},H={H},D={D},C={chunk_size}",
                baseline_name="sglang.triton.chunk_kda",
                candidate_name="fla_npu.ascendc.chunk_kda_fwd",
                base_dev_us=base_dev,
                cand_dev_us=cand_dev,
                dev_speedup=base_dev / max(cand_dev, 1e-6),
                base_wall_us=base_wall,
                cand_wall_us=cand_wall,
                wall_speedup=base_wall / max(cand_wall, 1e-6),
                max_abs_err=max_abs,
                cos_sim=cos,
                graph_ok=g_status,
            )
        )
    return results


def _load_sgl_npu_conv1d_update():
    """加载 SGLang NPU 当前默认 Triton causal_conv1d_update 实现."""
    try:
        from sgl_kernel_npu.operators.mamba import causal_conv1d_update

        return causal_conv1d_update
    except Exception:  # noqa: BLE001
        pass
    try:
        from sgl_kernel_npu.mamba.causal_conv1d import causal_conv1d_update_npu

        return causal_conv1d_update_npu
    except Exception:  # noqa: BLE001
        pass
    import importlib.util
    import os

    cand_paths = [
        "/workspace/sgl-kernel-npu-py/sgl_kernel_npu/sgl_kernel_npu/mamba/causal_conv1d.py",
        "/workspace/sgl-kernel-npu-py/sgl_kernel_npu/sgl_kernel_npu/operators/mamba/causal_conv1d.py",
    ]
    for p in cand_paths:
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("_sgl_npu_conv1d", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "causal_conv1d_update_npu"):
                return mod.causal_conv1d_update_npu
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    return causal_conv1d_update


def bench_conv1d_update(cfg: dict, warmup: int, iters: int, do_graph: bool) -> list[BenchResult]:
    """对比 sgl_kernel_npu Triton causal_conv1d_update vs fla_npu.causal_conv1d_update."""
    from fla_npu.ops.ascendc import causal_conv1d_update

    causal_conv1d_update_npu = _load_sgl_npu_conv1d_update()

    # GLM-5 / Kimi KDA 卷积通道 = 3 * H_local * D (Q+K+V)
    dim = 3 * cfg["num_heads"] * cfg["head_dim"]
    W = cfg["conv_k"]
    results: list[BenchResult] = []

    for B in cfg["decode_batches"]:
        num_slots = max(B * 2, 256)
        x = torch.randn((B, dim), dtype=torch.bfloat16, device="npu")
        # SGLang 权重为 (dim, W); fla_npu AscendC 权重为 (W, dim)
        weight_dw = torch.randn((dim, W), dtype=torch.bfloat16, device="npu")
        weight_wd = weight_dw.transpose(0, 1).contiguous()
        cache_indices = torch.randperm(num_slots, dtype=torch.int32, device="npu")[:B].contiguous()
        q_start_loc = torch.arange(0, B + 1, dtype=torch.int32, device="npu")

        # SGLang state: (num_slots, dim, W-1); fla_npu state: (num_slots, W-1, dim)
        state_base_init = torch.randn((num_slots, dim, W - 1), dtype=torch.bfloat16, device="npu") * 0.1
        state_cand_init = state_base_init.transpose(1, 2).contiguous()

        state_base = state_base_init.clone()
        state_cand = state_cand_init.clone()
        out_cand_buf = torch.empty_like(x)

        def run_base():
            return causal_conv1d_update_npu(
                x,
                state_base,
                weight_dw,
                bias=None,
                activation="silu",
                conv_state_indices=cache_indices,
            )

        def run_cand():
            return causal_conv1d_update(
                x,
                state_cand,
                weight_wd,
                bias=None,
                activation="silu",
                conv_state_indices=cache_indices,
                query_start_loc=q_start_loc,
                null_block_id=-1,
                out=out_cand_buf,
            )

        out_base = run_base()
        out_cand = run_cand()
        torch.npu.synchronize()
        max_abs, cos = check_accuracy(out_base, out_cand)

        base_dev, base_wall = measure_fn(run_base, warmup, iters)
        cand_dev, cand_wall = measure_fn(run_cand, warmup, iters)
        g_status = check_aclgraph(run_cand) if do_graph else "SKIP"

        results.append(
            BenchResult(
                op="conv1d_update",
                model=cfg["name"],
                case=f"B={B},D={dim},W={W}",
                baseline_name="sgl_kernel_npu.triton.conv1d_update",
                candidate_name="fla_npu.ascendc.causal_conv1d_update",
                base_dev_us=base_dev,
                cand_dev_us=cand_dev,
                dev_speedup=base_dev / max(cand_dev, 1e-6),
                base_wall_us=base_wall,
                cand_wall_us=cand_wall,
                wall_speedup=base_wall / max(cand_wall, 1e-6),
                max_abs_err=max_abs,
                cos_sim=cos,
                graph_ok=g_status,
            )
        )
    return results


def bench_conv1d_prefill(cfg: dict, warmup: int, iters: int, do_graph: bool) -> list[BenchResult]:
    """对比 SGLang Triton causal_conv1d_fn vs fla_npu.causal_conv1d_fn."""
    from fla_npu.ops.ascendc import causal_conv1d_fn as fla_conv1d_fn
    from sglang.kernels.ops.mamba.causal_conv1d_triton import (
        causal_conv1d_fn as sgl_conv1d_fn,
    )

    dim = 3 * cfg["num_heads"] * cfg["head_dim"]
    W = cfg["conv_k"]
    results: list[BenchResult] = []

    for T in cfg["prefill_lens"]:
        x_td = torch.randn((T, dim), dtype=torch.bfloat16, device="npu")
        x_dt = x_td.transpose(0, 1).contiguous()
        weight_dw = torch.randn((dim, W), dtype=torch.bfloat16, device="npu")
        weight_wd = weight_dw.transpose(0, 1).contiguous()
        q_start_loc = torch.tensor([0, T], dtype=torch.int32, device="npu")
        cache_indices = torch.tensor([0], dtype=torch.int32, device="npu")
        has_init = torch.tensor([False], dtype=torch.bool, device="npu")
        state_base = torch.zeros((4, W - 1, dim), dtype=torch.bfloat16, device="npu")
        state_cand = torch.zeros((4, W - 1, dim), dtype=torch.bfloat16, device="npu")

        def run_base():
            out_dt = sgl_conv1d_fn(
                x_dt,
                weight_dw,
                bias=None,
                activation="silu",
                conv_states=state_base.transpose(-1, -2),
                has_initial_state=has_init,
                cache_indices=cache_indices,
                query_start_loc=q_start_loc,
                seq_lens_cpu=[T],
            )
            return out_dt.transpose(0, 1)

        def run_cand():
            return fla_conv1d_fn(
                x_td,
                weight_wd,
                None,
                conv_states=state_cand,
                query_start_loc=q_start_loc,
                cache_indices=cache_indices,
                has_initial_state=has_init,
                activation="silu",
                pad_slot_id=-1,
                null_block_id=-1,
            )

        out_base = run_base()
        out_cand = run_cand()
        torch.npu.synchronize()
        max_abs, cos = check_accuracy(out_base, out_cand)

        base_dev, base_wall = measure_fn(run_base, warmup, iters)
        cand_dev, cand_wall = measure_fn(run_cand, warmup, iters)
        g_status = "N/A(Prefill)" if not do_graph else check_aclgraph(run_cand)

        results.append(
            BenchResult(
                op="conv1d_prefill",
                model=cfg["name"],
                case=f"T={T},D={dim},W={W}",
                baseline_name="sglang.triton.causal_conv1d_fn",
                candidate_name="fla_npu.ascendc.causal_conv1d_fn",
                base_dev_us=base_dev,
                cand_dev_us=cand_dev,
                dev_speedup=base_dev / max(cand_dev, 1e-6),
                base_wall_us=base_wall,
                cand_wall_us=cand_wall,
                wall_speedup=base_wall / max(cand_wall, 1e-6),
                max_abs_err=max_abs,
                cos_sim=cos,
                graph_ok=g_status,
            )
        )
    return results


def print_table(results: list[BenchResult]) -> None:
    hdr = (
        f"{'Op':<14} | {'Case':<22} | {'BaseDev(us)':>11} | {'CandDev(us)':>11} | "
        f"{'DevSpd':>7} | {'BaseWall':>10} | {'CandWall':>10} | {'WallSpd':>7} | "
        f"{'MaxAbs':>8} | {'CosSim':>8} | {'ACLGraph'}"
    )
    print("\n" + "=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{r.op:<14} | {r.case:<22} | {r.base_dev_us:>11.1f} | {r.cand_dev_us:>11.1f} | "
            f"{r.dev_speedup:>6.2f}x | {r.base_wall_us:>10.1f} | {r.cand_wall_us:>10.1f} | "
            f"{r.wall_speedup:>6.2f}x | {r.max_abs_err:>8.2e} | {r.cos_sim:>8.6f} | {r.graph_ok}"
        )
    print("=" * len(hdr))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend 950 SGLang KDA/Conv1d vs fla_npu Benchmark")
    parser.add_argument("--model", choices=["glm5", "kimi"], default="glm5")
    parser.add_argument("--ops", default="all", help="all 或逗号分隔: decode,prefill,conv_update,conv_prefill")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--check-graph", action="store_true", help="验证 ACLGraph Capture+Replay")
    parser.add_argument("--output-json", default="", help="可选：保存原始评测结果到 JSON")
    args = parser.parse_args()

    _ensure_sglang_kernels_importable()
    cfg = MODEL_PRESETS[args.model]
    selected = {"decode", "prefill", "conv_update", "conv_prefill"} if args.ops == "all" else set(args.ops.split(","))
    print(f"[Ascend 950 Benchmark] Device={torch_npu.npu.get_device_name(0)} | Model={cfg['name']} | Ops={sorted(selected)}")

    all_results: list[BenchResult] = []
    for name, fn in [
        ("decode", bench_kda_decode),
        ("prefill", bench_kda_prefill),
        ("conv_update", bench_conv1d_update),
        ("conv_prefill", bench_conv1d_prefill),
    ]:
        if name not in selected:
            continue
        try:
            res = fn(cfg, args.warmup, args.iters, args.check_graph)
            all_results.extend(res)
            print_table(res)
            sys.stdout.flush()
        except Exception as exc:  # noqa: BLE001
            import traceback

            print(f"\n[ERROR in {name}]: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in all_results], f, indent=2, ensure_ascii=False)
        print(f"Saved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
