"""Community-standard Ascend 950 KDA microbenchmark (L2 cache flush + 21-trial P50 + Eager & ACLGraph).

Follows SGLang's official KDA benchmark methodology
(``test/registered/kernels/benchmark/attention/bench_kimi_k3_kda_decode.py``):
  - Explicit L2 cache flush buffer (256 MB) before each timed kernel in eager mode
  - 21 independent trials -> report P50 (median) + IQR (P75 - P25) in microseconds
  - Both Eager mode and ACLGraph (``torch.npu.NPUGraph``) replay steady-state timing
"""

import argparse
import json
import statistics
import sys
import types

import torch
import torch_npu  # noqa: F401


def _bootstrap_sglang(sglang_py_root: str) -> None:
    if sglang_py_root not in sys.path:
        sys.path.insert(0, sglang_py_root)
    if "sglang" not in sys.modules:
        pkg = types.ModuleType("sglang")
        pkg.__path__ = [f"{sglang_py_root}/sglang"]
        sys.modules["sglang"] = pkg


def _bench_eager_l2_flush(fn, flush_buf, *, warmup=10, trials=21, iters=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(trials):
        trial_us = 0.0
        for _ in range(iters):
            flush_buf.zero_()
            s, e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.npu.synchronize()
            trial_us += s.elapsed_time(e) * 1000.0
        samples.append(trial_us / iters)
    samples.sort()
    p50 = statistics.median(samples)
    q25 = samples[len(samples) // 4]
    q75 = samples[(3 * len(samples)) // 4]
    return {"p50_us": round(p50, 2), "iqr_us": round(q75 - q25, 2)}


def _bench_aclgraph(fn, *, warmup=10, trials=21, iters=30):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fn()
    for _ in range(warmup):
        graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(trials):
        s, e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            graph.replay()
        e.record()
        torch.npu.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0 / iters)
    samples.sort()
    p50 = statistics.median(samples)
    q25 = samples[len(samples) // 4]
    q75 = samples[(3 * len(samples)) // 4]
    return {"p50_us": round(p50, 2), "iqr_us": round(q75 - q25, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang-py", default="/workspace/sglang-py")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--batches", default="1,8,32,64,128")
    ap.add_argument("--seqlens", default="512,2048,8192")
    ap.add_argument("--trials", type=int, default=21)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    _bootstrap_sglang(args.sglang_py)
    from fla_npu.ops.ascendc import chunk_kda_fwd, recurrent_kda
    from sglang.kernels.ops.attention.fla.kda import chunk_kda
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    H, D = args.heads, args.dim
    flush_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device="npu")  # 256 MB
    A = torch.randn((H,), dtype=torch.float32, device="npu") * 0.2
    dt = torch.randn((H * D,), dtype=torch.float32, device="npu") * 0.1
    dt_2d = dt.reshape(H, D)

    report = {"heads": H, "dim": D, "trials": args.trials, "decode": [], "prefill": []}

    print(f"=== Standard Decode Benchmark (H={H}, D={D}, L2 flush + {args.trials}-trial P50) ===", flush=True)
    for B in [int(x) for x in args.batches.split(",") if x]:
        q = torch.randn((1, B, H, D), dtype=torch.bfloat16, device="npu") * 0.5
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        g = torch.randn_like(q)
        rb = torch.randn((1, B, H), dtype=torch.bfloat16, device="npu") * 0.5
        q_t = q.transpose(0, 1).contiguous()
        k_t = k.transpose(0, 1).contiguous()
        v_t = v.transpose(0, 1).contiguous()
        g_t = g.transpose(0, 1).contiguous()
        b_t = rb.transpose(0, 1).contiguous()
        p1 = torch.randn((B + 8, H, D, D), dtype=torch.float32, device="npu") * 0.05
        p2 = p1.clone()
        idx = torch.arange(B, dtype=torch.int32, device="npu")
        cu = torch.arange(B + 1, dtype=torch.int32, device="npu")

        base_fn = lambda: fused_sigmoid_gating_delta_rule_update(
            A_log=A, dt_bias=dt_2d, q=q, k=k, v=v, a=g, b=rb,
            initial_state_source=p1, initial_state_indices=idx, cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True, softplus_beta=1.0, softplus_threshold=20.0,
            is_kda=True, lower_bound=-5.0,
        )
        cand_fn = lambda: recurrent_kda(
            q=q_t, k=k_t, v=v_t, g=g_t, beta=b_t, A_log=A, dt_bias=dt,
            scale=D**-0.5, initial_state=p2, ssm_state_indices=idx,
            output_final_state=False, inplace_final_state=True,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
            state_v_first=True,
        )
        be = _bench_eager_l2_flush(base_fn, flush_buf, trials=args.trials, iters=5)
        ce = _bench_eager_l2_flush(cand_fn, flush_buf, trials=args.trials, iters=5)
        bg = _bench_aclgraph(base_fn, trials=args.trials, iters=30)
        cg = _bench_aclgraph(cand_fn, trials=args.trials, iters=30)
        row = {
            "batch": B,
            "eager_base_p50_us": be["p50_us"], "eager_cand_p50_us": ce["p50_us"],
            "eager_speedup": round(be["p50_us"] / ce["p50_us"], 2),
            "graph_base_p50_us": bg["p50_us"], "graph_cand_p50_us": cg["p50_us"],
            "graph_speedup": round(bg["p50_us"] / cg["p50_us"], 2),
        }
        report["decode"].append(row)
        print(
            f"B={B:3d} | Eager(L2-flush) P50: {be['p50_us']:6.1f} -> {ce['p50_us']:5.1f}us ({row['eager_speedup']:5.2f}x) "
            f"| ACLGraph P50: {bg['p50_us']:6.1f} -> {cg['p50_us']:5.1f}us ({row['graph_speedup']:5.2f}x)",
            flush=True,
        )

    print(f"=== Standard Prefill C=32 Fused Benchmark (H={H}, D={D}, L2 flush + {args.trials}-trial P50) ===", flush=True)
    for T in [int(x) for x in args.seqlens.split(",") if x]:
        q = torch.randn((1, T, H, D), dtype=torch.bfloat16, device="npu") * 0.5
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        vb = v.clone()
        g = torch.randn_like(q)
        rb = torch.randn((1, T, H), dtype=torch.bfloat16, device="npu") * 0.5
        s0 = torch.zeros((1, H, D, D), dtype=torch.float32, device="npu")
        cu32 = torch.tensor([0, T], dtype=torch.int32, device="npu")
        cu_list = [0, T]
        sidx = torch.tensor([0], dtype=torch.int32, device="npu")

        base_fn = lambda: chunk_kda(
            q=q, k=k, v=vb, g=g, beta=rb, initial_state=s0, initial_state_indices=sidx,
            use_qk_l2norm_in_kernel=True, cu_seqlens=cu32, A_log=A, dt_bias=dt_2d,
            lower_bound=-5.0, beta_is_raw=True,
        )
        cand_fn = lambda: chunk_kda_fwd(
            q, k, v, g, rb, D**-0.5, 32, layout="BSND",
            initial_state=s0, output_final_state=True, cu_seqlens=cu_list,
            safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False, use_exp2=True, A_log=A, dt_bias=dt,
            disable_recompute=False, return_intermediate_states=False, state_v_first=True,
        )
        be = _bench_eager_l2_flush(base_fn, flush_buf, warmup=5, trials=args.trials, iters=3)
        ce = _bench_eager_l2_flush(cand_fn, flush_buf, warmup=5, trials=args.trials, iters=3)
        cg = _bench_aclgraph(cand_fn, warmup=5, trials=args.trials, iters=10)
        row = {
            "T": T,
            "eager_base_p50_us": be["p50_us"], "eager_cand_p50_us": ce["p50_us"],
            "eager_speedup": round(be["p50_us"] / ce["p50_us"], 2),
            "graph_cand_p50_us": cg["p50_us"],
        }
        report["prefill"].append(row)
        print(
            f"T={T:5d} | Eager(L2-flush) P50: {be['p50_us']:7.1f} -> {ce['p50_us']:6.1f}us ({row['eager_speedup']:5.2f}x) "
            f"| cand ACLGraph P50: {cg['p50_us']:6.1f}us",
            flush=True,
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print("Saved:", args.out, flush=True)


if __name__ == "__main__":
    main()
