---
name: op-bench-950
description: Run standardized Ascend 950 single-operator accuracy, L2-cache-flushed P50 latency, and ACLGraph capture/replay benchmarks comparing a third-party Ascend op against the framework's current baseline op.
---

# Stage 2: Standardized Ascend 950 Single-Op Benchmark & Accuracy Gate

## Goal
Generate reproducible, community-standard single-op evidence on real Ascend 950 hardware before writing any framework integration code.

## Procedure
1. **Load Spec & Shapes**:
   - Read the target `specs/<task>.yaml`, `configs/target_models.yaml`, `configs/tolerances.yaml`, and `configs/machines.local.yaml`.
2. **Verify Exact Baseline & Input/Output Contracts**:
   - Check in-place mutations (e.g. SGLang `chunk_kda` mutating `v` in place), layout differences (`BSND` vs `BNSD`, `state_v_first`, `(dim, W)` vs `(W, dim)`), and strides (4D vs 3D gate tensors).
3. **Run Dual Accuracy Gate** (`harness/accuracy_gate.py`):
   - Compare candidate vs (a) independent pure-PyTorch FP32 golden oracle AND (b) framework baseline across normal shapes, varlen multi-sequence, non-zero initial states, non-contiguous cache indices, `-1` padding slots, and multi-layer strided state views.
4. **Run Standard Performance Benchmark** (`harness/bench_runner.py`):
   - Execute on Ascend 950 via `harness/remote_exec.py`:
     - **Eager mode**: 256 MB L2 cache flush before each timed kernel, 21 trials → P50 median & IQR.
     - **ACLGraph mode**: capture inside `torch.npu.NPUGraph()`, 21 trials replay → P50 median & IQR.
   - Watch for hidden D2H syncs (`.cpu().tolist()`) that break `NPUGraph` capture!
5. **Gate Decision**:
   - **PASS (`speedup >= min_speedup_p50`, accuracy PASS, ACLGraph PASS)**: save JSON to `benchmarks/results/` and proceed to integration.
   - **FAIL**: do NOT replace; file a structured issue with exact 950 shapes and P50 traces back to the third-party operator repo.
