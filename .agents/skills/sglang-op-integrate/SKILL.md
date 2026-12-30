---
name: sglang-op-integrate
description: Integrate a validated Ascend 950 third-party operator into SGLang following SGLang's official community standards (kernel-organization, write-sglang-test, is_npu_arch35 gating, soft optional imports, and NPU CI registration).
---

# Stage 3a: SGLang Community-Standard Operator Integration

## Prerequisites
- Stage 2 (`op-bench-950`) PASSED with saved Ascend 950 P50 + accuracy JSON.
- Target worktree initialized via `harness/workspace_init.py --framework sglang --branch feat/npu-<op>`.

## Procedure
1. **Read Upstream SGLang Skills & Rules First**:
   - Read `<worktree>/.agents/skills/kernel-organization/SKILL.md` and `<worktree>/.agents/skills/write-sglang-test/SKILL.md`.
   - Read `<worktree>/.claude/rules/{no-getattr-defensive.md,unit-test-admission.md,kernel-benchmark.md,modify-component-must-read.md}` before writing any code or test.
2. **Choose Exact Placement**:
   - External linear-attention library wrappers live in `python/sglang/srt/layers/attention/linear/kernels/` (inheriting `LinearAttnKernelBase`).
   - NPU-specific backend overrides live in `python/sglang/srt/hardware_backend/npu/`.
   - Register backend enum in `utils.py` and CLI choice in `arg_groups/choices.py` (for Step 1 Opt-in PRs, keep default selection unchanged; only wire auto-selection in `selection.py` / `attention_hook.py` / `platforms/npu.py` in Step 2 after G3+G4 E2E proof).
3. **Enforce Ascend 950 Safety & Performance Contracts**:
   - Lazy optional import (`try ... except ImportError`) with clean fallback.
   - Gate Ascend 950-only fast paths with `is_npu_arch35()`.
   - Preserve explicit CLI overrides and `--enable-deterministic-inference`.
   - **Zero Per-Layer D2H Sync (CRITICAL)**:
     - **NEVER call `tensor.nonzero()` in per-layer NPU forward/writeback paths** — upstream `torch_npu` executes `EXEC_NPU_CMD_SYNC(aclnnNonzero)`, causing 1 host-device sync per layer (34×/forward on GLM-5.3-Flash) and breaking extend ACLGraph capture. Use fixed-shape masked writeback (e.g. snapshot slot 0 → `index_copy_` with `clamp_min(0)` → `torch.where` slot 0 selection/restore) covering `-1`, real slot `0`, and mixed orderings (`[0, 2, -1]` / `[-1, 0, 2]`).
     - Compute host-side sequence metadata (e.g. `ForwardMetadata.cu_seqlens_cpu`) **once per forward** in `init_forward_metadata()` rather than rebuilding lists in every layer, and disable redundant device-side casts (`wants_int64_query_start_loc = False`) when host metadata is preferred.
   - **Strict Field Declaration (No Over-Defensive `getattr`)**:
     - When adding a flag to `LinearAttnKernelBase` (e.g. `wants_host_cu_seqlens`), explicitly declare it on **every non-inheriting platform kernel class** (e.g. `_AscendKDAExtendKernel` in `ascend_kda_backend.py`) per SGLang's `no-getattr-defensive.md`, and always run **both Baseline and Candidate** regression checks.
4. **Add Real NPU Correctness & Graph-Safety Test**:
   - Place in `test/registered/attention/` (or `test/registered/kernels/ops/<group>/`), inherit `CustomTestCase`, register with `register_npu_ci(est_time=<measured>, suite="extra-a-test-npu")`.
   - Include: FP32 Golden + Triton parity, non-contiguous/padded (`-1`) & real slot `0` writeback, `torch.Tensor.nonzero` zero-call assertion on extend, and **both decode and fused extend `torch.npu.NPUGraph` capture/replay** (`atol=1e-4`).
   - Verify with `scripts/lint/check_test_anti_patterns.py`, `ci_register.collect_tests`, existing NPU unit tests (`test_npu_ascend_kda_backend.py`), and real Ascend 950 execution.
