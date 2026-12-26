---
name: sglang-op-integrate
description: Integrate a validated Ascend 950 third-party operator into SGLang following SGLang's official community standards (kernel-organization, write-sglang-test, is_npu_arch35 gating, soft optional imports, and NPU CI registration).
---

# Stage 3a: SGLang Community-Standard Operator Integration

## Prerequisites
- Stage 2 (`op-bench-950`) PASSED with saved Ascend 950 P50 + accuracy JSON.
- Target worktree initialized via `harness/workspace_init.py --framework sglang --branch feat/npu-<op>`.

## Procedure
1. **Read Upstream SGLang Skills First**:
   - Read `<worktree>/.agents/skills/kernel-organization/SKILL.md` and `<worktree>/.agents/skills/write-sglang-test/SKILL.md`.
2. **Choose Exact Placement**:
   - External linear-attention library wrappers live in `python/sglang/srt/layers/attention/linear/kernels/` (inheriting `LinearAttnKernelBase`).
   - NPU-specific backend overrides live in `python/sglang/srt/hardware_backend/npu/`.
   - Register backend enum in `utils.py`, CLI choice in `arg_groups/choices.py`, auto-selection in `selection.py` / `attention_hook.py` / `platforms/npu.py`.
3. **Enforce Safety Contracts**:
   - Lazy optional import (`try ... except ImportError`) with clean fallback.
   - Gate Ascend 950-only fast paths with `is_npu_arch35()`.
   - Preserve explicit CLI overrides and `--enable-deterministic-inference`.
   - Avoid per-layer D2H syncs (use host metadata like `extend_seq_lens_cpu`).
4. **Add Real NPU Correctness Test**:
   - Place in `test/registered/attention/` (or `test/registered/kernels/ops/<group>/`), inherit `CustomTestCase`, register with `register_npu_ci(est_time=<measured>, suite="extra-a-test-npu")`.
   - Verify with `scripts/lint/check_test_anti_patterns.py`, `ci_register.collect_tests`, existing unit tests, and real Ascend 950 execution.
