---
name: vllm-op-integrate
description: Integrate a validated Ascend 950 third-party operator into vLLM-Ascend following vLLM-Ascend community standards (vllm_ascend/ops, AscendConfig switches, SoC gating, optional imports, and NPU tests).
---

# Stage 3b: vLLM-Ascend Community-Standard Operator Integration

## Prerequisites
- Stage 2 (`op-bench-950`) PASSED with saved Ascend 950 P50 + accuracy JSON.
- Target worktree initialized via `harness/workspace_init.py --framework vllm-ascend --branch feat/npu-<op>`.

## Procedure
1. **Read Upstream vLLM-Ascend Skills First**:
   - Read `<worktree>/.agents/skills/pr-review/SKILL.md` (and any local testing guides).
2. **Follow vLLM-Ascend Layering**:
   - Place operator wrappers under `vllm_ascend/ops/` or `vllm_ascend/attention/`.
   - Use soft optional imports (`try ... except ImportError`) and explicit Ascend 950 SoC checks (`is_ascend_950` / platform capability).
   - Expose clear toggle/routing in `AscendConfig` with safe fallback to official CANN/TorchNPU ops.
   - For JIT kernels (`catlass_dsl` / `tilelang`), add warmup hooks during model runner warmup so first-request latency is unaffected.
3. **Tests & Verification**:
   - Add CPU-safe mock/contract unit tests under `tests/ut/` (for non-NPU CI) AND real Ascend 950 accuracy + ACLGraph tests under `tests/e2e/` or `tests/singlecard/`.
   - Run `pytest` on both existing affected tests and new tests on Ascend 950.
