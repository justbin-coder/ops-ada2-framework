---
name: vllm-op-integrate
description: Integrate a validated Ascend 950 third-party operator into vLLM-Ascend following vLLM-Ascend community standards (operator_quality_bar, bash format.sh ci, CPU UT, A5 test_config.yaml, release_notes, JIT recompilation assessment).
---

# Stage 3b: vLLM-Ascend Community-Standard Operator Integration

## Prerequisites
- Stage 2 (`op-bench-950`) PASSED with Ascend 950 P50 + accuracy JSON matching `vllm_ascend_operator_quality_bar` in `configs/tolerances.yaml`.
- Target worktree initialized via `harness/workspace_init.py --framework vllm-ascend --branch feat/npu-<op>`.

## Procedure
1. **Read Upstream vLLM-Ascend Guidelines First**:
   - Read `<worktree>/AGENTS.md`, `<worktree>/tests/AGENTS.md`, and `<worktree>/docs/source/developer_guide/contribution/operator_quality_bar.md`.
2. **Follow vLLM-Ascend Architecture & `torch.compile` Contract**:
   - Expose a single public Python wrapper under `vllm_ascend/ops/` (or `vllm_ascend/attention/`); callers must never launch/compile kernels directly.
   - Use soft optional imports (`try ... except ImportError`) and explicit Ascend 950 (A5) SoC gating, preserving cross-device A2/A3 compatibility via fallback.
   - Expose clean routing/toggle in `AscendConfig` (follow Path A Opt-in first if E2E weights are pending).
   - If routed through `torch.compile`, provide op schema, `FakeTensor` implementation, and mutation declarations.
   - For JIT kernels (`catlass_dsl` / `tilelang` / `triton`), implement warmup hooks matching runtime compile keys and document white-box + black-box recompilation risk.
3. **Tests & Dual CI Registration**:
   - **CPU-only Unit Tests** (mirror path `vllm_ascend/x.py -> tests/ut/test_x.py`, `unittest` style, table-driven `subTest`, no redundant mock-only tests): MUST pass via `TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut`.
   - **Ascend 950 E2E / Operator Tests**: verify exact match on index/int outputs, successive-invocation state mutation, and `operator_quality_bar.md` dual float condition (≥99% within `atol + rtol*|golden|` AND `max_err <= max(fixed_limit, 32*ULP_1.0)`).
   - If adding a test file under `tests/e2e/pull_request/`:
     - Add runtime entry to `.github/workflows/configs/estimated_times.yaml`;
     - For A5/950-only tests, add A5 `runner_mapping` entry to `.github/workflows/configs/test_config.yaml` with comment explaining why A5 is required.
4. **Mandatory Pre-PR Checklist (`vllm-ascend/AGENTS.md`)**:
   - Run `bash format.sh ci`.
   - Decide explicitly on Release Note (`release_notes/fragments/<PR>.yaml` vs `No — <reason>`).
   - Fill `.github/PULL_REQUEST_TEMPLATE.md` with three-step reasoning (`Purpose` / `Implementation` / `Architecture`), per-chip (A3 vs A5) results, and JIT recompilation assessment.
   - Note: vLLM-Ascend CI is **comment-driven**; after opening PR, check bot comments for the required trigger command / maintainer label.
