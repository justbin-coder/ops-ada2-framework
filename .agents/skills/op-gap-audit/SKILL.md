---
name: op-gap-audit
description: Audit externally available Ascend 950 APIs across flashinfer-ascend, flash-attention-npu, and flash-linear-attention-npu, cross-reference CUDA vs Ascend 950 calls in vLLM-Ascend and SGLang, and refresh the Master Gap Matrix.
---

# Stage 1: Operator Inventory & Framework Call Gap Audit

## Goal
Produce an accurate, source-verified inventory of Ascend 950 (`arch35`) third-party operator APIs and identify high-ROI uncalled operators in `vllm-ascend` and `sglang`.

## Procedure
1. **Sync Operator Repos & Frameworks** (shallow fetch latest `main`):
   - `flashinfer-ascend` (`docs/operators/README.md`, `docs/backends/overview.md`)
   - `flash-attention-npu` (`README.md`, `flash_attn_npu_3`, `flash_attn_npu_4`)
   - `flash-linear-attention-npu` (`docs/op_list.md`, `fla_npu/ops/ascendc/`)
   - `vllm-ascend` & `sglang` (plus `sgl-kernel-npu`)
2. **Classify Strictly Before Counting**:
   - **Native Inference Pool**: self-implemented `ascendc` / `catlass_dsl` / `tilelang` / `triton` forward kernels supporting `Ascend950`.
   - **Exclude from Perf Replacement**: `backend="cann"` passthrough wrappers, training `*_bwd`/`*_grad` ops, `arch22`-only ops, deprecated sunset ops, and tiny-envelope verification kernels (`M/N/K <= 256`).
3. **Trace Actual NPU Runtime Call Sites**:
   - Do not assume NPU runs the shared GPU path! Inspect platform overrides (`sglang/srt/hardware_backend/npu/`, `vllm_ascend/ops/`, `vllm_ascend/attention/`) to identify the TRUE Ascend 950 baseline operator.
4. **Prioritize & Update Reports**:
   - Assign `P0 / P1 / P2 / Skip` by `(950 maturity × target-model FLOP/latency share × baseline weakness × ACLGraph safety)`.
   - Update `reports/Ascend950_三方算子仓全景API与框架调用Gap总览表.{md,csv}` and `reports/Ascend950_算子全景与调用Gap排期总览.html`.
