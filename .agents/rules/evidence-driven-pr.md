---
trigger: always_on
---

# Evidence-Driven Operator Replacement & PR Admission Rules

1. **No Blind Replacement**:
   - Before editing any framework code, benchmark the third-party operator vs the framework's ACTUAL current Ascend 950 operator on real target-model shapes (`configs/target_models.yaml`).
   - Reject any variant that is slower than baseline (e.g. unfused `chunk_size=64` KDA at `0.68x-0.86x` for `T>=2048`) or breaks ACLGraph capture.
2. **Standard Benchmark Protocol (Single-Op & E2E Equal-Token Discipline)**:
   - Single-op: Use `harness/bench_runner.py` with **256 MB L2 cache flush + 21-trial P50 median (Eager)** AND **ACLGraph (`torch.npu.NPUGraph`) replay P50**.
   - Zero D2H Sync in Hot Paths: Never pass device tensors to APIs that internally call `.cpu().tolist()`, and **never call `tensor.nonzero()` in per-layer NPU forward paths** (`aclnnNonzero` executes `EXEC_NPU_CMD_SYNC`, breaking both async pipelining and ACLGraph capture); use fixed-shape masked scatter/writeback instead.
   - E2E A/B Serving: Never embed the backend/mode name (e.g. `baseline` vs `fla_npu`) into benchmark prompt salts — tokenizer length differences silently skew input token counts. Always use mode-agnostic fixed-format salts and enforce `assert in_tokens_base == in_tokens_cand` in analysis scripts.
3. **Dual Accuracy Oracle & Two-Way Regression**:
   - Verify BOTH output tensors AND mutated state/KV-cache tensors against (a) an independent pure-PyTorch FP32 golden oracle AND (b) the framework's existing reference kernel using `configs/tolerances.yaml`.
   - Whenever shared metadata or dispatch paths (`init_forward_metadata`, `ForwardMetadata`, `LinearAttnKernelBase`) are modified — including when addressing PR review comments — MUST re-verify **BOTH the Baseline path AND the Candidate path** end-to-end (catching non-inheriting platform classes like `_AscendKDAExtendKernel`).
4. **Clean Upstream PR Hygiene**:
   - Always work on a feature branch rebased onto latest `origin/main` in a personal fork.
   - Pass the target framework's own test anti-pattern lint, `.claude/rules/` (including `no-getattr-defensive.md` in SGLang), & CI registration validator before pushing.
   - When refreshing E2E benchmark numbers on an open PR, prefer editing the existing verification comment in-place (`PATCH`) rather than spamming duplicate update comments.
   - Never embed tokens (`ghp_*`, `gho_*`, `ms-*`), internal IPs, or local absolute paths into commits or PR descriptions.
