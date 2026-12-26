---
trigger: always_on
---

# Evidence-Driven Operator Replacement & PR Admission Rules

1. **No Blind Replacement**:
   - Before editing any framework code, benchmark the third-party operator vs the framework's ACTUAL current Ascend 950 operator on real target-model shapes (`configs/target_models.yaml`).
   - Reject any variant that is slower than baseline (e.g. unfused `chunk_size=64` KDA at `0.68x-0.86x` for `T>=2048`) or breaks ACLGraph capture.
2. **Standard Benchmark Protocol**:
   - Use `harness/bench_runner.py`: **256 MB L2 cache flush + 21-trial P50 median (Eager)** AND **ACLGraph (`torch.npu.NPUGraph`) replay P50**.
   - Never pass device tensors to APIs that internally call `.cpu().tolist()` during graph capture; pass host-side metadata (e.g. `extend_seq_lens_cpu`) to stay zero-D2H-sync.
3. **Dual Accuracy Oracle**:
   - Verify BOTH output tensors AND mutated state/KV-cache tensors against (a) an independent pure-PyTorch FP32 golden oracle AND (b) the framework's existing reference kernel using `configs/tolerances.yaml`.
4. **Clean Upstream PR Hygiene**:
   - Always work on a feature branch rebased onto latest `origin/main` in a personal fork.
   - Pass the target framework's own test anti-pattern lint & CI registration validator before pushing.
   - Never embed tokens (`ghp_*`), internal IPs, or local absolute paths into commits or PR descriptions.
