# ops-ada2-framework — Agent Execution Rules

This repository standardizes adapting Ascend 950 (`arch35`) third-party operator libraries (`flashinfer-ascend`, `flash-attention-npu`, `flash-linear-attention-npu`) into inference frameworks (`sglang`, `vllm-ascend`).

## Core Non-Negotiable Principles

1. **Evidence-Driven Replacement Only**:
   - Never replace an operator without real Ascend 950 hardware measurements proving a net win (typically `>= 1.10x` P50 latency speedup on production shapes under L2-cache flush and/or ACLGraph replay), accuracy compliance, and ACLGraph capture safety.
   - Explicitly exclude CANN passthrough wrappers (e.g., `backend="cann"` in `flashinfer-ascend`), training backward ops, non-950 (`arch22`-only) ops, and deprecated sunset ops.
2. **Community-Standard Integration**:
   - Always read the target framework's own `.agents/skills/` (e.g. `sglang/.agents/skills/{kernel-organization,write-sglang-test,kl-consistency-test}` or `vllm-ascend/.agents/skills/pr-review`) before modifying framework code.
   - Third-party Ascend packages MUST be optional soft imports with automatic fallback and strict chip gating (`is_npu_arch35()` for Ascend 950-only kernels).
   - Respect explicit CLI overrides (e.g. `--linear-attn-*-backend triton`) and deterministic-inference flags.
3. **Zero Hardcoded Secrets or Host State**:
   - Never commit machine IPs, container names, model weight paths, or GitHub tokens (`ghp_*`). Machine config lives strictly in gitignored `configs/machines.local.yaml`; GitHub auth uses `gh auth login` or runtime `GITHUB_TOKEN`.
   - Framework checkouts live strictly under gitignored `workspaces/` using personal forks (`origin`) + upstream (`upstream`) + per-PR `git worktree` branches.
4. **Hardware Isolation**:
   - Always check NPU card health (`npu-smi info`) before running jobs; never touch unhealthy/critical cards or other users' containers.
