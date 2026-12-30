# ops-ada2-framework — Agent Execution Rules

This repository standardizes adapting Ascend 950 (`arch35`) third-party operator libraries (`flashinfer-ascend`, `flash-attention-npu`, `flash-linear-attention-npu`) into inference frameworks (`sglang`, `vllm-ascend`).

## Core Non-Negotiable Principles

1. **Evidence-Driven Replacement Only**:
   - Never replace an operator without real Ascend 950 hardware measurements proving a net win (typically `>= 1.10x` P50 latency speedup on production shapes under L2-cache flush and/or ACLGraph replay), accuracy compliance, and ACLGraph capture safety.
   - Explicitly exclude CANN passthrough wrappers (e.g., `backend="cann"` in `flashinfer-ascend`), training backward ops, non-950 (`arch22`-only) ops, and deprecated sunset ops.
2. **Community-Standard Integration & Four-Gate PR Admission**:
   - Always follow `.agents/rules/framework-pr-admission.md` (and `docs/框架合入标准与整网E2E验证指南.md`) for SGLang & vLLM-Ascend's 4 PR admission gates: **G1** Architecture/CI hygiene, **G2** Single-op Golden accuracy + L2-flush/ACLGraph perf, **G3** Model E2E accuracy + Prefill/Decode KL consistency, and **G4** Model E2E TTFT/TPOT/throughput.
   - Default-path replacement PRs MUST pass G1–G4 before marking Ready; if model weights are not yet mounted, open as **Draft** (or land Opt-in first) and explicitly track G3/G4 as pending.
   - Always read the target framework's own `.agents/skills/` AND `.claude/rules/` (e.g. `sglang/.agents/skills/{kernel-organization,write-sglang-test,kl-consistency-test}` + `sglang/.claude/rules/{no-getattr-defensive.md,unit-test-admission.md,kernel-benchmark.md}`, or `vllm-ascend/.agents/skills/`) before modifying framework code; for Ascend 950 multi-card SGLang real-weight deployment & E2E A/B runs, read `.agents/skills/sglang-npu-950-deploy/SKILL.md` (and cross-reference `cannbot-skills` for low-level CANN/ACLGraph/profiling triage).
   - Third-party Ascend packages MUST be optional soft imports with automatic fallback and strict chip gating (`is_npu_arch35()` for Ascend 950-only kernels).
   - Respect explicit CLI overrides (e.g. `--linear-attn-*-backend triton`) and deterministic-inference flags.
3. **Zero Hardcoded Secrets or Host State**:
   - Never commit machine IPs, container names, model weight paths, or GitHub tokens (`ghp_*`). Machine config lives strictly in gitignored `configs/machines.local.yaml`; GitHub auth uses `gh auth login` or runtime `GITHUB_TOKEN`.
   - Framework checkouts live strictly under gitignored `workspaces/` using personal forks (`origin`) + upstream (`upstream`) + per-PR `git worktree` branches.
4. **Hardware Isolation**:
   - Always check NPU card health (`npu-smi info`) before running jobs; never touch unhealthy/critical cards or other users' containers.
5. **Mandatory Pipeline Progress Tracking**:
   - Follow `.agents/rules/progress-tracking.md`: after completing or starting any pipeline node (`S1` Gap Audit → `S7` PR Merged), always run `python3 harness/update_progress.py --task <id> --stage <key> --status <status> --evidence "<measured facts>"` to update `progress/pipeline_status.json` and regenerate `reports/Ascend950_算子介入Pipeline进度看板.html`.
