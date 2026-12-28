---
trigger: always_on
---

# Mandatory Pipeline Progress Tracking Rule

Every agent and developer working in `ops-ada2-framework` MUST keep the shared visual Pipeline Progress Dashboard up to date as a single source of truth:

- **Structured ledger**: `progress/pipeline_status.json`
- **Visual HTML dashboard**: `reports/Ascend950_算子介入Pipeline进度看板.html`
- **Updater CLI**: `python3 harness/update_progress.py`

## 7-Node Standard Pipeline (`S1` → `S7`)
1. `gap_audit` (**S1**): Gap audit vs framework baseline on Ascend 950
2. `single_op_bench` (**S2**): Ascend 950 L2-Flush P50 + ACLGraph + FP32 Golden benchmark
3. `framework_integrate` (**S3**): Community-standard integration + UTs + Lint
4. `pr_submitted` (**S4**): Upstream PR opened (Step 1 Opt-in Ready or Draft)
5. `e2e_verify` (**S5**): Real model E2E KL consistency + accuracy (`evalscope`) + serving throughput
6. `community_review` (**S6**): Maintainer review addressed & Step 2 default switch
7. `pr_merged` (**S7**): Upstream PR merged to main

## Required Agent Behavior
- **On starting a new operator task**: register it via `python3 harness/update_progress.py --add-task <id> ...` (or mark its next node `in_progress`).
- **Immediately after completing or blocking any pipeline node**: update `progress/pipeline_status.json` and regenerate `reports/Ascend950_算子介入Pipeline进度看板.html` using `harness/update_progress.py --task <id> --stage <key> --status <done|in_progress|blocked> --evidence "<measured facts>" --next-action "<next step>"`.
- Never hand-edit the generated HTML directly; always update via `harness/update_progress.py` so JSON and HTML stay 100% consistent across teammates and Git commits.
