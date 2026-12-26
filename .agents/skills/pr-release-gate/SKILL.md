---
name: pr-release-gate
description: Finalize an operator integration PR with E2E/KL verification, clean rebase onto upstream main, PR description generation from measured 950 JSON, secret scan, and push/PR creation via user fork.
---

# Stage 4: E2E Verification, PR Packaging & Upstream Submission Gate

## Procedure
1. **Pre-Push Verification Checklist**:
   - All existing affected unit tests PASS.
   - New Ascend 950 accuracy (Golden + baseline) & ACLGraph tests PASS.
   - Framework lint (`check_test_anti_patterns.py`, `git diff --check`, formatting) PASS.
   - Secret scan: verify zero tokens (`ghp_*`), zero hardcoded internal IPs, zero local paths in `git diff`.
2. **E2E & KL Consistency (when target weights are available)**:
   - Run baseline vs candidate server on Ascend 950; collect TTFT, TPOT/ITL, throughput, `msprof` kernel breakdown, and Prefill-vs-Decode KL consistency.
   - If target model weights are not yet mounted, mark the PR as **Draft** and explicitly note pending E2E results in the PR body.
3. **Render PR Description**:
   - Use `harness/pr_builder.py --spec specs/<task>.yaml --bench benchmarks/results/<result>.json` conforming to the target repo's `.github/PULL_REQUEST_TEMPLATE.md` and title rules (e.g. `[Feat] [NPU] attention: ...`).
4. **Rebase, Push & Open PR**:
   - Rebase cleanly onto `origin/main` (synced with `upstream/main`).
   - Push to personal fork (`origin`) using `gh` or transient auth (never persist tokens in `.git/config`).
   - Open Draft/Ready PR and update `reports/Ascend950_三方算子仓全景API与框架调用Gap总览表.{md,csv,html}` with the live PR number.
