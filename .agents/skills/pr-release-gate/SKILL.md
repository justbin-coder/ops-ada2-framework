---
name: pr-release-gate
description: Finalize an operator integration PR with E2E/KL verification, clean rebase onto upstream main, PR description generation from measured 950 JSON, secret scan, and push/PR creation via user fork.
---

# Stage 4: E2E Verification, PR Packaging & Upstream Submission Gate

## Procedure
0. **Check Four-Gate Admission Policy** (`.agents/rules/framework-pr-admission.md`):
   - **G1 + G2** are mandatory for ALL PRs (Draft & Ready).
   - **G3 (Model E2E Accuracy + KL Consistency)** and **G4 (Model E2E Performance)** are mandatory before marking any **default-path replacement PR** Ready for Review. If weights are unavailable, keep as **Draft** (soliciting maintainer feedback on placement, CLI/default policy, and CI wheel packaging) OR scope as an **Opt-in Ready PR** first.
1. **Pre-Push Verification Checklist (G1 & G2)**:
   - All existing affected unit tests PASS.
   - New Ascend 950 accuracy (Golden + baseline) & ACLGraph tests PASS.
   - Framework lint (`check_test_anti_patterns.py`, `git diff --check`, formatting) PASS.
   - Secret scan: verify zero tokens (`ghp_*`), zero hardcoded internal IPs, zero local paths in `git diff`.
2. **Model E2E Accuracy, KL Consistency & Performance (G3 & G4)**:
   - **Accuracy (SGLang)**: run `evalscope` via `TestNpuAccuracyTestCaseBase` (`ACCURACY_TOLERANCE=0.99`, GSM8K ±3 / AIME ±2) comparing baseline (`--linear-attn-*-backend triton`) vs candidate (`fla_npu`).
   - **State Consistency (MANDATORY for stateful KDA/GDN/Mamba/Conv1d)**: run `sglang.test.kl_test_utils.KLDivergenceMixin` (`max_samples=32, max_new_tokens=512`) across `match`, `match_prefill_cache_hit`, and `match_decode_cache_hit`.
   - **Performance**: run A/B serving benchmark (`server-traffic` / `aisbench` / `bench_serving`) collecting TTFT, TPOT/ITL, throughput, peak NPU HBM, and `msprof` kernel breakdown.
   - If target model weights are not yet mounted, open as **Draft** and explicitly list G3/G4 pending checklist and maintainer review questions in the PR body.
3. **Render PR Description**:
   - Use `harness/pr_builder.py --spec specs/<task>.yaml --bench benchmarks/results/<result>.json` conforming to the target repo's `.github/PULL_REQUEST_TEMPLATE.md` and title rules (e.g. `[Feat] [NPU] attention: ...`).
4. **Rebase, Push & Open PR**:
   - Rebase cleanly onto `origin/main` (synced with `upstream/main`).
   - Push to personal fork (`origin`) using `gh` or transient auth (never persist tokens in `.git/config`).
   - Open Draft/Ready PR and update `reports/Ascend950_三方算子仓全景API与框架调用Gap总览表.{md,csv,html}` with the live PR number.
