---
trigger: always_on
---

# Target Framework PR Admission Standards (SGLang & vLLM-Ascend)

Any agent working in `ops-ada2-framework` MUST enforce the target framework's upstream PR admission gates before deciding whether to open a **Draft PR**, an **Opt-in Ready PR**, or a **Default-Path Replacement Ready PR**.

## 1. The Four Admission Gates

| Gate | Requirement | SGLang Canonical Tool / Standard | vLLM-Ascend Canonical Tool / Standard | Mandatory For |
|---|---|---|---|---|
| **G1. Architecture & Hygiene** | Soft optional import + automatic fallback, strict chip gating (`is_npu_arch35()` / SoC check), respect explicit CLI overrides & deterministic flags, pre-commit format, CI lint & test registration | `scripts/lint/check_test_anti_patterns.py`, `register_npu_ci`, `.github/PULL_REQUEST_TEMPLATE.md`, `.claude/rules/unit-test-admission.md` | `vllm_ascend/ops` placement, `AscendConfig` switch, `ruff`/pre-commit, `tests/ut/` + `tests/e2e/` | All PRs (Draft & Ready) |
| **G2. Single-Op Accuracy, Perf & Graph Safety** | Dual oracle (pure-PyTorch FP32 Golden + current baseline op), 256 MB L2-flush 21-trial P50 (Eager) + ACLGraph/NPUGraph capture & replay P50, zero D2H sync during capture | `harness/bench_runner.py`, `CustomTestCase`, `configs/tolerances.yaml` | `harness/bench_runner.py`, `pytest`, `configs/tolerances.yaml` | All PRs (Draft & Ready) |
| **G3. Model E2E Accuracy & State Consistency** | Real target model evaluation without regression + Prefill/Decode state consistency (CRITICAL for stateful linear attention: KDA / GDN / Mamba / Conv1d) | `evalscope` (`TestNpuAccuracyTestCaseBase`: `ACCURACY_TOLERANCE=0.99`, `gsm8k` ±3 / `aime25` ±2) **+** `sglang.test.kl_test_utils` (`KLDivergenceMixin`: `max_samples=32, max_new_tokens=512`, `match` + `prefill_cache_hit` + `decode_cache_hit`) | `vllm serve` + `lm-eval` / `evalscope` (GSM8K / MMLU / AIME parity vs baseline) + multi-turn / prefix-cache consistency | **Required for Default-Path Ready PR**; optional for Opt-in PR |
| **G4. Model E2E Performance & Memory** | Real target model serving benchmark proving single-op speedup translates to E2E TTFT / TPOT / Throughput gains without HBM regression or graph breaks | `test_npu_performance_utils` (`server-traffic` / `aisbench` / `bench_serving`) + `msprof` kernel breakdown | `vllm bench serve` / `aisbench` (TTFT, TPOT, ITL, throughput, peak HBM) + `msprof` | **Required for Default-Path Ready PR**; optional for Opt-in PR |

## 2. PR Lifecycle Policy (Draft vs Opt-in vs Default Replacement)

1. **Default-Path Replacement Ready PR** (changes default behavior on Ascend 950):
   - **MUST pass ALL 4 gates (G1 + G2 + G3 + G4)** with real Ascend 950 measurements attached to the PR description.
   - If target model weights are not yet mounted on the 950 host, the agent MUST open the PR as **Draft**, clearly list G3/G4 as pending checkboxes, and NEVER mark it Ready for Review silently.
2. **Two-Step Landing Pattern (Opt-in First → Default Later)**:
   - When E2E weights are delayed but G1 + G2 are green, maintainers often prefer landing an **Opt-in Ready PR** first (enabled only via explicit CLI flag, e.g. `--linear-attn-*-backend fla_npu`, zero default regression risk), followed by a tiny Default-Switch PR once G3 + G4 E2E evidence is collected.
3. **What a Draft PR MUST Ask Maintainers For**:
   - File placement & namespace alignment (`kernel-organization` / `vllm_ascend/ops`),
   - CLI / default-dispatch policy (whether to land as Opt-in first or switch 950 default directly),
   - Ascend 950 CI image & third-party wheel packaging plan (`flash-linear-attention-npu-a5`, `flash-attn-npu`, `flashinfer-ascend`),
   - Early code review on graph-capture mechanics (e.g. host-side `cu_seqlens` zero-D2H pattern).
