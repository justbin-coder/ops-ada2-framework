---
trigger: always_on
---

# Target Framework PR Admission Standards (SGLang & vLLM-Ascend — Separate Rules)

Any agent working in `ops-ada2-framework` MUST strictly follow the **specific target framework's** upstream PR admission standards — NEVER mix SGLang rules into a vLLM-Ascend PR or vice versa.

## 1. Shared Four-Gate Framework (G1–G4)

| Gate | Requirement | Mandatory For |
|---|---|---|
| **G1. Architecture & Hygiene** | Optional soft import + fallback, strict chip gating (A5/950), respect explicit CLI/config overrides, framework formatter, CI test registration & PR template compliance | All PRs (Draft & Ready) |
| **G2. Single-Op Accuracy, Perf & Graph Safety** | Independent reference/Golden + baseline parity, L2-flush P50 + ACLGraph/NPUGraph capture & replay safety, zero D2H sync during capture | All PRs (Draft & Ready) |
| **G3. Model E2E Accuracy & State Consistency** | Real target model evaluation without regression + state/prefix-cache consistency | **Required for Default-Path Ready PR**; optional for Opt-in PR |
| **G4. Model E2E Performance & Memory** | Real target model serving benchmark proving single-op speedup translates to E2E TTFT/TPOT/throughput without HBM/graph regression | **Required for Default-Path Ready PR**; optional for Opt-in PR |

---

## 2. SGLang Dedicated Standards (`sgl-project/sglang`)

1. **Before Coding**: Read `sglang/.agents/skills/{kernel-organization,write-sglang-test,kl-consistency-test}/SKILL.md` and `.claude/rules/unit-test-admission.md`.
2. **G1 Hygiene & CI**:
   - Strict `is_npu_arch35()` gating + soft optional imports + respect `--linear-attn-*-backend` & `--enable-deterministic-inference`.
   - Pass `scripts/lint/check_test_anti_patterns.py` + `sglang.test.ci.ci_register.collect_tests(...)` (`register_npu_ci`).
   - Follow `.github/PULL_REQUEST_TEMPLATE.md` and title format `[Type] [NPU] scope: title`.
3. **G2 Single-Op Accuracy & Perf**:
   - Pure-PyTorch FP32 Golden + `Triton` baseline (`atol=3e-2, rtol=3e-2`, rel-L2 `< 5e-2`, `max_abs < 1e-2, mean_abs < 1e-3`, ACLGraph vs eager `atol=1e-4`).
   - 256 MB L2-flush 21-trial P50 (Eager) + `torch.npu.NPUGraph` replay P50 (`harness/bench_runner.py`).
4. **G3 & G4 Model E2E**:
   - **Accuracy**: `evalscope` via `TestNpuAccuracyTestCaseBase` (`ACCURACY_TOLERANCE=0.99`, `gsm8k` ±3 / `aime25` ±2 / `gpqa_diamond` ±5).
   - **State Consistency (CRITICAL for stateful KDA/GDN/Mamba)**: `sglang.test.kl_test_utils.KLDivergenceMixin` (`max_samples=32, max_new_tokens=512`) across `match`, `match_prefill_cache_hit`, and `match_decode_cache_hit`.
   - **Perf**: `test_npu_performance_utils` (`server-traffic` / `aisbench` / `bench_serving`) + `msprof`.

---

## 3. vLLM-Ascend Dedicated Standards (`vllm-project/vllm-ascend`)

Source of truth: `vllm-ascend/AGENTS.md`, `tests/AGENTS.md`, `.github/PULL_REQUEST_TEMPLATE.md`, and `docs/source/developer_guide/contribution/operator_quality_bar.md`.

1. **Mandatory 5-Step Pre-PR Checklist (Non-Optional per `vllm-ascend/AGENTS.md`)**:
   - Run `bash format.sh ci` (format + lint).
   - Register every new E2E test file under `tests/e2e/pull_request/` in **`.github/workflows/configs/estimated_times.yaml`**; if A5/950-only, ALSO register A5 `runner_mapping` in **`.github/workflows/configs/test_config.yaml`** with a comment explaining why A5 is required (otherwise CI routes to A2/A3!).
   - Decide explicitly on Release Note in PR body: `Yes — release_notes/fragments/<PR number>.yaml` (if user-visible) OR `No — <one sentence>`.
   - Fill `.github/PULL_REQUEST_TEMPLATE.md` using **three-step reasoning** (`Purpose`, `Implementation`, `Architecture`).
   - Use an accepted change-type tag in PR title; remember **vLLM-Ascend CI is comment-driven** (does not auto-run on push — read bot comments after opening PR).
2. **G1 Architecture, `torch.compile`, & Test Discipline**:
   - Public Python wrapper as the sole caller entry point (`vllm_ascend/ops/...`); keep fallback / cross-device compatibility across A2/A3/A5.
   - If integrated via `torch.compile`, MUST provide op schema, `FakeTensor` implementation, and mutation declarations.
   - CPU-runnable unit tests MUST pass without NPU: `TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut` (mirror path `vllm_ascend/x.py -> tests/ut/test_x.py`, `unittest` style, no redundant/mock-only tests).
   - For self-authored Triton/TileLang ops, include the required operator Markdown spec doc.
3. **G2 Official Operator Quality Bar Accuracy Criteria (`operator_quality_bar.md`)**:
   - Data-movement / index / integer outputs: **exact match**; in-place mutated state MUST be checked across **successive invocations**.
   - Floating-point dual condition (**BOTH must hold**):
     - **≥ 99% of elements** satisfy `|actual - golden| <= atol + rtol * |golden|`:
       - `FP16`: `rtol = 2^-9`, `atol = 2^-9`, `fixed_limit = 0.1`
       - `BF16`: `rtol = 2^-6`, `atol = 2^-6`, `fixed_limit = 1.0`
       - `FP32`: `rtol = 2^-10`, `atol = 2^-16`, `fixed_limit = 0.01`
     - **Max absolute error** `<= max(fixed_limit, 32 * ULP_1.0)`.
4. **G2/G4 Mandatory JIT Specialization & Recompilation Risk Assessment**:
   - For any runtime-compiled kernel (`catlass_dsl` / `tilelang` / `triton`), MUST report:
     - **White-box**: all compile keys (`constexpr`, specialization controls, compiler options) and rationale;
     - **Black-box**: startup vs serving compilation counts on representative workload;
     - Separate timings for **cold compile**, **cache restoration**, and **steady execution**, plus persistent workspace / graph-buffer HBM cost; warmup hooks matching runtime compile keys.
5. **G3 & G4 Model E2E Reporting (`PULL_REQUEST_TEMPLATE.md`)**:
   - **Accuracy** (`ais_bench` / `evalscope` / `lm_eval` / `opencompass`): report model, dataset (split + sample count + revision), prompt template, sampling settings & seed, baseline vs PR score and diff.
   - **Performance**: report model, NPU type, card count, colocated vs disaggregated PD (instances & cards/instance), ISL/OSL, concurrency, baseline vs PR metrics **separately per NPU (A3 vs A5)** and deployment mode.

---

## 4. PR Lifecycle Policy (Draft vs Opt-in vs Default Replacement)

1. **Default-Path Replacement Ready PR**: MUST pass ALL 4 gates (G1–G4) for the target framework with real Ascend 950 measurements attached. If weights are not mounted yet, open as **Draft** and explicitly list pending G3/G4.
2. **Two-Step Landing Pattern (Path A — Opt-in First → Default Later)**: When G1 + G2 are green and E2E weights/cluster are pending, land an **Opt-in Ready PR** first (zero default regression risk), followed by a Default-Switch PR once G3 + G4 E2E evidence is verified.
