# 目标框架算子合入标准与整网 E2E 验证指南

本文档与 [`.agents/rules/framework-pr-admission.md`](../.agents/rules/framework-pr-admission.md) 配套，明确 **SGLang** 与 **vLLM-Ascend** 社区对“第三方昇腾 950 算子替换接入 PR”的硬性合入门禁、整网 E2E 验证执行方案，以及 Draft PR → Ready PR 的推进规范。

---

## 一、目标框架 PR 合入四道门禁（SGLang & vLLM-Ascend）

| 门禁 | 核验内容 | SGLang 官方标准与工具 | vLLM-Ascend 官方标准与工具 | 适用范围 |
|---|---|---|---|---|
| **G1 架构与规范** | 软导入 + 自动回退、芯片门控（`is_npu_arch35()`）、尊重 CLI 显式覆盖与确定性开关、代码格式、CI 注册与单测准入 | `scripts/lint/check_test_anti_patterns.py`<br>`register_npu_ci`<br>`.claude/rules/unit-test-admission.md`<br>`.github/PULL_REQUEST_TEMPLATE.md` | `vllm_ascend/ops` 目录规范<br>`AscendConfig` 配置开关<br>`ruff` / pre-commit<br>`tests/ut/` & `tests/e2e/` | 所有 PR（Draft / Ready） |
| **G2 单算子精度、性能与图安全** | 纯 PyTorch FP32 Golden + 原框架基线双 Oracle 核验；256 MB L2-Flush 21 次中位数 P50（Eager）+ ACLGraph 捕获回放 P50；捕获期零 D2H 同步 | `harness/bench_runner.py`<br>`CustomTestCase`<br>`configs/tolerances.yaml` | `harness/bench_runner.py`<br>`pytest`<br>`configs/tolerances.yaml` | 所有 PR（Draft / Ready） |
| **G3 模型整网精度与状态一致性** | 真实目标模型评测集无掉点 + **Prefill/Decode 状态一致性（KL 散度）**（对 KDA/GDN/Mamba/Conv1d 等有状态算子尤为关键） | `evalscope`（`TestNpuAccuracyTestCaseBase`：`ACCURACY_TOLERANCE=0.99`，`gsm8k` ±3 / `aime25` ±2）<br>**+ `sglang.test.kl_test_utils`**（`KLDivergenceMixin`：`max_samples=32, max_new_tokens=512`，覆盖 `match` / `prefill_cache_hit` / `decode_cache_hit`） | `vllm serve` + `evalscope` / `lm-eval`（GSM8K / MMLU / AIME 对比基线无退化）+ Prefix Cache / 多轮一致性 | **改默认路径 PR 必过**；仅 Opt-in 开关 PR 可后补 |
| **G4 模型整网性能与显存** | 真实模型服务压测，证明单算子加速比有效转化为整网 TTFT / TPOT / 吞吐收益，且无 ACLGraph 断图或峰值显存退化 | `test_npu_performance_utils`（`server-traffic` / `aisbench` / `bench_serving`）+ `msprof` 算子耗时占比 | `vllm bench serve` / `aisbench`（TTFT / TPOT / ITL / 吞吐 / 峰值 HBM）+ `msprof` | **改默认路径 PR 必过**；仅 Opt-in 开关 PR 可后补 |

---

## 一（续）、SGLang vs vLLM-Ascend 社区合入标准核心差异（必须分框架严格执行）

两个社区的算子合入体系存在显著差异，**严禁混用**。所有细节均来自各自上游官方源码：

| 门禁维度 | SGLang 官方标准（`sgl-project/sglang`） | vLLM-Ascend 官方标准（`vllm-project/vllm-ascend`） |
|---|---|---|
| **单算子精度标准** | `atol=3e-2, rtol=3e-2` + rel-L2 `< 5e-2`（KDA）；`max_abs < 1e-2, mean_abs < 1e-3` | **`operator_quality_bar.md` 强制双条件**：<br>① **≥ 99% 元素**满足 `\|actual-golden\| ≤ atol + rtol·\|golden\|`（FP16: `2^-9/2^-9`、BF16: `2^-6/2^-6`、FP32: `2^-10/2^-16`）；<br>② **最大绝对误差** `≤ max(fixed_limit, 32·ULP_1.0)`（FP16 `0.1` / BF16 `1.0` / FP32 `0.01`）；<br>③ 索引/整数必须精确相等，**原地状态变更必测连续多次调用** |
| **整网精度与状态一致性** | `evalscope`（`ACCURACY_TOLERANCE=0.99`, `gsm8k±3`, `aime25±2`）+ **强制三态 KL**（`kl_test_utils`, `max_samples=32, max_new_tokens=512`） | `ais_bench` / `evalscope` / `lm_eval` / `opencompass`：PR 必报**模型、数据集（split+样本量+版本）、prompt 模板、采样参数与 seed、Baseline vs PR 得分及差值** |
| **性能与 JIT 风险（vLLM-Ascend 独有）** | `test_npu_performance_utils`（`server-traffic`/`aisbench`）+ `msprof` | ① 必分芯片（**A3 vs A5 分别汇报**）与部署模式（混部/PD 分离、ISL/OSL、并发度）；<br>② **独有强制项**：**JIT 特化与重编译风险评估**（白盒列出所有 compile-key + 黑盒区分启动期/服务期编译次数 + 冷编译/缓存恢复/稳态耗时拆解 + workspace/图缓存显存成本） |
| **单测与 A5 CI 注册** | `CustomTestCase` + `register_npu_ci` + `scripts/lint/check_test_anti_patterns.py` | ① **无卡 CPU UT 必过**：`TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut`（路径镜像、`unittest` 风格、禁止冗余测试）；<br>② **A5(950) E2E 双注册**：`tests/e2e/pull_request/` 新增文件必登 `estimated_times.yaml`，**A5 专属测试还必登 `test_config.yaml` 映射 A5 分区**（否则默认发到 A2/A3） |
| **提 PR 前强制清单与触发方式** | `pre-commit` + `.github/PULL_REQUEST_TEMPLATE.md`；push 后自动或按标签触发 CI | **5 步强制项（`vllm-ascend/AGENTS.md`）**：`bash format.sh ci` → 注册 CI yaml → **显式决策 Release Note**（`release_notes/fragments/<PR>.yaml` 或 `No — <原因>`）→ **三步推理 PR 描述**（Purpose/Implementation/Architecture）→ 规范标题 Tag；走 `torch.compile` 必配 schema/FakeTensor/mutation；**CI 为评论触发制（comment-driven）** |

---

## 二、KDA 两个算子（PR #61830）模型整网验证执行方案

针对当前已提交的 Draft PR（`sgl-project/sglang#61830`：`fla_npu` `recurrent_kda` + `chunk_kda_fwd` C=32 Fused），采用**严格同机同环境 A/B 对照**：

- **对照组（Baseline）**：同一分支、同一权重、同一启动参数，仅显式固定原 Triton 后端：
  ```bash
  --linear-attn-decode-backend triton --linear-attn-prefill-backend triton
  ```
- **实验组（Candidate）**：启用 `fla_npu` Ascend C 后端（默认 `auto` 在 950 自动命中，或显式传 `--linear-attn-decode-backend fla_npu --linear-attn-prefill-backend fla_npu`）。
- **推荐目标模型**：优先 **GLM-5.3-Flash** 或 **Kimi-K3.1-Pro**（TP8，8 卡 950；若先做轻量化冒烟，也可用 SGLang 支持的 `kimi_linear` / 裁剪版 `glm5_next` KDA 模型）。

### Step 1：先验证路径命中与 ACLGraph 零断图（5 分钟）
1. 启动 SGLang Server（开启 ACLGraph，不加 `--disable-cuda-graph`），分别跑 Baseline 和 Candidate：
   - 确认日志打印 `fla_npu` KDA 后端已激活（未静默回退到 Triton）；
   - 确认 `CUDA/ACLGraph` 捕获阶段零 `ERR00100` / 零 D2H 同步报错；
   - 发 10 条短/长混合请求（如 512 / 2048 / 8192 tokens），验证输出可读无乱码，记录静态显存与峰值 HBM（应持平或更低）。

### Step 2：整网状态一致性验证 — Prefill vs Decode KL 散度（核心，约 15–20 分钟）
KDA 是带循环状态（Recurrent State）的线性注意力，**必须跑 SGLang 官方 `kl_test_utils` 的三态检验**（严格遵守 `max_samples=32, max_new_tokens=512`，不能少样本抽查）：
1. **`match`（无缓存）**：检验 `chunk_kda_fwd (C=32)` Prefill 与 `recurrent_kda` Decode 之间的数值/状态一致性；
2. **`match_prefill_cache_hit`（开启 Radix Cache，Prefill 复用前缀状态）**：抓循环状态保存/恢复 Bug（单算子测不出来）；
3. **`match_decode_cache_hit`（开启 Radix Cache，热缓存 Decode）**：抓 Decode 接续热状态 Bug。

**通过标准**：Candidate 的 `avg_kl_div` 与 Baseline（Triton）处于同量级（或更低），且 `prefill_cache_hit` 不出现相对 `match` 的异常抬升。

### Step 3：整网任务精度评测 — `evalscope`（约 20–40 分钟）
复用 SGLang 官方 NPU 精度基类 `TestNpuAccuracyTestCaseBase`（`evalscope`）：
- 数据集：**GSM8K**（`limit=100` 或全量 `1319`，`temperature=0.01, max_tokens=2048`）+ 可选 **AIME25 / MMLU**；
- **通过标准**（对齐 `test_npu_accuracy_utils.py`）：
  - Candidate 精度 ≥ `Baseline × 0.99`（`ACCURACY_TOLERANCE = 0.99`）；
  - GSM8K 波动 ≤ 3 题（`DATASET_FLUCTUATION["gsm8k"] = 3`）。

### Step 4：整网端到端性能与 Profiling 对比（约 30 分钟）
用 `aisbench` / `server-traffic` / `bench_serving` 对比 Baseline vs Candidate：
- **核心场景矩阵**：
  1. **Decode 密集场景**（最能体现 `recurrent_kda` 2.4x–12.8x 收益）：`ISL=1024, OSL=1024`，并发 `B = 8 / 32 / 64 / 128` → 对比 **TPOT / ITL (ms)** 与 **Output Throughput (tok/s)**；
  2. **Prefill 长上下文场景**（最能体现 `chunk_kda_fwd C=32` 3.0x–7.2x 收益）：`ISL=4096 / 8192 / 16384, OSL=256`，并发 `B = 1 / 4 / 8` → 对比 **TTFT (ms)** 与 **Input Throughput (tok/s)**；
- **Profiling 佐证**：用 `msprof` 抓 1 轮 Prefill + 1 轮 Decode，确认原 Triton KDA kernel 耗时占比显著下降，且无新增 `Memcpy` / 隐式格式转换热点。

### Step 5：Draft PR → Ready for Review 转正操作
1. 将 Step 2–4 的实测表格（KL 散度、GSM8K 精度、TTFT/TPOT/吞吐对比、峰值显存）回填到 PR #61830 的 `## Accuracy Tests` 与 `## Speed Tests and Profiling`；
2. `git fetch upstream main && git rebase upstream/main`，重跑 `test_npu_ascend_kda_backend.py` + `test_kda_fla_npu.py` + `check_test_anti_patterns.py`；
3. 强推个人 fork 分支，将 PR 从 **Draft** 切换为 **Ready for Review**，并在评论中 `@` SGLang NPU Maintainer 触发 NPU CI 评审合入。

---

## 三、Draft PR 阶段向社区征询的 4 类核心反馈

在重型整网 E2E 跑完之前先提 Draft PR，不是为了“绕过验证”，而是为了**在投入大算力跑整网之前先锁定架构共识，避免返工**。重点希望社区 Maintainer 反馈：

1. **代码放置与抽象边界**：`kda_fla_npu.py` 放在 `layers/attention/linear/kernels/` 还是移入 `sglang/kernels/ops/` 或 `hardware_backend/npu/`？是否符合 SGLang 最新 `kernel-organization` 规划？
2. **默认切换策略（Opt-in vs Auto Default）**：是直接在本 PR 中将 Ascend 950 (`arch35`) 默认切到 `fla_npu`，还是社区更偏好“本 PR 先合入 Opt-in 显式开关 → 下个 PR 再切默认”？
3. **NPU CI 镜像与三方包依赖**：950 CI 镜像是否计划预装 `flash-linear-attention-npu-a5`，以及 `test_kda_fla_npu.py` 应挂到哪个 950 CI suite（当前无 `fla_npu` 时自动 skip）？
4. **关键实现细节早审**：Host 侧 `extend_seq_lens_cpu` 构造 `cu_seqlens` 以避免 ACLGraph 捕获期 D2H 同步的写法，是否与 SGLang `AttentionHook` / `AscendKDABackend` 的后续演进一致？
