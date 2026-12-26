# 昇腾算子仓 → 推理框架标准化 Agent 工作流方案（团队复用版）

> **定位**：将“三方算子盘点 → 真机 950 单算子 PK → 按社区规范框架接入 → 精度/性能/图模式门禁 → 整网 E2E 验证 → 上游 PR 提交”沉淀为**团队级可复用的 Git 工程 + Agent Skill/Harness 体系**，让组内任何成员针对任意新算子（`flashinfer-ascend` / `flash-attention-npu` / `fla_npu`）和任意目标框架（`sglang` / `vllm-ascend`）一键复现标杆质量。

---

## 一、从“单机临时目录”升级为“团队级标准化仓库”

当前单机模式下框架源码直接放在 `repos/`，硬编码了单台机器 IP/容器名；团队共享时应改为 **“控制面（工作流仓）与数据面（工作区/真机）解耦”**：

```text
ops-ada2-framework/                      # 团队共享 Git 仓库（推至内部 Git / GitHub）
├── AGENTS.md                            # 全局 Agent 铁律（证据驱动替换、禁改非归属卡、门禁红线）
├── .agents/                             # 版本化的团队 Skill 体系（Antigravity / Claude Code 自动发现）
│   ├── rules/
│   │   ├── ascend-950-guardrails.md     # 950 环境/设备挂载/NPU卡隔离/CANN 环境变量约束
│   │   └── evidence-driven-pr.md        # PR 准入铁律（无正收益不替换、必过精度/ACLGraph/Lint）
│   └── skills/
│       ├── op-gap-audit/SKILL.md        # Stage 1: 自动扫三方仓 API 清单 + 对比框架 CUDA/NPU Gap
│       ├── op-bench-950/SKILL.md        # Stage 2: 950 真机标准单算子 PK（L2 Flush + P50 + ACLGraph）
│       ├── sglang-op-integrate/SKILL.md # Stage 3a: 对齐 SGLang 社区标准的接入 & 单测模板
│       ├── vllm-op-integrate/SKILL.md   # Stage 3b: 对齐 vLLM-Ascend 社区标准的接入 & 单测模板
│       └── pr-release-gate/SKILL.md     # Stage 4: E2E/KL 验证 + Rebase + Fork Push + PR 报告生成
├── configs/
│   ├── machines.example.yaml            # 真机模板（SSH Host、容器镜像、可用 NPU 卡、权重目录、PyPI 镜像）
│   ├── target_models.yaml               # 固定靶模型几何与 TP/DP 形状库（GLM-5.3 / DSV4.1 / Kimi-K3.1 / MiniMax-M3 / Step-5）
│   └── tolerances.yaml                  # 精度容差标准库（引用 SGLang / vLLM / fla_npu 官方容差定义）
├── specs/                               # 声明式算子接入任务单（每个算子 PR 一个 YAML）
│   ├── sglang_fla_npu_kda.yaml          # ✅ Batch 1 标杆任务单
│   └── sglang_flashinfer_dsv41_mla.yaml # 后续按模板复制即启动
├── harness/                             # 标准化可执行验证底座（Python CLI，Agent 调工具而非手写散脚本）
│   ├── inventory_scan.py                # 自动扫描三方仓 + 框架调用点，输出 Master CSV / Markdown / HTML
│   ├── bench_runner.py                  # 统一单算子评测引擎（L2 Flush + 21 Trials P50 + Eager/ACLGraph）
│   ├── accuracy_gate.py                 # 统一精度门禁（Golden FP32 + 原算子双对照 + assert_close + Rel-L2 + CosSim）
│   ├── remote_exec.py                   # 远程真机 SSH + Docker 调度器（按 machines.local.yaml 动态路由）
│   └── pr_builder.py                    # 聚合实测 JSON 自动渲染 PR Markdown 与归档报告
├── reports/                             # 业务全景表与历史验收产物（版本化追踪推进进度）
│   ├── Ascend950_Master_API_Gap.md
│   └── Ascend950_Master_API_Gap.csv
└── .gitignore                           # 忽略 workspaces/（本地 fork/worktree）、machines.local.yaml、临时日志
```

> **核心设计原则**：
> 1. **框架代码不提交进工作流仓**：不再把 `repos/sglang`、`repos/vllm-ascend` 硬塞进主目录，而由 `harness/workspace_init.py` 根据成员自己的 GitHub Fork 自动克隆到被 `.gitignore` 忽略的 `workspaces/<framework>`（使用 `git worktree` 支持并行多 PR 互不干扰：`origin`=个人 fork，`upstream`=社区主仓）。
> 2. **机器与鉴权零硬编码**：每个成员本地维护一份 `configs/machines.local.yaml`（gitignored）和环境变量 `GITHUB_TOKEN`（或 `gh auth login`），工作流脚本与 Skill 绝不把 IP、容器名、PAT 写进代码或文档。
> 3. **Skill 与 Harness 分离**：**Skill（Markdown）只管流程决策与社区规范，Harness（Python CLI）管确定性执行与门禁判定**——避免不同人/不同模型每次重新手写 benchmark 脚本导致口径漂移。

---

## 二、标准五阶段流水线（以每个 `specs/<task>.yaml` 驱动）

```mermaid
flowchart LR
    S0["Stage 0: 声明任务单\nspecs/op_task.yaml"] --> S1["Stage 1: 全景审计\nharness/inventory_scan.py"]
    S1 --> S2["Stage 2: 950真机单算子门禁\naccuracy_gate + bench_runner"]
    S2 --> G1{"精度+图模式+P50\n全面达标?"}
    G1 -- "否" --> ISS["自动生成三方仓优化Issue\n(附Shape+P50+瓶颈)"]
    G1 -- "是" --> S3["Stage 3: 社区规范接入\nWorktree + arch35门控 + UT + Lint"]
    S3 --> S4["Stage 4: 整网E2E/KL验证\nTTFT/TPOT + KL + msprof"]
    S4 --> S5["Stage 5: Fork Push & PR\n自动渲染实测报告与PR体"]
```

### 声明式任务单示例（`specs/sglang_fla_npu_kda.yaml`）
```yaml
task_id: sglang-fla-npu-kda
framework: sglang
upstream_repo: sgl-project/sglang
third_party_repo: flash-linear-attention-npu
third_party_pkg: "flash-linear-attention-npu-a5==26.11.0"
target_soc: Ascend950               # 强制门控 is_npu_arch35()
target_models: [GLM-5.3-Flash, Kimi-K3.1-Pro]
operators:
  - name: kda_decode
    baseline: sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent
    candidate: fla_npu.ops.ascendc.recurrent_kda
    tolerance_profile: sglang_kda_decode   # 引用 configs/tolerances.yaml
    shapes: [glm53_tp8_decode, kimi31_tp8_decode]
  - name: kda_prefill
    baseline: sglang.kernels.ops.attention.fla.kda.chunk_kda
    candidate: fla_npu.ops.ascendc.chunk_kda_fwd
    candidate_kwargs: {chunk_size: 32, safe_gate: true, use_qk_l2norm_in_kernel: true, use_beta_sigmoid_in_kernel: true, use_exp2: true}
    tolerance_profile: sglang_kda_prefill
    shapes: [glm53_tp8_prefill, kimi31_tp8_prefill]
gates:
  min_speedup_p50: 1.10             # 关键档位 P50 至少提升 10%
  require_aclgraph: true            # 必须通过 NPUGraph Capture & Replay
  require_golden_fp32: true         # 必须对比纯 PyTorch FP32 黄金参考
  require_community_lint: true      # 必须通过上游框架自带 Lint / CI 注册检查
```

---

## 三、组内成员如何复用（3 步零门槛上手）

1. **拉取工作流仓**（含 `.agents/skills/`，Antigravity / Claude Code 打开即自动发现全部 Skill）：
   ```bash
   git clone <internal-git>/ops-ada2-framework.git && cd ops-ada2-framework
   cp configs/machines.example.yaml configs/machines.local.yaml   # 填入自己的 950 机器/卡号/权重目录
   gh auth login                                                   # 登录个人 GitHub 账号（替代明文 PAT）
   ```
2. **初始化个人 Fork 与 Worktree**：
   ```bash
   python3 harness/workspace_init.py --framework sglang --branch feat/npu-<op>
   ```
3. **唤起 Agent 按任务单全自动跑闭环**：
   > 直接对 Agent 说：“按照 `specs/sglang_flashinfer_dsv41_mla.yaml` 执行 `op-bench-950` → `sglang-op-integrate` → `pr-release-gate` 全流程，并在每一步门禁处向我汇报实测结果。”

### 与社区原生 Skill 协同（避免重复造轮子）
- 框架仓库自带的 `.agents/skills/`（如 `sglang/.agents/skills/{kernel-organization, write-sglang-test, kl-consistency-test}`、`vllm-ascend/.agents/skills/pr-review`）**保留为子规范**，由本工作流仓的 `sglang-op-integrate` / `vllm-op-integrate` Skill 在接入阶段动态读取并强制执行，确保上游社区规范更新时团队工作流自动保持同步。
- 批量并行评测多算子时（如同时扫 DSV4.1 的 11 个 `flashinfer-ascend` 算子），可用 Antigravity 的 `run_workflow`（或 CI Matrix）按 `specs/*.yaml` 扇出并行单算子评测，汇总写入 `reports/Ascend950_Master_API_Gap.csv`。
