# ops-ada2-framework

**Ascend 950 (`arch35`) 三方算子仓 → 推理框架（SGLang / vLLM-Ascend）标准化 Agent 适配工作流与全景追踪仓。**

以首个标杆 PR（[`sgl-project/sglang#61830`](https://github.com/sgl-project/sglang/pull/61830)，`fla_npu` Ascend C KDA Decode **1.48x–12.82x** & Fused C=32 Prefill **3.00x–7.16x**）为蓝本沉淀而成，供组内成员复用开展后续算子替换与社区 PR 交付。

## 仓库结构

```text
ops-ada2-framework/
├── AGENTS.md                        # Agent 全局铁律（证据驱动、社区规范、零硬编码密钥）
├── .agents/                         # Antigravity / Claude Code 自动发现的团队规则与 Skill
│   ├── rules/                       # 950 硬件护栏 & PR 准入门禁
│   └── skills/                      # 5 阶段原子 Skill（审计 → 评测 → 接入 → 发 PR）
├── configs/
│   ├── machines.example.yaml        # 真机环境配置模板（本地复制为 machines.local.yaml）
│   ├── target_models.yaml           # 5 Top 固定靶模型几何与 TP/DP 形状库
│   └── tolerances.yaml              # 社区对齐的精度容差标准库
├── specs/                           # 声明式算子适配任务单（每项 PR 一个 YAML）
├── harness/                         # 标准化执行底座 CLI（worktree、L2-Flush P50、精度门禁、PR 生成）
├── reports/                         # 三仓 950 全景 API × 双框架 Gap 总览（HTML / MD / CSV）
├── benchmarks/                      # 标杆评测脚本与实测 JSON 归档
├── pr/                              # PR 说明模板与实测归档
└── docs/                            # 团队级工作流设计文档
```

## 组内成员 3 步快速上手

### 1. 克隆本工作流仓并配置本地真机
```bash
git clone https://github.com/justbin-coder/ops-ada2-framework.git
cd ops-ada2-framework
cp configs/machines.example.yaml configs/machines.local.yaml
# 编辑 configs/machines.local.yaml，填入你的 950 主机 SSH alias、可用 NPU 卡号、镜像名与权重目录
gh auth login   # 或 export GITHUB_TOKEN=...
```

### 2. 初始化目标框架个人 Fork 与独立 Worktree
```bash
python3 harness/workspace_init.py \
  --framework sglang \
  --fork-owner <your-github-id> \
  --branch feat/npu-<op-name>
```
> 框架源码统一拉在被 `.gitignore` 忽略的 `workspaces/` 下，不污染本工作流仓。

### 3. 复制任务单并唤起 Agent 按标杆闭环执行
```bash
cp specs/sglang_fla_npu_kda.yaml specs/<framework>_<repo>_<op>.yaml
# 修改目标算子、shape 与容差配置后，在 Antigravity / Claude Code 中直接指令：
# "请按 specs/<framework>_<repo>_<op>.yaml 依次执行 op-bench-950 → sglang-op-integrate → pr-release-gate"
```

## 核心全景与标杆产出

- **可视化 Pipeline 进度看板（S1→S7 节点实时跟踪）**：[`reports/Ascend950_算子介入Pipeline进度看板.html`](reports/Ascend950_算子介入Pipeline进度看板.html)（数据源：[`progress/pipeline_status.json`](progress/pipeline_status.json) · 更新工具：`python3 harness/update_progress.py`）
- **华为红简约版全局适配介入总览**：[`reports/Ascend950_三方算子全局适配介入总览.html`](reports/Ascend950_三方算子全局适配介入总览.html)
- **逐 API 明细交互总览**：[`reports/Ascend950_算子全景与调用Gap排期总览.html`](reports/Ascend950_算子全景与调用Gap排期总览.html) ｜ [MD 版](reports/Ascend950_三方算子仓全景API与框架调用Gap总览表.md) ｜ [CSV 版](reports/Ascend950_三方算子仓全景API与框架调用Gap总览表.csv)
- **团队工作流设计**：[`docs/团队级算子介入框架Agent工作流方案.md`](docs/团队级算子介入框架Agent工作流方案.md)
- **目标框架 PR 合入标准与整网 E2E 指南**：[`docs/框架合入标准与整网E2E验证指南.md`](docs/框架合入标准与整网E2E验证指南.md)（自动生效规则：[`.agents/rules/framework-pr-admission.md`](.agents/rules/framework-pr-admission.md)）
- **标杆 PR**：[`sgl-project/sglang#61830`](https://github.com/sgl-project/sglang/pull/61830)（任务单：[`specs/sglang_fla_npu_kda.yaml`](specs/sglang_fla_npu_kda.yaml)）
