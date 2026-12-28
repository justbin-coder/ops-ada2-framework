# Batch 2 — DeepSeek-V4.1-Flash × flashinfer-ascend 镜像依赖核查与 mixed_quant_sparse_flash_mla 单算子实测筹备报告

- 远程机：`jiazhibin@<ASCEND_950_HOST>`
- 工作目录：`/home1/justbin/dsv41_flashinfer_bench/`
- 日期：2026-12-28
- 结论：**未能在现有环境直接跑通 PK（状态 `BLOCKED_NOT_RUN`），未产生任何 benchmark 数字**；本报告记录全部实测环境事实、源码依赖结论、精确卡点与下一步所需镜像/wheel 组合。

## 1. 宿主机与 NPU 健康状态（只读实测）

- `npu-smi info`：NPU 0/1/3/4/5/6/7 `OK`，NPU **2 `Critical`**（全程未触碰），探测期间未挂载任何 NPU、未启动任何 NPU 进程。
- `jiazhibin_sglang_950`：镜像 `fla_gdn_verify:env1`，`Up 2 days`，独占 NPU 0。挂载：`/mnt/docker/jiazhibin/ops-ada2-framework -> /workspace`，以及驱动只读挂载；**未挂载 `/home1/justbin/dsv41_flashinfer_bench`**。
- 工作目录初始为空（仅新建 `results/`），无预置 benchmark 脚本或历史结果。
- 所有镜像探测均通过 `docker run --rm --entrypoint /bin/bash <image>`（不挂 NPU、只读探测，无残留容器）。

## 2. 镜像依赖普查矩阵（6 个指定镜像 + 1 个最接近 CANN 的补充镜像）

| 镜像 | CANN | Python | torch | torch_npu | flashinfer | ascend-catlass / catlass.tla | catlass_dsl | cann_ops_transformer | vllm_ascend(.so) | deep_gemm |
|---|---|---|---|---|---|---|---|---|---|---|
| `m.daocloud.io/quay.io/ascend/vllm-ascend:nightly-main-a5` | 9.1.0 | 3.12.13 | 2.10.0+cpu | 2.10.0.post4 | 无 | 无 | 无 | 1.0.0 预装 | 0.19.1rc2.dev2780+g9df31e4e6，含 `vllm_ascend_C*.so` | 无 |
| `m.daocloud.io/quay.io/ascend/vllm-ascend:v0.23.0.post1-a5` | 9.1.0 | 3.12.13 | 2.10.0+cpu | 2.10.0.post4 | 无 | 无 | 无 | 1.0.0 预装 | 0.23.0.post1，含 `vllm_ascend_C*.so` | 无 |
| `m.daocloud.io/quay.io/ascend/vllm-ascend:glm-5.3-flash-a5-openeuler` | 9.1.0 | 3.12.13 | 2.10.0+cpu | 2.10.0.post2 | 无 | 无 | 无 | 1.0.0 预装 | 0.1.dev50+gdb701c1fd，含 `vllm_ascend_C*.so` | 无 |
| `dsv41-singlecard:2026-09-26-clean` | 9.2.0-beta.2 | 3.12.13 | 2.10.0+cpu | 2.10.0.post4.dev20260715 | 无 | 无 | 无 | 1.0.0 预装 | 0.19.1rc2.dev1816+g3c2cf3edb.d20260901，含 `vllm_ascend_C*.so` | 无 |
| `bph:dsv4.1_train_torchtitan_a5_cann9.2.0_py3.11_x86` | 9.2.0-beta.2 | 3.11.16 | 2.13.0+cpu | 2.13.0+gitfcc7937 | 无 | 无 | 无 | 1.0.0 预装 | 无 | 无 |
| `fla_gdn_verify:env1`（`jiazhibin_sglang_950` 使用中） | 9.1.0 | 3.12.13 | 2.10.0+cpu | 2.10.0.post7 | 无 | 无 | 无 | 1.0.0 预装 | 无 | 无 |
| *补充：* `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.1-950-ubuntu22.04-py3.12` | 9.2.1 | 3.12.16 | 无 | 无 | 无 | 无 | 无 | 1.0.0 预装 | 无 | 无 |

补充说明：
- 上述镜像均**未预装 flashinfer / ascend-catlass / catlass.tla / deep_gemm**；`cann_ops_transformer` 与 vLLM-Ascend 的 `vllm_ascend_C*.so` 在 4 个 vllm/dsv41 镜像中已预装。
- `fla_gdn_verify:env1` 的 `torch 2.10.0+cpu / torch_npu 2.10.0.post7` 与 flashinfer-ascend 声明验证栈的 torch 栈完全一致，但 CANN 为 9.1.0。

## 3. 华为云 PyPI 与 `/home1/public` wheel 可用性（只读实测）

- `/home1/public`：仅见 CANN 安装包（9.1.1）、`cann_shmem-1.6.0`、`triton_ascend-3.2.2`、Triton-Ascend Innersource zip；**无 ascend-catlass / flashinfer-ascend wheel**。
- `https://repo.huaweicloud.com/repository/pypi/simple/`（经远程机 curl 查询）：
  - `ascend-catlass`：仅 **2.3.0**；提供 cp310/cp311/cp312/cp313 × x86_64/aarch64 wheel（例如 `ascend_catlass-2.3.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`）。
  - `ascend-catlass-dsl`：**2.1.0 / 2.2.0 / 2.2.1 / 2.3.0**（2.3.0 为 `py3-none-any`）。
  - `flashinfer-ascend` / `flashinfer-ascend-a5`：HTTP 状态与发布列表见 `results/env_discovery.json` 的 `pypi_probe_http`；**未发布可用 wheel**。仓库文档表明发布包名为 `flashinfer_ascend_a5`，需由源码构建（`python -B -m flashinfer.aot.wheels --soc Ascend950`）或内部制品提供。

## 4. flashinfer-ascend 源码依赖与运行条件分析（本地仓库静态核查）

仓库：`flashinfer-ascend`（`version.py` = `0.1.0.dev0`，`requires-python >=3.10`，optional extra `catlass-dsl = ["ascend-catlass==2.3.0"]`）。

| 算子 | 后端实现 | 真实依赖 / 编译条件 | 声明验证环境 |
|---|---|---|---|
| `deepseek_v4_1.mixed_quant_sparse_flash_mla` | `catlass_dsl`（`CatlassDslImplementation`，`PythonKernel(language="catlass_dsl")`，`CompileMode.AOT`，`GraphCapability.CAPTURE_SAFE`） | ① Python 侧 `import catlass.tla`（`ascend-catlass==2.3.0` 提供 `catlass` 模块；缺包时 runner 直接 `RuntimeError`）；② `kernels.py` 经 `tla.compile` 编译 DSL kernel（AOT 优先、失败回退 JIT）；③ 首次运行还需用 `c++` + torch/torch_npu/CANN 头文件与 `libascendcl` 编译 host launcher `csrc/catlass_dsl/launcher.cpp` 为 `.so`；**不是纯 Python 免编译** | `Ascend950DT; torch 2.10.0+cpu; torch_npu 2.10.0.post7; CANN 9.3.0; CATLASS Python 2.3.0` |
| `deepseek_v4_1.mla_prolog_950` | `catlass_dsl` | 同上：`catlass.tla` + host launcher C++ 编译 + DSL JIT | `Ascend950DT; TorchNPU 2.10.0.post7; CANN 9.3.0; CATLASS Python 2.3.0; TASK_QUEUE_ENABLE=0` |
| `deepseek_v4_1.mla_epilogue_950` | `catlass_dsl` | 同上 | `Ascend950DT; torch 2.10.0+cpu; torch_npu 2.10.0.post7; CANN 9.3.0; CATLASS Python 2.3.0` |
| `deepseek_v4_1.mega_gate` | `ascendc`（`AscendCImplementation`） | C++ kernel `csrc/kernels/models/deepseek_v4_1/mega_gate/op_kernel/fi_bf16_mega_gate.cpp`（arch35 deep_gemm headers），需 CANN 开发工具 + CMake + C++17 做 AOT 原生绑定/op package 编译；不依赖 catlass_dsl | 仅 Ascend950（未在本报告继续展开） |

补充：`docs/development/testing.md` 明确说明其标准 pytest 数值脚本只覆盖 `backend="ascendc"`，**catlass_dsl 实现的数值正确性不在该脚本覆盖范围**；仓库提供了 `tests/operators/models/deepseek_v4_1/test_{mixed_quant_sparse_flash_mla,mla_prolog_950,mla_epilogue_950,mega_gate}.py`（含 CPU golden 与 graph capture/replay 用例，需 NPU + ascend-catlass 实跑）。

## 5. 精确阻塞点（为何本次无法直接 PK）

1. **CANN 版本不匹配**：`jiazhibin_sglang_950` / `fla_gdn_verify:env1` 为 **CANN 9.1.0**；三个 deepseek_v4_1 catlass_dsl 算子的实现元数据均声明在 **CANN 9.3.0 + CATLASS Python 2.3.0** 上验证（仓库其他 notes 也表明 CANN 9.2 起 ACLNN/transformer 入口拆分、部分 kernels 使用 9.3 轮子能力）。CANN 9.1.0 低于验证基线，不能视为可运行环境。
2. **缺少 `ascend-catlass` / `catlass.tla`**：6 个指定镜像（及 9.2.1 基础镜像）全部未预装；华为云 PyPI 有 `ascend-catlass 2.3.0` x86_64 cp312 wheel，但需安装到目标环境。
3. **缺少 `flashinfer`（flashinfer-ascend）**：所有镜像均未预装，华为云 PyPI 未发布 wheel，远程机上也未找到源码/wheel（仅本地 Mac 有仓库 checkout）；需要把源码/构建产物带入远程环境，并构建 `flashinfer_ascend_a5` 或源码模式 + 编译 catlass_dsl host launcher（需 `c++`）。
4. **容器隔离**：`jiazhibin_sglang_950` 未挂载 `/home1/justbin/dsv41_flashinfer_bench`（仅挂载 `/workspace`）；NPU 0 已由该运行中容器独占，不能另起容器抢占 NPU 0；NPU 2 Critical 且其他健康卡与其他容器关联。为遵守“不硬造/不乱改系统环境、不触碰他人容器/NPU 2”，未在运行中容器内强行 pip 安装或改动其环境。
5. 因此无法执行 256MB L2-Flush × 21 次 P50、ACLGraph、BF16 ≥99% (atol=rtol=2^-6, max_abs≤1.0) 与 JIT 冷编译/缓存恢复/稳态拆分实测；**未编造任何性能数字**，`results/dsv41_pk_results.json` 中 `raw_ms` 为空并标记 `BLOCKED_NOT_RUN`。

## 6. 宿主机最接近可用的镜像方案与后续可执行路径

| 用途 | 最接近现有镜像 | 差距 |
|---|---|---|
| torch/torch_npu 栈最接近 | `fla_gdn_verify:env1` | torch 2.10.0+cpu、torch_npu 2.10.0.post7 完全匹配；但 CANN 9.1.0 偏低，缺 ascend-catlass 2.3.0 与 flashinfer-ascend；未挂载 bench 目录 |
| CANN 版本最接近 | `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.1-950-ubuntu22.04-py3.12` | CANN 9.2.1（仍低于验证的 9.3.0），仅有 cann_ops_transformer，无 torch/torch_npu/catlass/flashinfer |
| vLLM-Ascend 基线源码最完整 | `m.daocloud.io/quay.io/ascend/vllm-ascend:nightly-main-a5` | 已含 `vllm_ascend/attention/mixed_quant_sparse_flash_mla.py`、`cann_ops_transformer/ops/mixed_quant_sparse_flash_mla.py` + csrc（CANN 9.1.0，torch_npu 2.10.0.post4）；缺 catlass/flashinfer |
| 完整环境建议 | 新建专用 950 镜像/容器（NPU 0 空闲时） | **CANN 9.3.0 (950) + torch 2.10.0+cpu + torch_npu 2.10.0.post7 + `ascend-catlass==2.3.0`（cp312 x86_64 wheel）+ flashinfer-ascend 源码构建 `flashinfer_ascend_a5`/源码模式 + `c++`/CMake + TASK_QUEUE_ENABLE=0**；挂载 bench 目录；baseline 使用 vllm-ascend nightly（或对齐其 CANN 栈） |

**建议下一步**：
1. 准备/获取 CANN 9.3.0 950 镜像（或确认 9.2.1 下 catlass_dsl 是否被支持——需官方确认，当前实现仅声明 9.3.0 验证），并在其中安装 `ascend_catlass-2.3.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`。
2. 从内部/本地仓库构建或提供 `flashinfer_ascend_a5` 包（含 catlass_dsl host launcher 所需源码与 AOT 产物），在容器内验证 `python -c "import flashinfer, catlass.tla"` 与 `tests/operators/models/deepseek_v4_1/test_mixed_quant_sparse_flash_mla.py` 的数值/Graph 用例。
3. 在独占健康卡（NPU 0）上用 `torch_npu.profiler`/event 计时，执行 256MB L2 flush + 21 次采样取中位 P50、ACLGraph capture/replay、JIT 冷编译/缓存恢复/稳态拆分，并对比 vllm-ascend baseline 的 `mixed_quant_sparse_flash_mla`（`cann_ops_transformer` / `vllm_ascend`），精度按 BF16 ≥99% 满足 `atol=rtol=2^-6` 且 `max_abs<=1.0` 判定。

## 7. 产物文件

- `results/env_discovery.json`：7 个镜像的完整探测明细、CANN/Python/torch/torch_npu/包与模块信息、`/home1/public` 与华为云 PyPI 查询结果、容器只读探测输出、源码依赖分析、阻塞点与最接近镜像方案。
- `results/image_probe2_raw.jsonl`：第二轮 7 镜像探测原始 JSONL 快照。
- `results/dsv41_pk_results.json`：本任务 PK 状态（`BLOCKED_NOT_RUN`、`raw_ms: {}`、阻塞点与所需栈），不含任何伪造数字。
- `DSV41_PROBE_REPORT.md`：本报告。

## 8. 清理与合规核查

- 全程仅连接 `jiazhibin@<ASCEND_950_HOST>`，SSH 调用共 3 次（≤12）。
- 未触碰 NPU 2（Critical），未进入或修改任何他人容器/目录；仅只读探测 `jiazhibin_sglang_950` 与 `docker run --rm` 临时容器（不挂 NPU）。
- 未写入 LD_PRELOAD/fd 拦截脚本；未修改系统/容器 Python 环境。
- 退出前检查：无本次探测残留容器（全部 `--rm` 自动清除），无新增 NPU 进程。
