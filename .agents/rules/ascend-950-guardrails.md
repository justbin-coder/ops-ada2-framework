---
trigger: always_on
---

# Ascend 950 (`arch35`) Hardware & Environment Guardrails

1. **Docker Device Mounts & Isolation on Ascend 950**:
   - Ascend 950 hosts do NOT expose `/dev/devmm_svm`. For single-card or contiguous cards, mount exact devices (`--device=/dev/davinci<id> --device=/dev/davinci_manager --device=/dev/hisi_hdc`) plus read-only `/usr/local/Ascend/driver`, `/usr/local/sbin`, `/usr/local/dcmi`, `/etc/ascend_install.info`, and `/etc/hdcBasic.cfg`.
   - For **non-contiguous healthy cards** (e.g. skipping `Critical` or occupied cards like `0,1,5,7`), Ascend HAL `rtGetDeviceCount` may fail with `ret=4` / `507899` unless launched with `--privileged` + strict container-level `ASCEND_RT_VISIBLE_DEVICES=0,1,5,7` so processes never touch unhealthy or other users' cards.
   - Always `source /usr/local/Ascend/cann/set_env.sh` inside `docker exec`.
   - Always `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY` and use `curl -4 --noproxy "*"` on internal 950 hosts with stale local proxies.
2. **Card Health, Fast Per-Card Query & Disk Isolation**:
   - Follow `cannbot-skills/ops/ascendc-env-check` (`list_idle_chip_ids.sh`): avoid repeatedly calling full `npu-smi info` on nodes with `Critical` cards (probing dead cards blocks 45–60s). Use per-card queries `npu-smi info -t health -i <id>` and `npu-smi info -t usages -i <id>` (~0.2s/card). Never touch `Critical` or occupied cards.
   - Check `df -h /mnt/docker` before any `docker pull`. When Docker root disk is tight, reuse existing base CANN images (e.g. `cann:9.2.1-950-ubuntu22.04-py3.12`) and place extra Python site-packages, `TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`, `HF_HOME`, and model weights on large NVMe volumes (`/home1/...`).
   - **Custom OPP Ownership Rule**: After copying/unpacking `fla_npu` or other custom OPP directories onto shared NVMe volumes, run `chown -R root:root <opp_dir>` inside the root container; otherwise CANN `op_api_common.cpp` silently skips `libcust_opapi.so` due to owner mismatch.
   - **Tar Exclude Anchor Rule**: When copying `site-packages` with `tar`, anchor top-level excludes (`--exclude="./pip*"`, NEVER unanchored `--exclude="pip*"`) so submodules like `transformers/distributed/pipeline_parallel.py` are not accidentally dropped.
3. **Package Mirror, ABI Safety & Process Hygiene**:
   - Use Huawei Cloud PyPI mirror (`-i https://mirrors.huaweicloud.com/repository/pypi/simple`) and Ascend wheel index (`--extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/`).
   - Never upgrade `numpy` to `>=2.0` inside `torch_npu` containers requiring `numpy<2`; when installing unit-test deps (`datasets`), pin `pyarrow==17.0.0` and `datasets==2.21.0`.
   - When stopping remote servers via `pkill -f`, always bracket the first char (`pkill -f "[s]glang.launch_server"`) so `pkill` does not kill the enclosing SSH command.
4. **Chip-Generation Gating & External Ascend Skill Index**:
   - Every Ascend 950-specific kernel path (e.g. `fla_npu` fused `chunk_size=32`, `flashinfer-ascend` A5 CATLASS kernels, FA3/FA4 FP8) MUST be gated by `is_npu_arch35()` (SGLang) or the equivalent Ascend 950 SoC check (vLLM-Ascend).
   - When diagnosing low-level CANN/ACLGraph/HCCL/precision/profiling issues on Ascend, cross-reference existing upstream `cannbot-skills` where installed (`ops/ascendc-env-check`, `model/model-infer-graph-mode`, `model/model-infer-runtime-debug`, `ops/ops-precision-standard`, `ops/ops-profiling`, `graph/torch-custom-ops-guide`).
