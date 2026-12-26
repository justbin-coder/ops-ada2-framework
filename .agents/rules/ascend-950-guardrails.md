---
trigger: always_on
---

# Ascend 950 (`arch35`) Hardware & Environment Guardrails

1. **Docker Device Mounts on Ascend 950**:
   - Ascend 950 hosts do NOT expose `/dev/devmm_svm`. Always mount exact 950 devices (`--device=/dev/davinci<id> --device=/dev/davinci_manager --device=/dev/hisi_hdc`) plus read-only `/usr/local/Ascend/driver`, `/usr/local/sbin`, and `/etc/ascend_install.info`.
   - Always `source /usr/local/Ascend/cann/set_env.sh` inside `docker exec`.
2. **Card Health & Isolation**:
   - Run `npu-smi info` before choosing a card; skip any card marked `Critical` or occupied by another user.
   - Keep working files in the user's configured workspace directory (`configs/machines.local.yaml`) and prefer large NVMe volumes over root/docker overlay disks.
3. **Package Mirror & ABI Safety**:
   - Use Huawei Cloud PyPI mirror (`-i https://mirrors.huaweicloud.com/repository/pypi/simple`) and Ascend wheel index (`--extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/`).
   - Never upgrade `numpy` to `>=2.0` inside `torch_npu` containers that require `numpy<2`.
4. **Chip-Generation Gating**:
   - Every Ascend 950-specific kernel path (e.g. `fla_npu` fused `chunk_size=32`, `flashinfer-ascend` A5 CATLASS kernels, FA3/FA4 FP8) MUST be gated by `is_npu_arch35()` (SGLang) or the equivalent Ascend 950 SoC check (vLLM-Ascend).
