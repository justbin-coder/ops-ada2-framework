---
name: sglang-npu-950-deploy
description: Deploy and run full-weight multi-card TP SGLang inference (e.g. GLM-5.3-Flash-w8a8-mxfp8 TP4) on Ascend 950 (arch35) with CANN 9.2.1+, avoiding disk, non-contiguous card, C++ extension lock, OPP ownership, and proxy pitfalls for Gate G3/G4 E2E A/B validation.
---

# SGLang Multi-Card Full-Weight Deployment & E2E A/B SOP on Ascend 950 (`arch35`)

> **Scope**: Covers net-new Ascend 950 + SGLang real-weight serving deployment pitfalls NOT covered by `cannbot-skills` or upstream `sglang/.agents/skills/`. Always check `cannbot-skills/ops/ascendc-env-check` and `sglang/docs/platforms/ascend_npu_support/` first for baseline guidance.

## 1. Pre-Flight Hardware, CANN & Disk Checks

1. **Fast Per-Card Health & Occupancy Check (Skip Full `npu-smi info` Table)**:
   ```bash
   for c in 0 1 2 3 4 5 6 7; do
     h=$(npu-smi info -t health -i $c 2>/dev/null | grep -i "Health" | head -n 1 | xargs || echo "ERR")
     u=$(npu-smi info -t usages -i $c 2>/dev/null | grep -i "HBM Usage Rate" | head -n 1 | xargs || echo "N/A")
     echo "NPU $c: $h | $u"
   done
   ```
   - Never touch `Critical` cards or cards with active user processes (`HBM > 10%` or visible in `npu-smi info -t proc-info -i $c`).
2. **CANN Version Gate**:
   - Models with DSA layers (`GLM-5.3-Flash`) require **CANN >= 9.2.x** because `sgl_kernel_npu.operators.indexer.pool_key_indexer` raises `RuntimeError("pool_key_indexer requires CANN 9.2.x or 9.3.x")` on CANN 9.1.0 (`arch35` uses system `cann_ops_transformer.ops.pool_key_indexer`).
3. **Low `/mnt/docker` Disk Strategy**:
   - Check `df -h / /mnt/docker /home1`. If Docker root is >90% full, **DO NOT `docker pull` multi-10GB images**.
   - Reuse existing `cann:9.2.1-950-ubuntu22.04-py3.12` image and place extra Python `site-packages`, `TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`, `HF_HOME`, and weights on large NVMe storage (e.g. `<nvme_workspace>`).

## 2. Container Creation & Non-Contiguous Card Isolation

- When selected healthy cards are **non-contiguous** (e.g. `0,1,5,7` skipping unhealthy `2,3,4` and occupied `6`), start the container with `--privileged` + strict `-e ASCEND_RT_VISIBLE_DEVICES=0,1,5,7` (mounting exact non-contiguous `/dev/davinci*` without `--privileged` can fail Ascend HAL `rtGetDeviceCount` with `ret=4` / `507899`):
  ```bash
  docker run -dit --name <container> --privileged --net=host --ipc=host --shm-size=128g \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/sbin:/usr/local/sbin:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v /etc/hdcBasic.cfg:/etc/hdcBasic.cfg:ro \
    -v <nvme_workspace>:<nvme_workspace> \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,5,7 \
    -e TORCH_EXTENSIONS_DIR=<nvme_workspace>/torch_ext_cache \
    -e TRITON_CACHE_DIR=<nvme_workspace>/triton_cache \
    -e HF_HOME=<nvme_workspace>/.cache/huggingface \
    swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.1-950-ubuntu22.04-py3.12 bash
  ```

## 3. Dependency Assembly Pitfalls (Must Check All 4)

1. **Custom OPP Owner Check (`libcust_opapi.so`)**:
   - After copying/extracting `fla_npu` onto NVMe, run `chown -R root:root <site>/fla_npu` inside the root container. Otherwise CANN logs `owner does not match current owner ... will skip this file` and silently fails to load `libcust_opapi.so`.
2. **Anchored `tar --exclude` Only**:
   - If cloning `site-packages` between compatible cp312 containers, ALWAYS anchor top-level excludes (`--exclude="./pip*" --exclude="./cann_ops_transformer*"`). Unanchored `--exclude="pip*"` silently deletes `transformers/distributed/pipeline_parallel.py`, `torch/distributed/pipelining`, and `catlass/pipeline/*`.
3. **Deduplicate `sgl_ops_transformer` vs System `cann_ops_transformer`**:
   - If `sgl_kernel_npu/_third_party/sgl_ops_transformer` collides with system CANN `cann_ops_transformer` (`TORCH_LIBRARY("cann_ops_transformer", "DEF")` duplicate registration), alias `_third_party/sgl_ops_transformer` to `cann_ops_transformer` via `sys.modules`.
4. **Single-Process Precompile `cann_ops_transformer` C++ Extensions**:
   - Before launching TP4+, compile all forward `cann_ops_transformer` `OpBuilder`s once in a single process into `TORCH_EXTENSIONS_DIR` (with `ninja` and `setuptools` installed). Concurrent 4-rank JIT compilation during `capture_decode_graph` causes file lock contention and HCCL Watchdog `ERR02005` `SIGABRT`.

## 4. Required SGLang Runtime Env & Flags on Ascend 950 (GLM-5.3-Flash TP4)

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_CUSTOM_OPP_PATH="<site>/fla_npu/opp/vendors/fla_npu_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,5,7
export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=256
export HCCL_EXEC_TIMEOUT=600
export TORCH_TRANSFER_TO_NPU=1
export TORCH_NPU_DEVICE_CAPABILITY=0.0          # prevents mega_gate NoneType unpack under transfer_to_npu
export TORCHINDUCTOR_NPU_BACKEND=ascendc
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
```
- Required flags for `GLM-5.3-Flash-w8a8-mxfp8` (338 GB, fits comfortably on 4×128 GB TP4 at ~87–88% HBM):
  - `--quantization modelslim --attention-backend ascend --device npu --tp-size 4 --page-size 64 --mamba-track-interval 512 --mem-fraction-static 0.85 --trust-remote-code --cuda-graph-bs-decode 1 4 8 16 --watchdog-timeout 1200`
  - Note: `--mamba-track-interval 512` is mandatory because NPU DSA KPool sets logical `page_size=512` (`mamba_track_interval % page_size == 0`).

## 5. Clean A/B Execution, Health Check & Teardown

- **Health Check**: Always bypass dead host proxies: `curl -4 --noproxy "*" -sf http://127.0.0.1:<port>/health`.
- **Standardized G3+G4 Suite**: Run `harness/glm53_tp4_e2e_suite.py` (mode-agnostic equal-length prompt salts, `assert in_tokens_base == in_tokens_cand`, fast per-card `npu-smi info -t usages -i <id>` HBM sampling).
- **Safe Teardown**: Always stop servers with bracketed `pkill` (`pkill -TERM -f "[s]glang.launch_server"; pkill -TERM -f "[s]glang::"`) and `trap stop_server EXIT` so NPU cards always return cleanly to idle without killing the parent SSH shell.
- **Unit-Test ABI Pinning**: In `numpy<2` containers, if `sglang.test.test_utils` requires `datasets`, install `pyarrow==17.0.0` and `datasets==2.21.0` with `--no-deps` so `numpy` is never upgraded to 2.x.
