# [NPU] Add `fla_npu` Ascend C KDA kernel backend (Decode 1.4x–12.9x, Fused C=32 Prefill 2.4x–7.2x on Ascend 950)

## Motivation

On Ascend 950 (`Ascend950PR`, CANN 9.1.0), SGLang's KDA linear-attention path (`AscendKDAAttnBackend`) currently:
1. **Decode (`forward_decode`)**: falls back to `TritonKDAKernel` (`fused_sigmoid_gating_delta_rule_update`), with no Ascend C decode kernel.
2. **Prefill (`forward_extend`)**: launches 5 separate kernels (`fused_kda_gate` Triton + `beta.float().sigmoid()` + 2× `l2norm_fwd` Triton + `chunk_size=64` unfused `chunk_kda_fwd`).

[`flash-linear-attention-npu`](https://github.com/flashserve/flash-linear-attention-npu) (`fla_npu`, Ascend 950 Stable ABI wheel `flash-linear-attention-npu-a5`) provides two high-performance fused Ascend C kernels:
- `fla_npu.ops.ascendc.recurrent_kda`: single-launch fused L2-norm + gate activation (both bounded `safe_gate` and softplus) + `sigmoid(beta)` + in-place slot-indexed SSM state update (supports FP32/BF16 states, per-layer views, `-1` padding slots, and ACLGraph capture).
- `fla_npu.ops.ascendc.chunk_kda_fwd` (`chunk_size=32` fused Ascend 950 kernel): single-launch fused L2-norm + bounded `safe_gate` + `sigmoid(beta)` + varlen chunked KDA recurrence (`use_exp2=True`, ACLGraph-safe).

## Single-Op Benchmark on Ascend 950 (`Ascend950PR_9579`)

Environment: `Ascend950PR_9579` (128 GB HBM), CANN 9.1.0, PyTorch 2.10.0, `torch_npu 2.10.0.post7`, `triton_ascend 3.6.0`, `flash-linear-attention-npu-a5==26.11.0`, BF16 inputs, FP32 SSM state, `lower_bound=-5.0`.

### 1. KDA Decode (`TritonKDAKernel` vs `fla_npu.ops.ascendc.recurrent_kda`)

Measured following SGLang's official KDA benchmark standard (`bench_kimi_k3_kda_decode.py`): **256 MB L2 cache flush + 21 trials P50 median (Eager)** and **ACLGraph (`torch.npu.NPUGraph`) replay P50**.

| Model Shape (TP8) | Batch | Eager L2-Flush P50 (Triton → `fla_npu`) | Eager Speedup | ACLGraph P50 (Triton → `fla_npu`) | ACLGraph Speedup | CosSim / MaxAbs |
|---|---:|---:|---:|---:|---:|---:|
| **GLM-5.3-Flash** (`H=8, D=128`) | 1 | 8.4 → 5.7 us | **1.48x** | 13.5 → 13.4 us | 1.00x | `0.999997` / `1.22e-4` |
| GLM-5.3-Flash (`H=8, D=128`) | 8 | 32.7 → 11.0 us | **2.98x** | 32.8 → 13.5 us | **2.43x** | `0.999996` / `1.83e-4` |
| GLM-5.3-Flash (`H=8, D=128`) | 32 | 112.7 → 28.9 us | **3.90x** | 104.7 → 13.6 us | **7.73x** | `0.999996` / `2.44e-4` |
| GLM-5.3-Flash (`H=8, D=128`) | 64 | 214.9 → 52.7 us | **4.08x** | 197.4 → 19.2 us | **10.26x** | `0.999996` / `2.44e-4` |
| GLM-5.3-Flash (`H=8, D=128`) | 128 | 424.7 → 99.7 us | **4.26x** | 387.9 → 30.3 us | **12.82x** | `0.999995` / `2.44e-4` |
| **Kimi-K3.1-Pro** (`H=12, D=128`) | 1 / 8 / 32 / 64 / 128 | 61.7 / 58.3 / 148.4 / 287.6 / 585.8 → 43.5 / 40.8 / 38.2 / 37.0 / 45.6 us *(warm Eager)* | **1.42x – 12.85x** | — | — | `1.000000` / `9.54e-7` |

### 2. KDA Prefill (`TritonKDAKernel` vs `fla_npu.ops.ascendc.chunk_kda_fwd` fused `chunk_size=32`)

*(Note: Unfused `chunk_size=64` was benchmarked and explicitly rejected at `0.68x–0.86x` for `T >= 2048`; only the Ascend 950 `is_npu_arch35()` fused `chunk_size=32` path is enabled, using `extend_seq_lens_cpu` to stay zero-D2H-sync and ACLGraph-safe.)*

| Model Shape (TP8) | SeqLen `T` | Eager L2-Flush P50 (Triton → C=32 Fused) | Speedup vs Triton | `fla_npu` C=32 ACLGraph P50 | MaxAbs / CosSim |
|---|---:|---:|---:|---:|---:|
| **GLM-5.3-Flash** (`H=8, D=128`) | 512 | 224.2 → 74.7 us | **3.00x** | 55.0 us | `4.88e-4` / `0.999986` |
| GLM-5.3-Flash (`H=8, D=128`) | 2048 | 604.5 → 161.7 us | **3.74x** | 143.2 us | `4.88e-4` / `0.999988` |
| GLM-5.3-Flash (`H=8, D=128`) | 8192 | 2911.3 → 511.7 us | **5.69x** | 497.3 us | `7.32e-4` / `0.999989` |
| GLM-5.3-Flash (`H=8, D=128`) | 16384 | 5916.1 → 982.8 us *(warm)* | **6.02x** *(7.01x vs C=64)* | PASS | `7.32e-4` / `0.999987` |
| **Kimi-K3.1-Pro** (`H=12, D=128`) | 512 / 2048 / 8192 | 318.6 / 1037.8 / 4288.6 → 134.2 / 220.3 / 598.8 us *(warm)* | **2.37x / 4.71x / 7.16x** | PASS | `2.44e-4` / `0.999994` |

Multi-sequence varlen + non-zero initial state (`cu_seqlens=[0, 137, 650]`):
- Output: `MaxAbs=2.44e-4`, `CosSim=0.999994`
- Final SSM state: `MaxAbs=1.45e-3`, `CosSim=0.999997`

## Design & Changes

- `python/sglang/srt/layers/attention/linear/kernels/kda_fla_npu.py`: New `FLANpuKDAKernel(LinearAttnKernelBase)` with lazy optional import (`is_fla_npu_kda_available()`), explicit coverage gate (`can_run_fused_extend()`), cached FP32 gate params, in-place decode, and varlen C=32 fused extend with safe padded-slot filtering.
- `python/sglang/srt/layers/attention/linear/utils.py` & `python/sglang/srt/arg_groups/choices.py`: Register `LinearAttnKernelBackend.FLA_NPU` (`"fla_npu"`) in CLI choices (`--linear-attn-backend`, `--linear-attn-decode-backend`, `--linear-attn-prefill-backend`).
- `python/sglang/srt/layers/attention/linear/kda_backend.py`: Wire `fla_npu` into `KDAKernelDispatcher` and generalize the `lower_bound` decode guard to `supports_safe_gate_decode`.
- `python/sglang/srt/platforms/npu.py`, `python/sglang/srt/layers/attention/linear/selection.py`, `python/sglang/srt/arg_groups/attention_hook.py`: Auto-default KDA decode & safe-gate prefill on NPU to `fla_npu` when installed (respecting explicit `--linear-attn-*-backend triton` overrides and `--enable-deterministic-inference`).
- `python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py`: Keep `FLANpuKDAKernel` when selected; skip redundant `fused_kda_gate` + `sigmoid` launches on the fused C=32 extend path while automatically falling back to `_AscendKDAExtendKernel` when `track_ssm=True` (`return_intermediate_states=True`) or outside the fused C=32 contract.
- `test/registered/attention/test_kda_fla_npu.py`: NPU CI correctness test (`register_npu_ci(est_time=120, suite="extra-a-test-npu")`) covering decode (`B=1..128`, safe/unsafe gates, FP32/BF16 states, non-contiguous indices + `-1` padding + per-layer views), fused C=32 varlen prefill + state writeback, `KDAKernelDispatcher`, and ACLGraph capture/replay.

## Verification

- `scripts/lint/check_test_anti_patterns.py test/registered/attention/test_kda_fla_npu.py`: **PASS**
- `sglang.test.ci.ci_register.collect_tests(["test/registered/attention/test_kda_fla_npu.py"])`: **PASS** (`extra-a-test-npu`, `est_time=120.0`)
- `selection.py` 6-case contract suite: **6/6 PASS**
- `test/registered/unit/npu/attention/test_npu_ascend_kda_backend.py`: **19/19 PASS** (`0.135s`)
- `test/registered/attention/test_kda_fla_npu.py` on `Ascend950PR_9579`: **4/4 PASS** (`104.806s` cold Triton compile)
