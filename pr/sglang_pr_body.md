## Motivation

On Ascend 950 (`arch35` / `Ascend950PR` / `Ascend950DT`), SGLang's KDA linear-attention backend (`AscendKDAAttnBackend`) currently:
1. **Decode (`forward_decode`)**: falls back to `TritonKDAKernel` (`fused_sigmoid_gating_delta_rule_update`) with no Ascend C decode kernel.
2. **Prefill (`forward_extend`)**: dispatches 5 separate kernels (`fused_kda_gate` Triton + `beta.float().sigmoid()` + 2× `l2norm_fwd` Triton + `chunk_size=64` unfused `chunk_kda_fwd`).

[`flash-linear-attention-npu`](https://github.com/flashserve/flash-linear-attention-npu) (`fla_npu`, optional package `flash-linear-attention-npu-a5`) provides two fused Ascend C kernels on Ascend 950:
- `fla_npu.ops.ascendc.recurrent_kda`: single-launch fused L2-norm + gate activation (both bounded `safe_gate` and softplus) + `sigmoid(beta)` + in-place slot-indexed SSM state update (supports FP32/BF16 states, per-layer views, `-1` padding slots, and ACLGraph capture).
- `fla_npu.ops.ascendc.chunk_kda_fwd` (`chunk_size=32` Ascend 950 fused kernel): single-launch fused L2-norm + bounded `safe_gate` + `sigmoid(beta)` + varlen chunked KDA recurrence (`use_exp2=True`), zero-D2H-sync via `extend_seq_lens_cpu` and ACLGraph-safe.

**Two-Step Rollout (Opt-in First → Default Switch Follow-up):**
- **This PR (Step 1 — Opt-in)**: Adds the `fla_npu` KDA backend strictly as an **opt-in** CLI choice (`--linear-attn-decode-backend fla_npu` / `--linear-attn-prefill-backend fla_npu`). Default KDA behavior on all platforms (including Ascend 950) remains **100% unchanged** (`triton`), ensuring zero regression risk.
- **Follow-up PR (Step 2 — Default Switch)**: Once full model E2E accuracy (GSM8K via `evalscope`), Prefill/Decode KL consistency (`kl_test_utils`), and E2E serving TTFT/TPOT benchmarks are completed on Ascend 950 target weights, a small follow-up PR will evaluate enabling `fla_npu` by default on `arch35`.

## Modifications

- **`python/sglang/srt/layers/attention/linear/kernels/kda_fla_npu.py`** *(new)*:
  - Added `FLANpuKDAKernel(LinearAttnKernelBase)` with lazy optional import (`is_fla_npu_kda_available()`), cached FP32 `A_log`/`dt_bias`, in-place `decode()`, and `extend()` gated strictly by `can_run_fused_extend()` (`is_npu_arch35()`, BF16 q/k/v, `head_dim == 128`, `-5.0 <= lower_bound < 0.0`, `beta_is_raw=True`, `return_intermediate_states=False`).
  - Builds `cu_seqlens` on host from `extend_seq_lens_cpu` when provided so `fla_npu.chunk_kda_fwd` performs zero D2H syncs and stays ACLGraph-capturable.
- **`python/sglang/srt/layers/attention/linear/utils.py` & `python/sglang/srt/arg_groups/choices.py`**:
  - Added `LinearAttnKernelBackend.FLA_NPU` (`"fla_npu"`) and exposed `"fla_npu"` in `LINEAR_ATTN_KERNEL_BACKEND_CHOICES`.
- **`python/sglang/srt/layers/attention/linear/kda_backend.py`**:
  - Wired `fla_npu` into `KDAKernelDispatcher` (requires `is_npu()`) and generalized the `decode()` safe-gate guard to check `supports_safe_gate_decode`.
- **`python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py`**:
  - Preserves `FLANpuKDAKernel` when explicitly selected via `--linear-attn-*-backend fla_npu`; skips redundant `fused_kda_gate` + `sigmoid` launches on the fused `chunk_size=32` extend path, and automatically falls back to `_AscendKDAExtendKernel` when `track_ssm=True` or outside the fused contract. Default backend selection is completely untouched.
- **`test/registered/attention/test_kda_fla_npu.py`** *(new)*:
  - Registered on `extra-a-test-npu` (`est_time=120`; automatically skipped when `fla_npu` is not installed). Tests `FLANpuKDAKernel` against both an independent pure-PyTorch FP32 golden oracle and `TritonKDAKernel` across `B=1..128`, bounded/unbounded gates, FP32/BF16 states, non-contiguous `cache_indices` with `-1` padding slots and multi-layer state views, `is_npu_arch35()` gating, varlen `C=32` fused prefill + state writeback, `KDAKernelDispatcher`, and `torch.npu.NPUGraph` capture/replay.

## Accuracy Tests

Verified on **Ascend 950 (`Ascend950PR_9579`)**, CANN 9.1.0, PyTorch 2.10.0, `torch_npu 2.10.0.post7`, `triton_ascend 3.6.0`, `flash-linear-attention-npu-a5==26.11.0`:

- `scripts/lint/check_test_anti_patterns.py test/registered/attention/test_kda_fla_npu.py`: **PASS**
- `sglang.test.ci.ci_register.collect_tests(["test/registered/attention/test_kda_fla_npu.py"])`: **PASS** (`extra-a-test-npu`)
- `test/registered/unit/npu/attention/test_npu_ascend_kda_backend.py`: **19/19 PASS** (`0.135s`)
- `test/registered/attention/test_kda_fla_npu.py`: **5/5 PASS** (`4.98s` warm / `104.8s` cold Triton compile)
  - Tolerance standards aligned with `test_kda_decode_flashinfer.py` (`max_abs < 1e-2, mean_abs < 1e-3`), `kda_attention.py` (`atol=3e-2, rtol=3e-2`), and `test_kda_prefill_flashinfer.py` (relative L2 `< 5e-2`), checked against both pure-PyTorch FP32 golden and `TritonKDAKernel`.
  - Measured accuracy:
    - Decode (`B=1..128`, safe/unsafe gate, FP32/BF16 state): `MaxAbs <= 2.44e-4`, `CosSim = 0.999995–1.000000`
    - Varlen Prefill `C=32` Fused + non-zero initial state (`cu_seqlens=[0, 137, 650]`): output `MaxAbs = 2.44e-4` (`CosSim = 0.999994`), final state `MaxAbs = 1.45e-3` (`CosSim = 0.999997`)
    - ACLGraph replay vs eager: `atol=1e-4, rtol=1e-4` **PASS**

## Speed Tests and Profiling

Measured on **Ascend 950 (`Ascend950PR_9579`, 128 GB HBM)** following SGLang's KDA benchmark protocol (`bench_kimi_k3_kda_decode.py`): **256 MB L2 cache flush + 21-trial P50 median (Eager)** and **ACLGraph (`torch.npu.NPUGraph`) replay P50**.

### 1. KDA Decode (`TritonKDAKernel` vs `fla_npu.ops.ascendc.recurrent_kda`)

| Model Shape (TP8) | Batch | Eager L2-Flush P50 (Triton → `fla_npu`) | Eager Speedup | ACLGraph P50 (Triton → `fla_npu`) | ACLGraph Speedup |
|---|---:|---:|---:|---:|---:|
| **GLM-5.3-Flash** (`H=8, D=128`) | 1 | 8.4 → 5.7 us | **1.48x** | 13.5 → 13.4 us | 1.00x |
| GLM-5.3-Flash (`H=8, D=128`) | 8 | 32.7 → 11.0 us | **2.98x** | 32.8 → 13.5 us | **2.43x** |
| GLM-5.3-Flash (`H=8, D=128`) | 32 | 112.7 → 28.9 us | **3.90x** | 104.7 → 13.6 us | **7.73x** |
| GLM-5.3-Flash (`H=8, D=128`) | 64 | 214.9 → 52.7 us | **4.08x** | 197.4 → 19.2 us | **10.26x** |
| GLM-5.3-Flash (`H=8, D=128`) | 128 | 424.7 → 99.7 us | **4.26x** | 387.9 → 30.3 us | **12.82x** |
| **Kimi-K3.1-Pro** (`H=12, D=128`) | 1 / 8 / 32 / 64 / 128 | 61.7 / 58.3 / 148.4 / 287.6 / 585.8 → 43.5 / 40.8 / 38.2 / 37.0 / 45.6 us *(warm)* | **1.42x – 12.85x** | — | — |

### 2. KDA Prefill (`TritonKDAKernel` vs `fla_npu.ops.ascendc.chunk_kda_fwd`, Ascend 950 fused `chunk_size=32`)

*(Unfused `chunk_size=64` was benchmarked at `0.68x–0.86x` for `T >= 2048` and explicitly excluded; only the Ascend 950 fused `chunk_size=32` kernel is enabled.)*

| Model Shape (TP8) | SeqLen `T` | Eager L2-Flush P50 (Triton → C=32 Fused) | Speedup vs Triton | `fla_npu` C=32 ACLGraph P50 |
|---|---:|---:|---:|---:|
| **GLM-5.3-Flash** (`H=8, D=128`) | 512 | 224.2 → 74.7 us | **3.00x** | 55.0 us |
| GLM-5.3-Flash (`H=8, D=128`) | 2048 | 604.5 → 161.7 us | **3.74x** | 143.2 us |
| GLM-5.3-Flash (`H=8, D=128`) | 8192 | 2911.3 → 511.7 us | **5.69x** | 497.3 us |
| GLM-5.3-Flash (`H=8, D=128`) | 16384 | 5916.1 → 982.8 us *(warm)* | **6.02x** *(7.01x vs C=64)* | PASS |
| **Kimi-K3.1-Pro** (`H=12, D=128`) | 512 / 2048 / 8192 | 318.6 / 1037.8 / 4288.6 → 134.2 / 220.3 / 598.8 us *(warm)* | **2.37x / 4.71x / 7.16x** | PASS |

*(This PR is strictly **Opt-in** via `--linear-attn-decode-backend fla_npu` / `--linear-attn-prefill-backend fla_npu` with zero default-path changes. Full E2E server TTFT/TPOT, `evalscope` GSM8K, and `kl_test_utils` Prefill/Decode KL consistency results on Ascend 950 target weights will accompany the Step 2 default-switch follow-up PR.)*

## Usage

```bash
python3 -m sglang.launch_server \
  --model-path <KDA_MODEL_PATH> \
  --attention-backend ascend \
  --linear-attn-decode-backend fla_npu \
  --linear-attn-prefill-backend fla_npu
```

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit).
- [x] Verify the change with existing tests, E2E runs, or a repro script; default to no new unit test unless the case meets [unit-test-admission](https://github.com/sgl-project/sglang/blob/main/.claude/rules/unit-test-admission.md) (see [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests)).
- [ ] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
