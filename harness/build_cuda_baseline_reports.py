#!/usr/bin/env python3
"""Generate CUDA-fixed-target baseline Master Table HTML & 1-page Executive PPT HTML.

Single source of truth anchored on the 5xTop CUDA fixed-target audit
(70 raw invoked symbols across flash-attention, flash-linear-attention, flashinfer
 -> 31 logical public APIs) cross-referenced against Ascend 950 third-party repos
and exact vLLM-Ascend / SGLang call sites.
"""

from __future__ import annotations

import html
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
MASTER_HTML = REPORTS_DIR / "Ascend950_固定靶CUDA基线三方算子全景总表.html"
PPT_HTML = REPORTS_DIR / "Ascend950_三方算子介入规划与进展_一页PPT.html"

# Bucket keys:
#   "done"        -> 已闭环 / 已融合覆盖
#   "adapt"       -> 950 原生已就绪 · 框架待适配/PK (框架接入主战场)
#   "passthrough" -> 950 仅 CANN 透传 · 无需性能替换 (仅API兼容)
#   "repo_gap"    -> 950 三方仓未实现 · 反哺算子仓补齐 (或官方已原生承接)

CUDA_BASELINE_ROWS = [
    # ═══════════════════════ 1. FLA (23 raw symbols -> 5 logical APIs) ═══════════════════════
    {
        "repo": "FLA",
        "cuda_api": "fla.ops.fused_recurrent_kda",
        "raw_count": 4,
        "raw_note": "含 fused_recurrent_kda_fwd / packed_decode / token_stride",
        "cat": "KDA Decode",
        "targets_cnt": 2,
        "targets": "vLLM: GLM-5.3；SGLang: GLM-5.3（同架构 Kimi-K3.1）",
        "ascend_repo_status": "950 原生 Ascend C 已就绪（fla_npu.ops.ascendc.recurrent_kda）",
        "vllm_950": "已接 fla_npu.ops.ascendc.recurrent_kda",
        "sglang_950": "原 Triton fused_sigmoid_gating_delta_rule_update → 已接 fla_npu",
        "bucket": "done",
        "prio": "P0",
        "progress": "已完成适配接入，测试闭环，PR #61830 已提交；单算子 1.48x–12.82x，34层整网 1.12x–1.75x",
    },
    {
        "repo": "FLA",
        "cuda_api": "fla.ops.chunk_kda (+ FlashKDA.fwd)",
        "raw_count": 11,
        "raw_note": "含 fla chunk_kda 子核(9) + vllm-project/FlashKDA fwd/workspace(2，P0高频)",
        "cat": "KDA Prefill",
        "targets_cnt": 2,
        "targets": "vLLM: GLM-5.3/Kimi-K3.1；SGLang: GLM-5.3",
        "ascend_repo_status": "950 原生融合 Ascend C 已就绪（fla_npu.ops.ascendc.chunk_kda_fwd C=32）",
        "vllm_950": "已接 fla_npu.ops.ascendc.chunk_kda_fwd",
        "sglang_950": "原 Triton fused_kda_gate + 拆分核 → 已接 fla_npu",
        "bucket": "done",
        "prio": "P0",
        "progress": "已完成适配接入，测试闭环，PR #61830 已提交；单算子 3.00x–7.16x，34层整网 1.18x–1.53x",
    },
    {
        "repo": "FLA",
        "cuda_api": "fla.ops.kda.chunk.l2norm_fwd",
        "raw_count": 2,
        "raw_note": "含 l2norm_fwd_kernel1",
        "cat": "KDA 子核(L2Norm)",
        "targets_cnt": 1,
        "targets": "SGLang: GLM-5.3",
        "ascend_repo_status": "950 已融合进 chunk_kda_fwd（且提供 Triton l2norm_fwd）",
        "vllm_950": "已由 fla_npu.chunk_kda_fwd 内部融合覆盖",
        "sglang_950": "PR #61830 中已随 fla_npu.chunk_kda_fwd 融合覆盖",
        "bucket": "done",
        "prio": "P0",
        "progress": "随 chunk_kda_fwd (C=32) 融合消解，PR #61830 已闭环",
    },
    {
        "repo": "FLA",
        "cuda_api": "fla.ops.utils.cumsum.chunk_local_cumsum",
        "raw_count": 3,
        "raw_note": "含 chunk_local_cumsum_scalar / vector",
        "cat": "KDA 子核(Cumsum)",
        "targets_cnt": 1,
        "targets": "SGLang: GLM-5.3",
        "ascend_repo_status": "950 已融合进 chunk_kda_fwd（且提供 Triton chunk_local_cumsum）",
        "vllm_950": "已由 fla_npu.chunk_kda_fwd 内部融合覆盖",
        "sglang_950": "PR #61830 中已随 fla_npu.chunk_kda_fwd 融合覆盖",
        "bucket": "done",
        "prio": "P0",
        "progress": "随 chunk_kda_fwd (C=32) 融合消解，PR #61830 已闭环",
    },
    {
        "repo": "FLA",
        "cuda_api": "causal_conv1d.{causal_conv1d_fn, update} (归口自 causal-conv1d)",
        "raw_count": 6,
        "raw_note": "CUDA 独立 causal-conv1d 仓(6符号)，昇腾整合在 fla_npu/ops/triton/triton_core/causal_conv1d.py",
        "cat": "因果一维卷积",
        "targets_cnt": 2,
        "targets": "vLLM: GLM-5.3；SGLang: GLM-5.3（同架构 Kimi-K3.1/Qwen3-Next）",
        "ascend_repo_status": "950 已有 Triton 实现（fla_npu.ops.triton.triton_core.causal_conv1d）",
        "vllm_950": "vllm_ascend.ops.triton.mamba.causal_conv1d.{fn, update}",
        "sglang_950": "sgl_kernel_npu.operators.mamba.causal_conv1d（回退 Triton）",
        "bucket": "adapt",
        "prio": "P1",
        "progress": "待 PK（对比 fla_npu Triton 与框架现有 sgl_kernel_npu / Triton 性能，择优接入）",
    },
    {
        "repo": "FLA",
        "cuda_api": "fla.modules.norm.fused_norm_gate.rms_norm_gated",
        "raw_count": 5,
        "raw_note": "含 layer_norm_gated_fwd / kernel1 / layernorm_guard",
        "cat": "门控 Norm",
        "targets_cnt": 1,
        "targets": "vLLM: Kimi-K3.1-Pro（SGLang 线性层亦复用）",
        "ascend_repo_status": "fla_npu 仓尚未实现（0 代码）",
        "vllm_950": "框架内 Triton / PyTorch 回退实现",
        "sglang_950": "sglang.kernels.ops.attention.fla.layernorm_gated.rms_norm_gated (Triton)",
        "bucket": "repo_gap",
        "prio": "P1",
        "progress": "反哺 fla_npu 算子仓补齐 Ascend C 实现",
    },

    # ═══════════════════════ 2. FA (16 raw symbols -> 5 logical APIs) ═══════════════════════
    {
        "repo": "FA",
        "cuda_api": "flash_attn.flash_attn_varlen_func (FA3)",
        "raw_count": 5,
        "raw_note": "含 vllm_flash_attn.flash_attn_varlen_func / flash_attn_interface / _vllm_fa2_C / _vllm_fa3_C",
        "cat": "FA3 变长注意力",
        "targets_cnt": 7,
        "targets": "vLLM: 5×Top 全覆盖(DSV4.1/GLM/Kimi/MiniMax/Step5)；SGLang: GLM/DSV4.1",
        "ascend_repo_status": "950 原生已就绪（flash_attn_npu_3.flash_attn_varlen_func）",
        "vllm_950": "默认走 torch_npu.npu_fused_infer_attention_score（未接入 FA3 varlen）",
        "sglang_950": "默认走 torch_npu.npu_fused_infer_attention_score_v2（未接入 FA3 varlen）",
        "bucket": "adapt",
        "prio": "P0",
        "progress": "待适配（先与 FIA 完成 950 能力/性能摸底，再推进变长与 MLA Prefill 接入）",
    },
    {
        "repo": "FA",
        "cuda_api": "flash_attn.cute.interface.flash_attn_varlen_func (FA4)",
        "raw_count": 7,
        "raw_note": "含 _flash_attn_fwd / compile_from_specs / _combine / tensor_spec / ssa 工具",
        "cat": "FA4 变长含MXFP8",
        "targets_cnt": 7,
        "targets": "vLLM: 5×Top 全覆盖；SGLang: GLM/DSV4.1（含 ViT）",
        "ascend_repo_status": "950 原生 CATLASS DSL 已就绪（flash_attn_npu_4.flash_attn_varlen_func）",
        "vllm_950": "默认走 torch_npu.npu_fused_infer_attention_score（未接入 FA4）",
        "sglang_950": "默认走 sgl_kernel_npu.fused_infer_attention_score（未接入 FA4）",
        "bucket": "adapt",
        "prio": "P1",
        "progress": "待适配（两框架 FA4 均为 0 接入；重点验证 950 MXFP8 / ViT 收益）",
    },
    {
        "repo": "FA",
        "cuda_api": "vllm_flash_attn.get_scheduler_metadata (+ with_kvcache)",
        "raw_count": 2,
        "raw_note": "含 torch.ops.vllm_flash_attn.get_scheduler_metadata；昇腾侧配套 flash_attn_with_kvcache",
        "cat": "FA3 分页注意力",
        "targets_cnt": 2,
        "targets": "vLLM: MiniMax-M3/Step-5（框架同路径含 Qwen3/3.5、GLM DFlash）",
        "ascend_repo_status": "950 原生已就绪（flash_attn_npu_3.flash_attn_with_kvcache + metadata）",
        "vllm_950": "默认走 torch_npu.npu_fused_infer_attention_score；Step-5(投机)/RL训推一致走 FA3",
        "sglang_950": "默认走 torch_npu.npu_fused_infer_attention_score_v2；ASCEND_USE_FA=1 走 FA3",
        "bucket": "adapt",
        "prio": "P0",
        "progress": "重点摸底项：常规推理默认 0 调用，优先做 FA3 vs FIA 950 能力 Gap 与性能 PK",
    },
    {
        "repo": "FA",
        "cuda_api": "flash_attn.flash_attn_func",
        "raw_count": 1,
        "raw_note": "稠密标准注意力（主干/ViT）",
        "cat": "FA3/4 稠密注意力",
        "targets_cnt": 2,
        "targets": "SGLang: GLM-5.3/DeepSeek-V4.1（含 ViT）",
        "ascend_repo_status": "950 原生已就绪（flash_attn_npu_3/4.flash_attn_func）",
        "vllm_950": "默认走 torch_npu.npu_fused_infer_attention_score（未接入）",
        "sglang_950": "默认走 sgl_kernel_npu.fused_infer_attention_score（未接入）",
        "bucket": "adapt",
        "prio": "P1",
        "progress": "待适配（随 FA3/FA4 变长与 ViT 专项一并评估接入）",
    },
    {
        "repo": "FA",
        "cuda_api": "vllm_flash_attn.layers.rotary.apply_rotary_emb",
        "raw_count": 1,
        "raw_note": "FA 仓附带 RoPE 辅助层",
        "cat": "RoPE 位置编码",
        "targets_cnt": 1,
        "targets": "vLLM: GLM-5.3",
        "ascend_repo_status": "FA-npu 未实现（CANN 官方已原生承接，无需 FA 仓重复实现）",
        "vllm_950": "torch_npu.npu_rotary_mul",
        "sglang_950": "torch_npu.npu_rotary_mul",
        "bucket": "repo_gap",
        "prio": "P2",
        "progress": "官方 CANN 算子已充分覆盖，无需三方仓替换",
    },

    # ═══════════════════════ 3. FlashInfer (31 raw symbols -> 21 logical APIs) ═══════════════════════
    # --- 3A. 950 原生自研可承接 (3 项) ---
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.mla.trtllm_batch_decode_sparse_mla_dsv4 (+ trtllm_batch_decode_mla)",
        "raw_count": 2,
        "raw_note": "合并 vLLM 5/5 靶点 trtllm_batch_decode_with_kv_cache_mla 与 SGLang DSV4.1 sparse_mla_dsv4",
        "cat": "稀疏 MLA Decode",
        "targets_cnt": 6,
        "targets": "vLLM: 5×Top 全覆盖；SGLang: DeepSeek-V4.1",
        "ascend_repo_status": "950 原生 CATLASS DSL 已就绪（deepseek_v4_1.mixed_quant_sparse_flash_mla + mla_prolog_950）",
        "vllm_950": "torch.ops.cann_ops_transformer / torch.ops._C_ascend.npu_sparse_flash_mla",
        "sglang_950": "sgl_kernel_npu.mixed_quant_sparse_flash_mla_dsl",
        "bucket": "adapt",
        "prio": "P0",
        "progress": "待适配（已完成 950 镜像探查，待补 CANN 9.3 + ascend-catlass 环境后 PK 提单）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.recurrent_kda (+ packed_fused_kda_decode)",
        "raw_count": 2,
        "raw_note": "SGLang GLM 与 vLLM Kimi KDA Decode 入口",
        "cat": "KDA Decode",
        "targets_cnt": 2,
        "targets": "SGLang: GLM-5.3；vLLM: Kimi-K3.1-Pro",
        "ascend_repo_status": "950 原生 Ascend C 已就绪（flashinfer.ascendc.models.glm.flash_kda；同源 fla_npu）",
        "vllm_950": "已接 fla_npu.ops.ascendc.recurrent_kda",
        "sglang_950": "PR #61830 已接入 fla_npu.ops.ascendc.recurrent_kda",
        "bucket": "done",
        "prio": "P0",
        "progress": "已由 fla_npu.recurrent_kda 闭环（SGLang PR #61830 已提交）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.gemma_fused_add_rmsnorm",
        "raw_count": 1,
        "raw_note": "MiniMax-M3 Gemma 风格残差融合 Norm",
        "cat": "融合 Norm",
        "targets_cnt": 1,
        "targets": "vLLM: MiniMax-M3",
        "ascend_repo_status": "950 原生 Triton 已就绪（flashinfer/triton/norm/gemma_fused_add_rmsnorm）",
        "vllm_950": "torch_npu.npu_gemma_rms_norm（拆分残差加）",
        "sglang_950": "torch_npu.npu_add_rms_norm / PyTorch",
        "bucket": "adapt",
        "prio": "P1",
        "progress": "待适配（950 单算子 PK 对比 torch_npu 拆分路径）",
    },

    # --- 3B. 950 仓仅有 CANN 透传 (9 项，API 兼容、无核级性能增量) ---
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.top_k_sampling_from_probs",
        "raw_count": 1,
        "raw_note": "采样族高频 API",
        "cat": "采样(Top-K)",
        "targets_cnt": 5,
        "targets": "vLLM: 5×Top 全覆盖(DSV4.1/GLM/Kimi/MiniMax/Step5)",
        "ascend_repo_status": "仅 CANN 透传（flashinfer/cann/sampling 调 npu_top_k_top_p_sample）",
        "vllm_950": "torch_npu.npu_top_k_top_p",
        "sglang_950": "torch_npu.npu_top_k_top_p / PyTorch",
        "bucket": "passthrough",
        "prio": "—",
        "progress": "CANN 透传封装，无性能替换收益（仅保 API 兼容）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.top_p_sampling_from_probs",
        "raw_count": 1,
        "raw_note": "采样族高频 API",
        "cat": "采样(Top-P)",
        "targets_cnt": 5,
        "targets": "vLLM: 5×Top 全覆盖(DSV4.1/GLM/Kimi/MiniMax/Step5)",
        "ascend_repo_status": "仅 CANN 透传（调 npu_top_k_top_p_sample）",
        "vllm_950": "torch_npu.npu_top_k_top_p",
        "sglang_950": "torch_npu.npu_top_k_top_p / PyTorch",
        "bucket": "passthrough",
        "prio": "—",
        "progress": "CANN 透传封装，无性能替换收益（仅保 API 兼容）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.top_k_top_p_sampling_from_probs",
        "raw_count": 1,
        "raw_note": "采样族高频 API",
        "cat": "采样(Top-K/P)",
        "targets_cnt": 4,
        "targets": "SGLang: DSV4.1/GLM/Kimi/MiniMax",
        "ascend_repo_status": "仅 CANN 透传（调 npu_top_k_top_p_sample）",
        "vllm_950": "torch_npu.npu_top_k_top_p",
        "sglang_950": "torch_npu.npu_top_k_top_p",
        "bucket": "passthrough",
        "prio": "—",
        "progress": "CANN 透传封装，无性能替换收益（仅保 API 兼容）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.min_p_sampling_from_probs",
        "raw_count": 1,
        "raw_note": "采样族高频 API",
        "cat": "采样(Min-P)",
        "targets_cnt": 4,
        "targets": "SGLang: DSV4.1/GLM/Kimi/MiniMax",
        "ascend_repo_status": "仅 CANN 透传（调 npu_top_k_top_p_sample）",
        "vllm_950": "torch_npu.npu_top_k_top_p / PyTorch",
        "sglang_950": "top_k_top_p_min_p_sampling_from_logits_ascend",
        "bucket": "passthrough",
        "prio": "—",
        "progress": "CANN 透传封装，无性能替换收益（仅保 API 兼容）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.BatchPrefillWithRaggedKVCacheWrapper",
        "raw_count": 1,
        "raw_note": "SGLang 通用 Ragged Prefill Wrapper",
        "cat": "通用 Prefill",
        "targets_cnt": 2,
        "targets": "SGLang: Kimi-K3.1/MiniMax-M3",
        "ascend_repo_status": "仅 CANN FIA 透传（cann/attention/batch_prefill_ragged_fia_v1）",
        "vllm_950": "torch_npu.npu_fused_infer_attention_score",
        "sglang_950": "torch_npu.npu_fused_infer_attention_score_v2",
        "bucket": "passthrough",
        "prio": "—",
        "progress": "CANN FIA 透传，无性能替换收益（注意力性能以 FA-npu 专项推进）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.BatchDecodeWithPagedKVCacheWrapper",
        "raw_count": 1,
        "raw_note": "SGLang 通用 Paged Decode Wrapper",
        "cat": "通用 Decode",
        "targets_cnt": 1,
        "targets": "SGLang: MiniMax-M3",
        "ascend_repo_status": "仅 CANN FIA 透传（cann/attention/batch_decode_paged_fia_v1）",
        "vllm_950": "torch_npu.npu_fused_infer_attention_score",
        "sglang_950": "torch_npu.npu_fused_infer_attention_score_v2",
        "bucket": "passthrough",
        "prio": "—",
        "progress": "CANN FIA 透传，无性能替换收益",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.BatchPrefillWithPagedKVCacheWrapper",
        "raw_count": 1,
        "raw_note": "SGLang 通用 Paged Prefill Wrapper",
        "cat": "通用 Prefill",
        "targets_cnt": 1,
        "targets": "SGLang: MiniMax-M3",
        "ascend_repo_status": "仅 CANN FIA 透传（cann/attention/batch_prefill_paged_fia_v1）",
        "vllm_950": "torch_npu.npu_fused_infer_attention_score",
        "sglang_950": "torch_npu.npu_fused_infer_attention_score_v2",
        "bucket": "passthrough",
        "prio": "—",
        "progress": "CANN FIA 透传，无性能替换收益",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.mm_bf16",
        "raw_count": 1,
        "raw_note": "BF16 低延迟 GEMM",
        "cat": "BF16 GEMM",
        "targets_cnt": 2,
        "targets": "vLLM: DeepSeek-V4.1/Kimi-K3.1",
        "ascend_repo_status": "仅 CANN 透传（flashinfer/cann/gemm/mm_bf16）",
        "vllm_950": "torch.matmul / torch_npu.npu_mm",
        "sglang_950": "torch.matmul / torch_npu",
        "bucket": "passthrough",
        "prio": "—",
        "progress": "CANN 透传封装，无性能替换收益",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.gemma_rmsnorm",
        "raw_count": 1,
        "raw_note": "MiniMax-M3 Gemma RMSNorm",
        "cat": "RMSNorm",
        "targets_cnt": 1,
        "targets": "vLLM: MiniMax-M3",
        "ascend_repo_status": "仅 CANN 透传（flashinfer/cann/norm/gemma_rmsnorm）",
        "vllm_950": "torch_npu.npu_gemma_rms_norm",
        "sglang_950": "torch_npu.npu_rms_norm",
        "bucket": "passthrough",
        "prio": "—",
        "progress": "CANN 透传封装，无性能替换收益",
    },

    # --- 3C. 950 三方仓尚未实现（反哺算子仓补齐，9 项合并覆盖剩余 17 raw symbols） ---
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.comm.allreduce_fusion",
        "raw_count": 1,
        "raw_note": "AllReduce + Residual + RMSNorm 通信计算融合",
        "cat": "通信融合",
        "targets_cnt": 5,
        "targets": "vLLM: 5×Top 全覆盖(DSV4.1/GLM/Kimi/MiniMax/Step5)",
        "ascend_repo_status": "flashinfer-ascend 尚未实现（0 代码）",
        "vllm_950": "HCCL all_reduce / quantized_all_reduce + 独立 RMSNorm",
        "sglang_950": "HCCL all_reduce + torch_npu.npu_add_rms_norm",
        "bucket": "repo_gap",
        "prio": "P0缺口",
        "progress": "反哺算子仓最高频缺口（5/5 靶点全覆盖）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.top_k_top_p_sampling_from_logits",
        "raw_count": 1,
        "raw_note": "Logits 直接融合采样（免独立 Softmax）",
        "cat": "融合采样",
        "targets_cnt": 5,
        "targets": "vLLM: 5×Top 全覆盖(DSV4.1/GLM/Kimi/MiniMax/Step5)",
        "ascend_repo_status": "flashinfer-ascend 尚未实现（仅 probs 族有 CANN 透传）",
        "vllm_950": "torch_npu.npu_top_k_top_p",
        "sglang_950": "top_k_top_p_min_p_sampling_from_logits_ascend",
        "bucket": "repo_gap",
        "prio": "P1缺口",
        "progress": "反哺算子仓补齐（或直接复用 CANN 融合采样）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.mxfp8_quantize",
        "raw_count": 1,
        "raw_note": "MXFP8 动态块量化",
        "cat": "MXFP8 量化",
        "targets_cnt": 3,
        "targets": "SGLang: GLM-5.3；vLLM: DeepSeek-V4.1/Kimi-K3.1",
        "ascend_repo_status": "flashinfer-ascend 尚未实现（0 代码）",
        "vllm_950": "torch_npu.npu_dynamic_mx_quant",
        "sglang_950": "torch.ops.npu.npu_dynamic_mx_quant",
        "bucket": "repo_gap",
        "prio": "P0缺口",
        "progress": "反哺算子仓（评估是否需自研融合量化超越 npu_dynamic_mx_quant）",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.BatchMLAPagedAttentionWrapper",
        "raw_count": 1,
        "raw_note": "SGLang 通用 MLA Paged Attention",
        "cat": "MLA 分页注意",
        "targets_cnt": 2,
        "targets": "SGLang: Kimi-K3.1/MiniMax-M3",
        "ascend_repo_status": "flashinfer-ascend 尚未实现同名 Wrapper（仅模型专用 sparse_flash_mla）",
        "vllm_950": "torch_npu.npu_fused_infer_attention_score (MLA)",
        "sglang_950": "AscendMLABackend (torch_npu.npu_fused_infer_attention_score_v2)",
        "bucket": "repo_gap",
        "prio": "P0缺口",
        "progress": "反哺算子仓补齐通用 MLA Wrapper",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.mm_mxfp8 (+ _cute_dsl_gemm_mxfp8_runner)",
        "raw_count": 2,
        "raw_note": "含 CuTe DSL MXFP8 GEMM runner",
        "cat": "MXFP8 GEMM",
        "targets_cnt": 2,
        "targets": "vLLM: DeepSeek-V4.1/Kimi-K3.1",
        "ascend_repo_status": "flashinfer-ascend 尚未实现（0 代码）",
        "vllm_950": "torch_npu.npu_quant_matmul (MXFP8)",
        "sglang_950": "torch_npu.npu_quant_matmul (MXFP8)",
        "bucket": "repo_gap",
        "prio": "P0缺口",
        "progress": "反哺算子仓补齐 950 MXFP8 GEMM 原生核",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.fused_add_rmsnorm_quant (+ rmsnorm_quant)",
        "raw_count": 2,
        "raw_note": "RMSNorm + 残差 + 量化融合",
        "cat": "Norm+量化融合",
        "targets_cnt": 1,
        "targets": "SGLang: DeepSeek-V4.1",
        "ascend_repo_status": "flashinfer-ascend 尚未实现（仅无量化 rmsnorm CANN 透传）",
        "vllm_950": "torch_npu.npu_add_rms_norm_quant",
        "sglang_950": "torch_npu.npu_add_rms_norm + npu_dynamic_mx_quant",
        "bucket": "repo_gap",
        "prio": "P1缺口",
        "progress": "反哺算子仓补齐 Norm+MXFP8 融合核",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.decode/prefill.trtllm_* & xqa_batch_decode (+ FP4Tensor)",
        "raw_count": 4,
        "raw_note": "含 trtllm_batch_decode / xqa_batch_decode / trtllm_batch_context / FP4Tensor",
        "cat": "TRTLLM/XQA 注意力",
        "targets_cnt": 1,
        "targets": "vLLM: MiniMax-M3",
        "ascend_repo_status": "flashinfer-ascend 尚未实现（属 NVIDIA TRT-LLM 专用后端）",
        "vllm_950": "torch_npu.npu_fused_infer_attention_score",
        "sglang_950": "torch_npu.npu_fused_infer_attention_score_v2",
        "bucket": "repo_gap",
        "prio": "P1缺口",
        "progress": "昇腾侧由 FA-npu / CANN FIA 承接，不照搬 TRT-LLM 接口",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.concat_mla_kv_quant_fp8 / top_k_ragged_transform / decode_cp_a2a",
        "raw_count": 4,
        "raw_note": "含 decode_cp_a2a_allocate & init_workspace (Kimi 专用4项)",
        "cat": "Kimi 专用融合",
        "targets_cnt": 1,
        "targets": "vLLM & SGLang: Kimi-K3.1-Pro",
        "ascend_repo_status": "flashinfer-ascend 尚未实现（950 仓另有 kimi_v3_1.indexer_prolog/gmm）",
        "vllm_950": "vllm_ascend 仓内自定义 Ascend C / HCCL",
        "sglang_950": "sgl_kernel_npu / HCCL",
        "bucket": "repo_gap",
        "prio": "P1缺口",
        "progress": "反哺算子仓按 Kimi-K3.1 瓶颈排期补齐",
    },
    {
        "repo": "FlashInfer",
        "cuda_api": "flashinfer.trtllm_fp4_block_scale_routed_moe",
        "raw_count": 1,
        "raw_note": "DSV4.1 MXFP4 块缩放路由 MoE",
        "cat": "FP4 路由 MoE",
        "targets_cnt": 1,
        "targets": "vLLM: DeepSeek-V4.1",
        "ascend_repo_status": "flashinfer-ascend 尚未实现（仅 FP8 CANN 透传 MoE）",
        "vllm_950": "torch_npu.npu_grouped_matmul / MegaMoe",
        "sglang_950": "torch_npu.npu_grouped_matmul",
        "bucket": "repo_gap",
        "prio": "P1缺口",
        "progress": "反哺算子仓补齐 950 FP4/MXFP4 MoE 原生核",
    },
]

# Appendix: High-value Ascend 950 native ops already built in fla_npu / flashinfer-ascend
# targeting 5xTop / Qwen bottlenecks even when CUDA used DeepGEMM / FlashMLA / framework Triton.
ASCEND_EXTENSION_ROWS = [
    {
        "repo": "fla_npu",
        "api": "fla_npu.ops.ascendc.kda_recoverssm_commit_compact_fused",
        "cat": "KDA MTP 回滚融合",
        "models": "GLM-5.3 / Kimi-K3.1",
        "vllm_950": "vllm_ascend.ops.triton.kda.recoverssm + torch.ops.vllm.kda_state_{gather,scatter}",
        "sglang_950": "spec_utils.relayed_commit_state_slots + sgl_kernel_npu.kda_target_verify",
        "prio": "P0",
        "note": "CUDA 侧走框架内拆分核；昇腾 950 已做单核融合，两框架均待适配",
    },
    {
        "repo": "fla_npu",
        "api": "fla_npu.ops.ascendc.recurrent_gated_delta_rule",
        "cat": "GDN Decode",
        "models": "Qwen3-Next / Qwen3.5",
        "vllm_950": "已接 fla_npu.ops.ascendc.recurrent_gated_delta_rule",
        "sglang_950": "torch.ops.npu.recurrent_gated_delta_rule",
        "prio": "P1",
        "note": "非 5×Top 但在主流 Qwen3-Next/3.5 高频，可在现成 950 容器立即 PK",
    },
    {
        "repo": "flashinfer-ascend",
        "api": "flashinfer.glm_v5.quant_sparse_flash_attention",
        "cat": "稀疏全注意力",
        "models": "GLM-5.3",
        "vllm_950": "torch.ops._C_ascend.npu_sparse_flash_attention",
        "sglang_950": "torch_npu.npu_sparse_flash_attention",
        "prio": "P0",
        "note": "CUDA 侧走 FlashMLA/DeepSelect；昇腾 950 已提供原生自研核，待 PK 接入",
    },
    {
        "repo": "flashinfer-ascend",
        "api": "flashinfer.kimi_v3_1.grouped_matmul_situ_quant",
        "cat": "MoE 分组矩阵乘",
        "models": "Kimi-K3.1",
        "vllm_950": "torch_npu.npu_grouped_matmul / torch.ops._C_ascend.gmm_swiglu_oai_mx_quant",
        "sglang_950": "torch.ops.npu.npu_grouped_matmul_swiglu_quant_v2",
        "prio": "P1",
        "note": "CUDA 侧走 DeepGEMM；昇腾 950 已提供原生自研核，排在稀疏 MLA 之后 PK",
    },
]


def verify_totals():
    raw_by_repo = Counter()
    logical_by_repo = Counter()
    by_bucket = Counter()
    repo_bucket = Counter()
    for r in CUDA_BASELINE_ROWS:
        raw_by_repo[r["repo"]] += r["raw_count"]
        logical_by_repo[r["repo"]] += 1
        by_bucket[r["bucket"]] += 1
        repo_bucket[(r["repo"], r["bucket"])] += 1

    assert raw_by_repo["FA"] == 16, raw_by_repo
    assert raw_by_repo["FLA"] == 31, raw_by_repo  # 23 fla + 2 FlashKDA + 6 causal-conv1d
    assert raw_by_repo["FlashInfer"] == 31, raw_by_repo
    assert sum(raw_by_repo.values()) == 78
    assert sum(logical_by_repo.values()) == 32
    assert sum(by_bucket.values()) == 32
    return raw_by_repo, logical_by_repo, by_bucket, repo_bucket


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def bucket_badge(bucket: str) -> str:
    m = {
        "done": ('<span class="tag tag-done">已闭环</span>', "已闭环"),
        "adapt": ('<span class="tag tag-adapt">950原生·待适配</span>', "待适配"),
        "passthrough": ('<span class="tag tag-pass">CANN透传·非替代</span>', "CANN透传"),
        "repo_gap": ('<span class="tag tag-gap">仓缺失·反哺补齐</span>', "反哺算子仓"),
    }
    return m[bucket][0]


def build_master_html(raw_by_repo, logical_by_repo, by_bucket, repo_bucket) -> str:
    rows_html = []
    prev_repo = None
    for idx, r in enumerate(CUDA_BASELINE_ROWS, 1):
        sep = ' class="sep"' if prev_repo and prev_repo != r["repo"] else ""
        if r["bucket"] == "done":
            row_cls = "row-done" + (" sep" if sep else "")
        else:
            row_cls = "sep" if sep else ""
        cls_attr = f' class="{row_cls}"' if row_cls else ""
        prev_repo = r["repo"]

        prio_cls = "p0" if "P0" in r["prio"] else ("p1" if "P1" in r["prio"] else "p2")
        rows_html.append(f"""
        <tr{cls_attr} data-repo="{esc(r['repo'])}" data-bucket="{esc(r['bucket'])}">
          <td class="c idx">{idx}</td>
          <td class="c repo-cell"><span class="repo-pill repo-{esc(r['repo'].lower())}">{esc(r['repo'])}</span></td>
          <td class="api">
            <div>{esc(r['cuda_api'])}</div>
            <div class="subnote">归并 {r['raw_count']} 符号 · {esc(r['raw_note'])}</div>
          </td>
          <td class="c">{esc(r['cat'])}</td>
          <td><b>{r['targets_cnt']} 靶点</b><br><span class="subnote">{esc(r['targets'])}</span></td>
          <td>{esc(r['ascend_repo_status'])}</td>
          <td class="iface">{esc(r['vllm_950'])}</td>
          <td class="iface">{esc(r['sglang_950'])}</td>
          <td class="c">{bucket_badge(r['bucket'])}</td>
          <td class="c"><span class="{prio_cls}">{esc(r['prio'])}</span></td>
          <td>{esc(r['progress'])}</td>
        </tr>""")

    ext_html = []
    for idx, r in enumerate(ASCEND_EXTENSION_ROWS, 1):
        prio_cls = "p0" if r["prio"] == "P0" else "p1"
        ext_html.append(f"""
        <tr>
          <td class="c idx">E{idx}</td>
          <td class="c"><b>{esc(r['repo'])}</b></td>
          <td class="api">{esc(r['api'])}</td>
          <td class="c">{esc(r['cat'])}</td>
          <td>{esc(r['models'])}</td>
          <td class="iface">{esc(r['vllm_950'])}</td>
          <td class="iface">{esc(r['sglang_950'])}</td>
          <td class="c"><span class="{prio_cls}">{esc(r['prio'])}</span></td>
          <td>{esc(r['note'])}</td>
        </tr>""")

    native_ready_total = by_bucket["done"] + by_bucket["adapt"]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>昇腾 950 三方算子适配全景总表（基于 5×Top CUDA 固定靶基线）</title>
<style>
  :root{{
    --red:#C00000; --red-d:#8E0A0A; --red-soft:#FBF2F2;
    --t1:#111827; --t2:#3F4654; --t3:#6B7280;
    --line:#D5D9DF; --line-l:#ECEEF2; --bg:#F5F6F8; --paper:#FFFFFF;
  }}
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{
    font-family:"Microsoft YaHei","微软雅黑","PingFang SC","Hiragino Sans GB",sans-serif;
    background:var(--bg);color:var(--t1);padding:20px 24px 36px;line-height:1.45;
  }}
  .wrap{{
    max-width:1620px;margin:0 auto;background:var(--paper);
    border-top:4px solid var(--red);box-shadow:0 6px 24px rgba(17,24,39,.07);
    padding:22px 26px 28px;
  }}
  .hd{{
    display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:12px;
    border-bottom:2px solid var(--red);padding-bottom:10px;margin-bottom:14px;
  }}
  .hd h1{{font-size:21px;font-weight:700;color:var(--red)}}
  .hd .sub{{font-size:12px;color:var(--t3);margin-top:3px}}
  .hd .meta{{font-size:11.5px;color:var(--t3);text-align:right}}

  /* 漏斗总览条 */
  .kpi-bar{{
    display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:14px;
  }}
  .kpi{{
    border:1px solid var(--line);border-top:2.5px solid var(--t2);padding:9px 11px;background:#fff;
  }}
  .kpi.red{{border-top-color:var(--red);background:var(--red-soft)}}
  .kpi .k-lbl{{font-size:11px;color:var(--t3)}}
  .kpi .k-val{{font-size:20px;font-weight:700;color:var(--t1);margin:2px 0}}
  .kpi.red .k-val{{color:var(--red)}}
  .kpi .k-sub{{font-size:10.5px;color:var(--t2)}}

  /* 筛选栏 */
  .toolbar{{
    display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;
    margin-bottom:10px;padding:8px 10px;background:#F8F9FB;border:1px solid var(--line-l);
  }}
  .fgrp{{display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:11.5px;color:var(--t2)}}
  .btn{{
    border:1px solid var(--line);background:#fff;color:var(--t2);
    padding:3px 10px;font-size:11.5px;cursor:pointer;border-radius:2px;
  }}
  .btn.active{{background:var(--red);color:#fff;border-color:var(--red);font-weight:700}}
  .cnt-tip{{font-size:11.5px;color:var(--t3)}}

  .sec-h{{
    font-size:14px;font-weight:700;color:var(--red);margin:16px 0 7px;
    padding-bottom:4px;border-bottom:1.5px solid var(--red);
    display:flex;justify-content:space-between;align-items:baseline;
  }}
  .sec-h span{{font-size:11px;font-weight:400;color:var(--t3)}}

  table{{width:100%;border-collapse:collapse;table-layout:fixed}}
  th{{
    background:var(--red);color:#fff;font-size:11px;font-weight:700;
    padding:7px 6px;border:1px solid var(--red);text-align:left;line-height:1.25;
  }}
  th.sub{{background:var(--red-d)}}
  th.c,td.c{{text-align:center}}
  td{{
    border:1px solid var(--line);padding:6px;font-size:11px;color:var(--t2);
    vertical-align:middle;word-break:break-word;line-height:1.35;
  }}
  tr.sep td{{border-top:2px solid var(--t2)}}
  tr.row-done td{{background:#FFF8F8}}
  td.idx{{color:var(--t3);font-weight:700}}
  td.api{{
    font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    font-size:10.5px;font-weight:700;color:var(--t1);
  }}
  td.iface{{
    font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    font-size:10.2px;color:var(--t2);
  }}
  .subnote{{
    font-family:"Microsoft YaHei","PingFang SC",sans-serif;
    font-size:10px;font-weight:400;color:var(--t3);margin-top:2px;
  }}
  .repo-pill{{
    display:inline-block;padding:2px 6px;border-radius:2px;font-size:10.5px;font-weight:700;
  }}
  .repo-fla{{background:#FDECEC;color:var(--red)}}
  .repo-fa{{background:#EEF2FF;color:#1E3A8A}}
  .repo-flashinfer{{background:#F3F4F6;color:#111827}}

  .tag{{
    display:inline-block;padding:2px 6px;border-radius:2px;font-size:10px;font-weight:700;white-space:nowrap;
  }}
  .tag-done{{background:var(--red);color:#fff}}
  .tag-adapt{{background:#FDECEC;color:var(--red);border:1px solid #F3BABA}}
  .tag-pass{{background:#F3F4F6;color:#4B5563;border:1px solid #D1D5DB}}
  .tag-gap{{background:#FFF7ED;color:#9A3412;border:1px solid #FDBA74}}

  .p0{{color:var(--red);font-weight:700}}
  .p1{{color:#1F2937;font-weight:700}}
  .p2{{color:#6B7280}}

  .foot{{
    margin-top:14px;padding:10px 12px;background:#F8F9FB;border-left:3px solid var(--red);
    font-size:11px;color:var(--t2);line-height:1.55;
  }}
  .foot b{{color:var(--t1)}}
</style>
</head>
<body>
<div class="wrap">
  <div class="hd">
    <div>
      <h1>昇腾 950 三方算子接入全景总表（基于 5×Top CUDA 固定靶调用基线）</h1>
      <div class="sub">以 vLLM / SGLang 在 5×Top 模型（DeepSeek-V4.1 · GLM-5.3 · Kimi-K3.1 · MiniMax-M3 · Step-5）CUDA 侧实际调用的 FLA / FA / FlashInfer 算子为目标基线，逐一闭环核验</div>
    </div>
    <div class="meta">硬件：Ascend 950 (arch35)<br>基线来源：固定靶算子调用-20261214 · 源码核验：2026-12-28</div>
  </div>

  <!-- 闭环漏斗总览 -->
  <div class="kpi-bar">
    <div class="kpi red">
      <div class="k-lbl">CUDA 固定靶基线（三仓）</div>
      <div class="k-val">32 项</div>
      <div class="k-sub">原始 78 符号（FLA含归口 6 · FA 5 · FI 21）</div>
    </div>
    <div class="kpi red">
      <div class="k-lbl">950 原生可用（框架主战场）</div>
      <div class="k-val">{native_ready_total} 项</div>
      <div class="k-sub">已闭环 {by_bucket['done']} 项 + 待适配 {by_bucket['adapt']} 项</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">① 框架已接入闭环</div>
      <div class="k-val">{by_bucket['done']} 项</div>
      <div class="k-sub">KDA 族（SGLang PR #61830）</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">② 原生就绪·框架待适配</div>
      <div class="k-val">{by_bucket['adapt']} 项</div>
      <div class="k-sub">FLA({repo_bucket[('FLA','adapt')]}) + FA({repo_bucket[('FA','adapt')]}) + FI({repo_bucket[('FlashInfer','adapt')]})</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">③ 仅 CANN 透传（非替代）</div>
      <div class="k-val">{by_bucket['passthrough']} 项</div>
      <div class="k-sub">采样(4) · 通用Attn(3) · BF16/Norm(2)</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">④ 算子仓缺失（反哺需求）</div>
      <div class="k-val">{by_bucket['repo_gap']} 项</div>
      <div class="k-sub">AllReduce · MXFP8 · RMSNormGated 等</div>
    </div>
  </div>

  <!-- 交互筛选栏 -->
  <div class="toolbar">
    <div class="fgrp" id="repoFilters">
      <b>算子仓：</b>
      <button class="btn active" data-val="ALL">全部 (32)</button>
      <button class="btn" data-val="FLA">FLA含归口 ({logical_by_repo['FLA']}项 / {raw_by_repo['FLA']}符号)</button>
      <button class="btn" data-val="FA">FA ({logical_by_repo['FA']}项 / {raw_by_repo['FA']}符号)</button>
      <button class="btn" data-val="FlashInfer">FlashInfer ({logical_by_repo['FlashInfer']}项 / {raw_by_repo['FlashInfer']}符号)</button>
    </div>
    <div class="fgrp" id="bucketFilters">
      <b>闭环分流：</b>
      <button class="btn active" data-val="ALL">全部</button>
      <button class="btn" data-val="done">已闭环 ({by_bucket['done']})</button>
      <button class="btn" data-val="adapt">950原生·待适配 ({by_bucket['adapt']})</button>
      <button class="btn" data-val="passthrough">CANN透传 ({by_bucket['passthrough']})</button>
      <button class="btn" data-val="repo_gap">反哺算子仓 ({by_bucket['repo_gap']})</button>
    </div>
    <div class="cnt-tip" id="cntTip">当前显示 32 / 32 项</div>
  </div>

  <div class="sec-h">
    一、5×Top CUDA 固定靶三方算子全景核验总表（32 项逻辑 API = 78 个原始调用符号，零遗漏）
    <span>按「FLA(含FlashKDA/causal-conv1d归口) → FA → FlashInfer」排序</span>
  </div>

  <table id="mainTbl">
    <colgroup>
      <col style="width:34px">
      <col style="width:74px">
      <col style="width:215px">
      <col style="width:86px">
      <col style="width:155px">
      <col style="width:175px">
      <col style="width:185px">
      <col style="width:185px">
      <col style="width:102px">
      <col style="width:52px">
      <col style="width:auto">
    </colgroup>
    <thead>
      <tr>
        <th class="c">#</th>
        <th class="c">算子仓</th>
        <th>CUDA 侧调用 API（固定靶基线）</th>
        <th class="c">类别</th>
        <th>CUDA 调用靶点（框架×模型）</th>
        <th>昇腾 950 三方仓承接状态</th>
        <th>vLLM-Ascend 950 同点位现状</th>
        <th>SGLang 950 同点位现状</th>
        <th class="c sub">闭环分流</th>
        <th class="c sub">优先</th>
        <th class="sub">当前进展与动作</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>

  <div class="sec-h">
    二、附录：昇腾 950 三方仓已就绪的延伸高价值原生算子（CUDA 侧走非三仓路径，但具显著框架替代收益）
    <span>单列附录，确保与主表 5×Top CUDA 基线口径严格分离、互不混淆</span>
  </div>

  <table>
    <colgroup>
      <col style="width:40px">
      <col style="width:110px">
      <col style="width:270px">
      <col style="width:110px">
      <col style="width:125px">
      <col style="width:240px">
      <col style="width:230px">
      <col style="width:50px">
      <col style="width:auto">
    </colgroup>
    <thead>
      <tr>
        <th class="c">编号</th>
        <th class="c">昇腾算子仓</th>
        <th>昇腾 950 原生算子 API</th>
        <th class="c">类别</th>
        <th>适用模型</th>
        <th>vLLM-Ascend 950 同点位现状</th>
        <th>SGLang 950 同点位现状</th>
        <th class="c sub">优先</th>
        <th class="sub">纳入原因与推进计划</th>
      </tr>
    </thead>
    <tbody>
      {''.join(ext_html)}
    </tbody>
  </table>

  <div class="foot">
    <b>口径与治理原则说明：</b><br>
    1. <b>严守需求拉动基线</b>：主表 32 项 100% 覆盖 <code>固定靶算子仓调用-vLLM/SGLang-20261214.xlsx</code> 中 FLA(23)+归口 FlashKDA(2)/causal-conv1d(6)、FA(16)、FlashInfer(31) 共 78 个 CUDA 侧实际调用符号（内部 C++/CuTe/Triton 子符号已合并至对应逻辑 API 并标注数量）。<br>
    2. <b>三向精准分流</b>：① <b>950 原生已就绪</b> → 进入「950 单算子 L2-Flush/ACLGraph PK → 整网精度/性能验证 → 框架社区标准 PR」闭环；② <b>仅 CANN 透传</b> → 底层仍调用 <code>torch_npu.*</code>，不做无收益套壳替换；③ <b>算子仓缺失</b> → 输出标准化需求清单反哺三方算子仓排期建设。<br>
    3. <b>P0/P1 定级原则</b>：P0 = 命中 5×Top 核心推理主干热点 + 950 原生已就绪（或 5/5 最高频仓缺口）+ 预期净加速明确或亟需定性；P1 = 次高频、ViT/演进路径或现有官方算子较强需二次评估项。
  </div>
</div>

<script>
(function(){{
  let curRepo = "ALL", curBucket = "ALL";
  const rows = Array.from(document.querySelectorAll("#mainTbl tbody tr"));
  const tip = document.getElementById("cntTip");
  function apply(){{
    let shown = 0;
    rows.forEach(tr => {{
      const ok = (curRepo === "ALL" || tr.dataset.repo === curRepo) &&
                 (curBucket === "ALL" || tr.dataset.bucket === curBucket);
      tr.style.display = ok ? "" : "none";
      if (ok) shown++;
    }});
    tip.textContent = "当前显示 " + shown + " / " + rows.length + " 项";
  }}
  document.querySelectorAll("#repoFilters .btn").forEach(b => b.onclick = () => {{
    document.querySelectorAll("#repoFilters .btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active"); curRepo = b.dataset.val; apply();
  }});
  document.querySelectorAll("#bucketFilters .btn").forEach(b => b.onclick = () => {{
    document.querySelectorAll("#bucketFilters .btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active"); curBucket = b.dataset.val; apply();
  }});
}})();
</script>
</body>
</html>
"""


def build_ppt_html(raw_by_repo, logical_by_repo, by_bucket, repo_bucket) -> str:
    native_ready_total = by_bucket["done"] + by_bucket["adapt"]
    # 12 high-signal representative rows anchored on the CUDA 5xTop fixed-target baseline
    # Grouped cleanly: FLA (3) -> FA (4) -> FlashInfer (5)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>昇腾 950 三方算子接入规划与进展（基于 5×Top CUDA 固定靶基线）</title>
<style>
  :root{{
    --red:#C00000; --red-d:#8E0A0A; --red-soft:#FBF2F2;
    --t1:#111827; --t2:#3F4654; --t3:#6B7280;
    --line:#D5D9DF; --line-l:#E8EBEF;
    --stage:#ECEEF2; --paper:#FFFFFF;
  }}
  *{{box-sizing:border-box;margin:0;padding:0}}
  html,body{{
    width:100%;height:100%;overflow:hidden;
    font-family:"Microsoft YaHei","微软雅黑","PingFang SC","Hiragino Sans GB",sans-serif;
    background:var(--stage);color:var(--t1);-webkit-font-smoothing:antialiased;
  }}
  .stage{{
    width:100vw;height:100vh;display:flex;align-items:center;justify-content:center;
    padding:12px 16px;
  }}
  .deck{{
    width:1280px;height:720px;position:relative;transform-origin:center center;
    background:var(--paper);box-shadow:0 12px 36px rgba(17,24,39,.10);overflow:hidden;
  }}
  .slide{{
    position:absolute;inset:0;width:1280px;height:720px;background:var(--paper);
    display:flex;flex-direction:column;padding:18px 24px 14px;
  }}
  b{{font-weight:700;color:var(--t1)}}

  /* 顶部标题栏 */
  .hd{{
    flex-shrink:0;display:flex;justify-content:space-between;align-items:flex-end;
    border-bottom:2px solid var(--red);padding-bottom:6px;margin-bottom:9px;
  }}
  .hd h1{{font-size:19.5px;font-weight:700;color:var(--red);line-height:1.25}}
  .hd .meta{{font-size:9.8px;color:var(--t3);text-align:right;line-height:1.35}}

  /* 左右主体：左统一总表 + 右极简文字 */
  .main{{
    flex:1;min-height:0;
    display:grid;grid-template-columns:2.35fr 1fr;gap:16px;
  }}

  /* ═══ 左侧：基于 CUDA 固定靶基线的极简汇报总表 ═══ */
  .left{{display:flex;flex-direction:column;min-height:0}}
  .tcap{{
    flex-shrink:0;display:flex;justify-content:space-between;align-items:baseline;
    padding-bottom:4px;margin-bottom:5px;border-bottom:1.5px solid var(--red);
  }}
  .tcap .tt{{font-size:12px;font-weight:700;color:var(--red)}}
  .tcap .tn{{font-size:9.2px;color:var(--t2)}}
  .tcap .tn b{{color:var(--red)}}

  .tbl{{width:100%;border-collapse:collapse;table-layout:fixed;flex:1}}
  .tbl th{{
    background:var(--red);color:#fff;font-size:9.5px;font-weight:700;
    padding:4.2px 4.5px;text-align:left;line-height:1.18;border:1px solid var(--red);
  }}
  .tbl th.sub{{background:var(--red-d)}}
  .tbl th.c,.tbl td.c{{text-align:center}}
  .tbl td{{
    border:1px solid var(--line);padding:2.3px 4.2px;font-size:8.5px;
    color:var(--t2);line-height:1.19;vertical-align:middle;word-break:break-word;
  }}
  .tbl td.grp{{
    background:var(--red-soft);text-align:center;vertical-align:middle;padding:3.5px;
  }}
  .tbl td.grp .gn{{font-size:10px;font-weight:700;color:var(--red);line-height:1.2}}
  .tbl td.grp .gc{{display:block;font-size:9.3px;font-weight:700;color:var(--t1);margin-top:2px}}
  .tbl td.grp .gs{{display:block;font-size:8.2px;font-weight:400;color:var(--t3);margin-top:2px;line-height:1.2}}

  .tbl td.api{{
    font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    font-size:8.6px;font-weight:700;color:var(--t1);
  }}
  .tbl td.api .map{{
    display:block;font-family:"Microsoft YaHei","PingFang SC",sans-serif;
    font-size:8.1px;font-weight:400;color:var(--t3);margin-top:1px;
  }}
  .tbl td.iface{{font-size:8.5px;color:var(--t2);line-height:1.22}}
  .tbl td.iface .fn{{
    font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    font-size:8.3px;color:var(--t1);
  }}
  .tbl td.iface .nt{{color:var(--t3);font-size:8.2px}}
  .tbl tr.sep td{{border-top:1.8px solid var(--t2)}}
  .tbl tr.hi td{{background:#FFF8F8}}
  .tbl tr.hi td.grp{{background:var(--red-soft)}}
  .tbl tr.muted td{{background:#FAFAFB}}
  .tbl tr.muted td.grp{{background:var(--red-soft)}}

  .p0{{color:var(--red);font-weight:700}}
  .p1{{color:#1F2937;font-weight:700}}
  .p2{{color:var(--t3);font-weight:700}}
  .prog-ok{{color:var(--t1);line-height:1.22}}
  .prog-ok b{{color:var(--red)}}
  .prog-gap{{color:#9A3412;font-weight:700}}
  .prog-pass{{color:var(--t3)}}
  .prog-wait{{color:var(--t2)}}

  .foot-note{{
    flex-shrink:0;margin-top:4px;font-size:8.4px;color:var(--t3);line-height:1.32;
  }}
  .foot-note b{{color:var(--t2)}}
  .foot-note code{{
    font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    font-size:8.2px;color:var(--t2);background:#F3F4F6;padding:0 3px;border-radius:2px;
  }}

  /* ═══ 右侧：极简无卡片 1、2、3 分节 ═══ */
  .right{{
    display:flex;flex-direction:column;justify-content:space-between;
    border-left:1px solid var(--line);padding-left:14px;min-height:0;
  }}
  .sec{{display:flex;flex-direction:column}}
  .sec-t{{
    font-size:12.5px;font-weight:700;color:var(--red);
    padding-bottom:3.5px;margin-bottom:6.5px;border-bottom:2px solid var(--red);
  }}
  .sec.dark .sec-t{{color:var(--t1);border-bottom-color:var(--t1)}}

  .plist{{list-style:none;display:flex;flex-direction:column;gap:6.5px}}
  .plist li{{font-size:10.8px;color:var(--t2);line-height:1.5}}
  .plist li .no{{color:var(--red);font-weight:700;margin-right:3px}}
  .sec.dark .plist li .no{{color:var(--t1)}}
  .plist li b{{color:var(--t1)}}
  .plist li .hi{{color:var(--red);font-weight:700}}
  .plist li code{{
    font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    font-size:9.5px;color:var(--t1);background:#F3F4F6;padding:0 2.5px;border-radius:2px;
  }}
  .divider{{height:1px;background:var(--line-l);margin:2px 0}}

  @page{{size:1280px 720px;margin:0}}
  @media print{{
    body,.stage{{background:#fff;padding:0;width:1280px;height:720px}}
    .deck{{box-shadow:none;transform:none!important}}
  }}
</style>
</head>
<body>
<div class="stage">
  <div class="deck" id="deck">
    <div class="slide">

      <!-- 顶部标题 -->
      <div class="hd">
        <h1>昇腾 950 三方算子接入推理框架：基于 CUDA 固定靶基线的排期规划与进展</h1>
        <div class="meta">基线：5×Top 固定靶 CUDA 调用（78符号→32项API） ｜ 硬件：Ascend 950 ｜ 2026-12-28</div>
      </div>

      <!-- 主体：左统一简表 + 右极简文字 -->
      <div class="main">

        <!-- 左侧：基于 CUDA 固定靶基线的代表算子简表（FLA 5 → FA 4 → FlashInfer 5） -->
        <div class="left">
          <div class="tcap">
            <span class="tt">三方仓 CUDA 固定靶高频算子对标与昇腾 950 接入进展（精选 14 项核心代表）</span>
            <span class="tn">32项基线分流：原生就绪 <b>{native_ready_total}</b>（已闭环<b>{by_bucket['done']}</b>/待适配<b>{by_bucket['adapt']}</b>）· CANN透传 {by_bucket['passthrough']} · 反哺仓缺口 {by_bucket['repo_gap']}</span>
          </div>

          <table class="tbl">
            <colgroup>
              <col style="width:66px">
              <col style="width:146px">
              <col style="width:56px">
              <col style="width:76px">
              <col style="width:162px">
              <col style="width:162px">
              <col style="width:36px">
              <col style="width:auto">
            </colgroup>
            <thead>
              <tr>
                <th class="c">算子仓<br><span style="font-weight:400;font-size:8px">(CUDA基线/950)</span></th>
                <th>CUDA 固定靶基线 API</th>
                <th class="c">类别</th>
                <th>CUDA 靶点模型</th>
                <th>vLLM-Ascend 950 现状</th>
                <th>SGLang 950 现状</th>
                <th class="c sub">优先</th>
                <th class="sub">当前进展 / 动作</th>
              </tr>
            </thead>
            <tbody>
              <!-- 1. FLA (5) -->
              <tr class="hi">
                <td class="grp" rowspan="5">
                  <span class="gn">FLA</span>
                  <span class="gc">基线 {logical_by_repo['FLA']} 项</span>
                  <span class="gs">含FlashKDA/<br>conv1d归口<br>原生5 · 缺1</span>
                </td>
                <td class="api">fla.ops.fused_recurrent_kda<span class="map">→ fla_npu.recurrent_kda</span></td>
                <td class="c">KDA<br>Decode</td>
                <td>GLM-5.3<br>Kimi-K3.1</td>
                <td class="iface"><span class="fn">fla_npu.ops.ascendc.recurrent_kda</span></td>
                <td class="iface"><span class="nt">原 Triton →</span> 已接 <span class="fn">fla_npu.recurrent_kda</span></td>
                <td class="c"><span class="p0">P0</span></td>
                <td class="prog-ok">完成适配闭环，PR #61830 已提交；单算子 <b>1.48x–12.82x</b>，整网 <b>1.12x–1.75x</b></td>
              </tr>
              <tr class="hi">
                <td class="api">fla.ops.chunk_kda (+FlashKDA)<span class="map">→ fla_npu.chunk_kda_fwd (C=32)</span></td>
                <td class="c">KDA<br>Prefill</td>
                <td>GLM-5.3<br>Kimi-K3.1</td>
                <td class="iface"><span class="fn">fla_npu.ops.ascendc.chunk_kda_fwd</span></td>
                <td class="iface"><span class="nt">原 Triton →</span> 已接 <span class="fn">fla_npu.chunk_kda_fwd</span></td>
                <td class="c"><span class="p0">P0</span></td>
                <td class="prog-ok">完成适配闭环，PR #61830 已提交；单算子 <b>3.00x–7.16x</b>，整网 <b>1.18x–1.53x</b></td>
              </tr>
              <tr>
                <td class="api">kda_recoverssm_commit_compact<span class="map">→ fla_npu MTP融合核(延伸P0)</span></td>
                <td class="c">KDA<br>MTP回滚</td>
                <td>GLM-5.3<br>Kimi-K3.1</td>
                <td class="iface"><span class="fn">triton.kda.recoverssm</span> + <span class="fn">kda_state_{{gather,scatter}}</span></td>
                <td class="iface"><span class="fn">relayed_commit_state_slots</span> + <span class="fn">kda_target_verify</span></td>
                <td class="c"><span class="p0">P0</span></td>
                <td class="prog-wait">待适配（替换两框架拆分回滚路径）</td>
              </tr>
              <tr>
                <td class="api">causal_conv1d_fn / update<span class="map">→ 归口fla_npu Triton (原conv1d仓)</span></td>
                <td class="c">因果<br>卷积</td>
                <td>GLM-5.3<br>Kimi-K3.1</td>
                <td class="iface"><span class="fn">vllm_ascend...triton.causal_conv1d</span></td>
                <td class="iface"><span class="fn">sgl_kernel_npu.mamba.causal_conv1d</span></td>
                <td class="c"><span class="p1">P1</span></td>
                <td class="prog-wait">待 PK（对比框架现有 Triton / sgl_kernel_npu）</td>
              </tr>
              <tr class="muted">
                <td class="api">fla.modules.norm.rms_norm_gated<span class="map">→ fla_npu 尚未实现</span></td>
                <td class="c">门控<br>Norm</td>
                <td>Kimi-K3.1</td>
                <td class="iface">框架内 Triton / PyTorch 回退</td>
                <td class="iface"><span class="fn">sglang.kernels...layernorm_gated</span> (Triton)</td>
                <td class="c"><span class="p1">P1缺</span></td>
                <td class="prog-gap">反哺 fla_npu 补齐 Ascend C</td>
              </tr>

              <!-- 2. FA (4) -->
              <tr class="sep">
                <td class="grp" rowspan="4">
                  <span class="gn">FA</span>
                  <span class="gc">基线 {logical_by_repo['FA']} 项</span>
                  <span class="gs">原生就绪 4<br>官方替代 1</span>
                </td>
                <td class="api">flash_attn_varlen_func (FA3)<span class="map">→ flash_attn_npu_3.varlen_func</span></td>
                <td class="c">FA3 变长<br>注意力</td>
                <td>5×Top全覆盖<br>(含MLA Prefill)</td>
                <td class="iface">默认走 <span class="fn">torch_npu.npu_fused_infer_attention_score</span> <span class="nt">(未接FA3)</span></td>
                <td class="iface">默认走 <span class="fn">torch_npu.npu_fused_infer_attention_score_v2</span> <span class="nt">(未接FA3)</span></td>
                <td class="c"><span class="p0">P0</span></td>
                <td class="prog-wait">待适配（重点专项：先 PK FIA 后铺变长接入）</td>
              </tr>
              <tr>
                <td class="api">get_scheduler_metadata<span class="map">→ fa3.flash_attn_with_kvcache</span></td>
                <td class="c">FA3 分页<br>注意力</td>
                <td>MiniMax-M3<br>Step-5 / Qwen3</td>
                <td class="iface">默认走 <span class="fn">torch_npu.npu_fused_infer_attention_score</span>；Step-5(投机)/RL走 <span class="fn">fa3.with_kvcache</span></td>
                <td class="iface">默认走 <span class="fn">torch_npu.npu_fused_infer_attention_score_v2</span>；<span class="fn">ASCEND_USE_FA=1</span> 走 <span class="fn">fa3</span></td>
                <td class="c"><span class="p0">P0</span></td>
                <td class="prog-wait">待 PK 定性（摸底默认不走 FA3 的能力/性能 Gap）</td>
              </tr>
              <tr>
                <td class="api">cute.flash_attn_varlen_func (FA4)<span class="map">→ flash_attn_npu_4.varlen_func</span></td>
                <td class="c">FA4 变长<br>含MXFP8</td>
                <td>5×Top全覆盖<br>+ ViT</td>
                <td class="iface">默认走 <span class="fn">torch_npu.npu_fused_infer_attention_score</span> <span class="nt">(未接FA4)</span></td>
                <td class="iface">默认走 <span class="fn">sgl_kernel_npu.fused_infer_attention_score</span> <span class="nt">(未接FA4)</span></td>
                <td class="c"><span class="p1">P1</span></td>
                <td class="prog-wait">待适配（两框架 FA4 0 接入）</td>
              </tr>
              <tr>
                <td class="api">flash_attn_func<span class="map">→ fa3/fa4.flash_attn_func</span></td>
                <td class="c">FA3/4 稠密<br>注意力</td>
                <td>GLM-5.3<br>DSV4.1 / ViT</td>
                <td class="iface">默认走 <span class="fn">torch_npu.npu_fused_infer_attention_score</span> <span class="nt">(未接)</span></td>
                <td class="iface">默认走 <span class="fn">sgl_kernel_npu.fused_infer_attention_score</span> <span class="nt">(未接)</span></td>
                <td class="c"><span class="p1">P1</span></td>
                <td class="prog-wait">待适配</td>
              </tr>

              <!-- 3. FlashInfer (5) -->
              <tr class="sep">
                <td class="grp" rowspan="5">
                  <span class="gn">FlashInfer</span>
                  <span class="gc">基线 {logical_by_repo['FlashInfer']} 项</span>
                  <span class="gs">原生就绪 3<br>CANN透传 9<br>仓缺口 9</span>
                </td>
                <td class="api">mla.trtllm_batch_decode_sparse_mla<span class="map">→ dsv4_1.mixed_quant_sparse_flash_mla</span></td>
                <td class="c">稀疏 MLA<br>Decode</td>
                <td>5×Top全覆盖<br>(DSV4.1 主)</td>
                <td class="iface"><span class="fn">cann_ops_transformer</span> / <span class="fn">_C_ascend.npu_sparse_flash_mla</span></td>
                <td class="iface"><span class="fn">sgl_kernel_npu.mixed_quant_sparse_flash_mla_dsl</span></td>
                <td class="c"><span class="p0">P0</span></td>
                <td class="prog-wait">待适配（950 原生就绪，待 CANN 9.3/CATLASS 环境）</td>
              </tr>
              <tr>
                <td class="api">gemma_fused_add_rmsnorm<span class="map">→ flashinfer Triton 原生核</span></td>
                <td class="c">融合<br>Norm</td>
                <td>MiniMax-M3</td>
                <td class="iface"><span class="fn">torch_npu.npu_gemma_rms_norm</span> (拆分)</td>
                <td class="iface"><span class="fn">torch_npu.npu_add_rms_norm</span></td>
                <td class="c"><span class="p1">P1</span></td>
                <td class="prog-wait">待适配（950 单算子 PK）</td>
              </tr>
              <tr class="muted">
                <td class="api">top_k_top_p / min_p_sampling (4项)<span class="map">→ 950 仓仅 CANN 透传</span></td>
                <td class="c">采样族<br>高频</td>
                <td>5×Top全覆盖</td>
                <td class="iface"><span class="fn">torch_npu.npu_top_k_top_p</span></td>
                <td class="iface"><span class="fn">torch_npu.npu_top_k_top_p</span></td>
                <td class="c"><span class="p2">—</span></td>
                <td class="prog-pass">CANN 透传封装，无需性能替换（仅API兼容）</td>
              </tr>
              <tr class="muted">
                <td class="api">comm.allreduce_fusion<span class="map">→ flashinfer-ascend 尚未实现</span></td>
                <td class="c">通信<br>融合</td>
                <td>5×Top全覆盖</td>
                <td class="iface">HCCL <span class="fn">all_reduce</span> + 独立 Norm</td>
                <td class="iface">HCCL <span class="fn">all_reduce</span> + <span class="fn">npu_add_rms_norm</span></td>
                <td class="c"><span class="p0">P0缺</span></td>
                <td class="prog-gap">反哺算子仓补齐（5/5 最高频缺口）</td>
              </tr>
              <tr class="muted">
                <td class="api">mxfp8_quantize / mm_mxfp8 / BatchMLA<span class="map">→ flashinfer-ascend 尚未实现</span></td>
                <td class="c">MXFP8 /<br>通用MLA</td>
                <td>DSV4.1 / GLM<br>Kimi / MiniMax</td>
                <td class="iface"><span class="fn">torch_npu.npu_dynamic_mx_quant</span> / <span class="fn">npu_quant_matmul</span></td>
                <td class="iface"><span class="fn">torch.ops.npu.npu_dynamic_mx_quant</span> / FIA</td>
                <td class="c"><span class="p0">P0缺</span></td>
                <td class="prog-gap">反哺算子仓补齐 950 原生核</td>
              </tr>
            </tbody>
          </table>

          <div class="foot-note">
            <b>口径说明：</b>左表以 5×Top CUDA 固定靶（78 符号→32 项 API，含归口至 <code>fla_npu</code> 的 <code>FlashKDA</code> / <code>causal-conv1d</code>）为基线，完整明细及 Qwen GDN / GLM 稀疏全注意等延伸项见《固定靶 CUDA 基线三方算子全景总表》。
          </div>
        </div>

        <!-- 右侧：极简无卡片 1、2、3 汇报区 -->
        <div class="right">

          <div class="sec">
            <div class="sec-t">一、整体规划概述</div>
            <ul class="plist">
              <li><span class="no">1.</span><b>以 CUDA 固定靶为目标基线：</b>锚定 5×Top 模型在 CUDA 侧调用的 32 项三方算子（78 符号），逐一查证昇腾 950 仓现状与两框架同点位实现，按<b>“框架接入 / 透传剔除 / 缺口反哺”</b>三向精准分流。</li>
              <li><span class="no">2.</span><b>证据驱动的端到端闭环：</b>对 950 原生就绪算子先做单算子精度与性能 PK，确认净加速比后开展整网精度与性能验证，达标后按框架社区标准提交适配 PR。</li>
              <li><span class="no">3.</span><b>双闭环节奏控制：</b>框架侧坚持“一算子一 PR、先 Opt-in 后切默认”；算子仓缺失的高频项形成需求清单反向推动三方仓补齐。</li>
            </ul>
          </div>

          <div class="divider"></div>

          <div class="sec">
            <div class="sec-t">二、当前关键进展</div>
            <ul class="plist">
              <li><span class="no">1.</span><b>完成 SGLang 基于 fla_npu 的 KDA 算子适配介入：</b>完成 <code>recurrent_kda</code> 与 <code>chunk_kda_fwd (C=32)</code> 接入与闭环测试，提交 <span class="hi">PR #61830（Ready）</span>；单算子加速 <span class="hi">1.48x–12.82x</span> / <span class="hi">3.00x–7.16x</span>，34 层整网加速 <span class="hi">1.12x–1.75x</span>（KL 对齐、ACLGraph 零误差、HBM 零增量）。</li>
              <li><span class="no">2.</span><b>基线总表与 Agent 开发环境成型：</b>完成 5×Top CUDA 基线 32 项全景总表摸底，并建成符合两框架社区测试集成标准的 Agent 开发环境（<code>ops-ada2-framework</code>）及可视化看板。</li>
            </ul>
          </div>

          <div class="divider"></div>

          <div class="sec dark">
            <div class="sec-t">三、下一步工作</div>
            <ul class="plist">
              <li><span class="no">1.</span><b>跟进已提交 PR 合入：</b>推动 SGLang 社区完成 PR #61830 CI 评审合入，并在完整权重就绪后切换默认后端。</li>
              <li><span class="no">2.</span><b>重点攻关 FA 框架集成：</b>在 950 完成 FA3 vs CANN FIA 能力/性能摸底（破解默认 0 调用现状），推进 <code>flash_attn_varlen_func</code> 与 FA4 优势场景接入两框架。</li>
              <li><span class="no">3.</span><b>滚动推进原生适配与仓缺口反哺：</b>按清单逐一 PK 并提单 DSV4.1 稀疏 MLA、KDA MTP 等 950 原生高价值算子，同时将 <code>allreduce_fusion</code> / <code>mxfp8_quantize</code> 等缺口反哺三方仓。</li>
            </ul>
          </div>

        </div>
      </div>

    </div>
  </div>
</div>

<script>
(function(){{
  var deck = document.getElementById("deck");
  function fit(){{
    var s = Math.min((window.innerWidth - 32) / 1280, (window.innerHeight - 24) / 720, 1.35);
    deck.style.transform = "scale(" + Math.max(0.4, s) + ")";
  }}
  window.addEventListener("resize", fit);
  fit();
}})();
</script>
</body>
</html>
"""


def main():
    raw_by_repo, logical_by_repo, by_bucket, repo_bucket = verify_totals()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MASTER_HTML.write_text(
        build_master_html(raw_by_repo, logical_by_repo, by_bucket, repo_bucket),
        encoding="utf-8",
    )
    PPT_HTML.write_text(
        build_ppt_html(raw_by_repo, logical_by_repo, by_bucket, repo_bucket),
        encoding="utf-8",
    )
    print(f"VERIFIED CLOSED-FORM TOTALS:")
    print(f"  Raw symbols: {dict(raw_by_repo)} (total={sum(raw_by_repo.values())})")
    print(f"  Logical APIs: {dict(logical_by_repo)} (total={sum(logical_by_repo.values())})")
    print(f"  Buckets: {dict(by_bucket)} (total={sum(by_bucket.values())})")
    print(f"Wrote: {MASTER_HTML}")
    print(f"Wrote: {PPT_HTML}")


if __name__ == "__main__":
    main()
