#!/usr/bin/env python3
"""Generate an editable 1-page Huawei-Red executive PPTX anchored on the 5xTop CUDA baseline.

Design requirements:
- Real native PowerPoint Table (slide.shapes.add_table) with merged group cells & crisp borders.
- Same-region text consolidated into a single TextBox (heading + bullets in one text_frame)
  so every block can be selected and copy-pasted cleanly in PowerPoint / WPS / Keynote.
- 16:9 widescreen (13.333 x 7.5 in), Huawei Red (#C00000) minimalist style.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT_PPTX = ROOT / "reports" / "Ascend950_三方算子介入规划与进展_一页PPT.pptx"

# Palette (Huawei Red Minimalist)
C_RED = RGBColor(0xC0, 0x00, 0x00)
C_RED_DARK = RGBColor(0x8E, 0x0A, 0x0A)
C_RED_SOFT = RGBColor(0xFB, 0xF2, 0xF2)
C_ROW_HI = RGBColor(0xFF, 0xF8, 0xF8)
C_ROW_MUTED = RGBColor(0xFA, 0xFA, 0xFB)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_T1 = RGBColor(0x11, 0x18, 0x27)
C_T2 = RGBColor(0x3F, 0x46, 0x54)
C_T3 = RGBColor(0x6B, 0x72, 0x80)
C_GAP = RGBColor(0x9A, 0x34, 0x12)
C_LINE = RGBColor(0xD5, 0xD9, 0xDF)

FONT_CN = "Microsoft YaHei"
FONT_MONO = "Consolas"


def set_cell_border(
    cell,
    *,
    top: tuple[str, int] | None = ("D5D9DF", 6350),
    bottom: tuple[str, int] | None = ("D5D9DF", 6350),
    left: tuple[str, int] | None = ("D5D9DF", 6350),
    right: tuple[str, int] | None = ("D5D9DF", 6350),
):
    """Apply crisp native OOXML borders to a table cell (width in EMU: 6350 = 0.5pt, 15875 = 1.25pt)."""
    tcPr = cell._tc.get_or_add_tcPr()
    for side, spec in (("lnT", top), ("lnB", bottom), ("lnL", left), ("lnR", right)):
        existing = tcPr.find(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{side}")
        if existing is not None:
            tcPr.remove(existing)
        if spec is None:
            ln = parse_xml(f'<a:{side} {nsdecls("a")} w="0"><a:noFill/></a:{side}>')
        else:
            hex_color, width_emu = spec
            ln = parse_xml(
                f'<a:{side} {nsdecls("a")} w="{width_emu}" cap="flat" cmpd="sng" algn="ctr">'
                f'<a:solidFill><a:srgbClr val="{hex_color}"/></a:solidFill>'
                f'<a:prstDash val="solid"/>'
                f"</a:{side}>"
            )
        tcPr.append(ln)


def set_cell_fill(cell, color: RGBColor):
    cell.fill.solid()
    cell.fill.fore_color.rgb = color


def set_cell_margins(cell, l=0.04, r=0.04, t=0.02, b=0.02):
    cell.margin_left = Inches(l)
    cell.margin_right = Inches(r)
    cell.margin_top = Inches(t)
    cell.margin_bottom = Inches(b)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE


def add_run(p, text: str, *, size: float, color: RGBColor, bold: bool = False, font: str = FONT_CN):
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return r


def add_line_rect(slide, x, y, w, h, color: RGBColor):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def populate_rich_cell(cell, segments, *, align=PP_ALIGN.LEFT, line_spacing: float = 1.12):
    """Fill a table cell with one or more paragraphs of (text, size, color, bold, font) tuples."""
    tf = cell.text_frame
    tf.word_wrap = True
    tf.clear()
    for p_idx, para_runs in enumerate(segments):
        p = tf.paragraphs[0] if p_idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        for text, size, color, bold, font in para_runs:
            add_run(p, text, size=size, color=color, bold=bold, font=font)


def build_pptx():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank

    # Pure white slide background
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_WHITE

    # ═══════════════════ 1. Header (1 Title TextBox + 1 Meta TextBox + Red Rule) ═══════════════════
    tb_title = slide.shapes.add_textbox(Inches(0.28), Inches(0.16), Inches(8.80), Inches(0.42))
    tf = tb_title.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    add_run(p, "昇腾 950 三方算子接入推理框架：基于 CUDA 固定靶基线的排期规划与进展", size=17.5, color=C_RED, bold=True)

    tb_meta = slide.shapes.add_textbox(Inches(8.85), Inches(0.24), Inches(4.20), Inches(0.28))
    tf_m = tb_meta.text_frame
    tf_m.word_wrap = True
    tf_m.margin_left = tf_m.margin_right = tf_m.margin_top = tf_m.margin_bottom = 0
    pm = tf_m.paragraphs[0]
    pm.alignment = PP_ALIGN.RIGHT
    add_run(pm, "基线：5×Top CUDA 固定靶（78符号→32项API） ｜ 硬件：Ascend 950 ｜ 2026-12-28", size=7.6, color=C_T3)

    add_line_rect(slide, 0.28, 0.58, 12.773, 0.026, C_RED)

    # ═══════════════════ 2. Left Caption (Single TextBox) ═══════════════════
    tb_cap = slide.shapes.add_textbox(Inches(0.28), Inches(0.65), Inches(8.72), Inches(0.24))
    tf_c = tb_cap.text_frame
    tf_c.word_wrap = True
    tf_c.margin_left = tf_c.margin_right = tf_c.margin_top = tf_c.margin_bottom = 0
    pc = tf_c.paragraphs[0]
    add_run(pc, "三方仓 CUDA 固定靶高频算子对标与昇腾 950 接入进展（精选 14 项）  ", size=10.0, color=C_RED, bold=True)
    add_run(pc, "32项分流：原生就绪 ", size=8.0, color=C_T2)
    add_run(pc, "12", size=8.0, color=C_RED, bold=True)
    add_run(pc, "（已闭环", size=8.0, color=C_T2)
    add_run(pc, "5", size=8.0, color=C_RED, bold=True)
    add_run(pc, "/待适配", size=8.0, color=C_T2)
    add_run(pc, "7", size=8.0, color=C_RED, bold=True)
    add_run(pc, "）· CANN透传 9 · 反哺仓缺口 11", size=8.0, color=C_T2)

    add_line_rect(slide, 0.28, 0.90, 8.66, 0.016, C_RED)

    # ═══════════════════ 3. Left Real Native Table (15 rows x 8 cols) ═══════════════════
    n_rows, n_cols = 15, 8
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.28), Inches(0.95), Inches(8.66), Inches(5.85))
    tbl = tbl_shape.table
    # Clear built-in PowerPoint table style banding so row 0 aligns pixel-exact with body rows
    tbl.first_row = False
    tbl.horz_banding = False
    tbl.vert_banding = False

    col_widths = [0.76, 1.56, 0.58, 0.74, 1.58, 1.58, 0.44, 1.42]  # sum = 8.66 in
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = Inches(w)
    tbl_shape.width = Inches(sum(col_widths))

    row_heights = [
        0.28,  # header
        0.38, 0.38, 0.37, 0.35, 0.35,  # FLA (5)
        0.39, 0.48, 0.37, 0.35,        # FA (4)
        0.41, 0.35, 0.36, 0.35, 0.39,  # FlashInfer (5)
    ]
    for i, h in enumerate(row_heights):
        tbl.rows[i].height = Inches(h)

    headers = [
        ("算子仓\n(CUDA/950)", PP_ALIGN.CENTER, C_RED),
        ("CUDA 固定靶基线 API", PP_ALIGN.LEFT, C_RED),
        ("类别", PP_ALIGN.CENTER, C_RED),
        ("CUDA 靶点模型", PP_ALIGN.LEFT, C_RED),
        ("vLLM-Ascend 950 现状", PP_ALIGN.LEFT, C_RED),
        ("SGLang 950 现状", PP_ALIGN.LEFT, C_RED),
        ("优先", PP_ALIGN.CENTER, C_RED_DARK),
        ("当前进展 / 动作", PP_ALIGN.LEFT, C_RED_DARK),
    ]
    for c_idx, (title, align, bg_col) in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        set_cell_fill(cell, bg_col)
        set_cell_margins(cell, l=0.03, r=0.03, t=0.015, b=0.015)
        set_cell_border(
            cell,
            top=("C00000", 6350),
            bottom=("C00000", 6350),
            left=("C00000", 6350),
            right=("C00000", 6350),
        )
        lines = title.split("\n")
        segs = [[(lines[0], 7.8, C_WHITE, True, FONT_CN)]]
        if len(lines) > 1:
            segs.append([(lines[1], 6.4, C_WHITE, False, FONT_CN)])
        populate_rich_cell(cell, segs, align=align, line_spacing=1.02)

    # Table data rows (14 rows)
    # Each row dict: style ('hi'|'norm'|'muted'), sep (bool), api_top, api_sub, cat, models, vllm, sglang, prio, prio_col, prog_runs
    data_rows = [
        # --- FLA (rows 1..5) ---
        {
            "style": "hi", "sep": False,
            "api_top": "fla.ops.fused_recurrent_kda", "api_sub": "→ fla_npu.recurrent_kda",
            "cat": "KDA\nDecode", "models": "GLM-5.3\nKimi-K3.1",
            "vllm": [("fla_npu.ops.ascendc.recurrent_kda", C_T1, FONT_MONO)],
            "sglang": [("原 Triton → 已接 ", C_T3, FONT_CN), ("fla_npu.recurrent_kda", C_T1, FONT_MONO)],
            "prio": "P0", "prio_col": C_RED,
            "prog": [("已闭环，PR #61830；单算子 ", C_T1, False), ("1.48x–12.82x", C_RED, True), ("，整网 ", C_T1, False), ("最高 1.12x", C_RED, True)],
        },
        {
            "style": "hi", "sep": False,
            "api_top": "fla.ops.chunk_kda (+FlashKDA)", "api_sub": "→ fla_npu.chunk_kda_fwd (C=32)",
            "cat": "KDA\nPrefill", "models": "GLM-5.3\nKimi-K3.1",
            "vllm": [("fla_npu.ops.ascendc.chunk_kda_fwd", C_T1, FONT_MONO)],
            "sglang": [("原 Triton → 已接 ", C_T3, FONT_CN), ("fla_npu.chunk_kda_fwd", C_T1, FONT_MONO)],
            "prio": "P0", "prio_col": C_RED,
            "prog": [("已闭环，PR #61830；单算子 ", C_T1, False), ("3.00x–7.16x", C_RED, True), ("，整网 ", C_T1, False), ("TTFT 1.20x", C_RED, True)],
        },
        {
            "style": "norm", "sep": False,
            "api_top": "kda_recoverssm_commit_compact", "api_sub": "→ fla_npu MTP融合核(延伸P0)",
            "cat": "KDA\nMTP回滚", "models": "GLM-5.3\nKimi-K3.1",
            "vllm": [("triton.kda.recoverssm", C_T1, FONT_MONO), (" + kda_state_{gather,scatter}", C_T2, FONT_MONO)],
            "sglang": [("relayed_commit_state_slots", C_T1, FONT_MONO), (" + kda_target_verify", C_T2, FONT_MONO)],
            "prio": "P0", "prio_col": C_RED,
            "prog": [("待适配（替换两框架拆分回滚）", C_T2, False)],
        },
        {
            "style": "norm", "sep": False,
            "api_top": "causal_conv1d_fn / update", "api_sub": "→ 归口fla_npu Triton (原conv1d仓)",
            "cat": "因果卷积", "models": "GLM-5.3\nKimi-K3.1",
            "vllm": [("vllm_ascend...triton.causal_conv1d", C_T1, FONT_MONO)],
            "sglang": [("sgl_kernel_npu.mamba.causal_conv1d", C_T1, FONT_MONO)],
            "prio": "P1", "prio_col": C_T1,
            "prog": [("待 PK（对比框架现有 Triton/NPU）", C_T2, False)],
        },
        {
            "style": "muted", "sep": False,
            "api_top": "fla.modules.norm.rms_norm_gated", "api_sub": "→ fla_npu 尚未实现",
            "cat": "门控Norm", "models": "Kimi-K3.1",
            "vllm": [("框架内 Triton / PyTorch 回退", C_T2, FONT_CN)],
            "sglang": [("sglang.kernels...layernorm_gated", C_T1, FONT_MONO), (" (Triton)", C_T3, FONT_CN)],
            "prio": "P1缺", "prio_col": C_T1,
            "prog": [("反哺 fla_npu 补齐 Ascend C", C_GAP, True)],
        },
        # --- FA (rows 6..9) ---
        {
            "style": "norm", "sep": True,
            "api_top": "flash_attn_varlen_func (FA3)", "api_sub": "→ flash_attn_npu_3.varlen_func",
            "cat": "FA3 变长", "models": "5×Top全覆盖\n(MLA Prefill)",
            "vllm": [("默认走 ", C_T2, FONT_CN), ("torch_npu.npu_fused_infer_attention_score", C_T1, FONT_MONO), (" (未接FA3)", C_T3, FONT_CN)],
            "sglang": [("默认走 ", C_T2, FONT_CN), ("torch_npu.npu_fused_infer_attention_score_v2", C_T1, FONT_MONO), (" (未接FA3)", C_T3, FONT_CN)],
            "prio": "P0", "prio_col": C_RED,
            "prog": [("待适配（先 PK FIA 后铺变长）", C_T2, False)],
        },
        {
            "style": "norm", "sep": False,
            "api_top": "get_scheduler_metadata", "api_sub": "→ fa3.flash_attn_with_kvcache",
            "cat": "FA3 分页", "models": "MiniMax-M3\nStep-5/Qwen3",
            "vllm": [("默认走 ", C_T2, FONT_CN), ("torch_npu.npu_fused_infer_attention_score", C_T1, FONT_MONO), ("；Step-5(投机)/RL走 ", C_T2, FONT_CN), ("fa3.with_kvcache", C_T1, FONT_MONO)],
            "sglang": [("默认走 ", C_T2, FONT_CN), ("torch_npu.npu_fused_infer_attention_score_v2", C_T1, FONT_MONO), ("；", C_T2, FONT_CN), ("ASCEND_USE_FA=1", C_T1, FONT_MONO), (" 走 ", C_T2, FONT_CN), ("fa3", C_T1, FONT_MONO)],
            "prio": "P0", "prio_col": C_RED,
            "prog": [("待 PK 定性（摸底能力/性能 Gap）", C_T2, False)],
        },
        {
            "style": "norm", "sep": False,
            "api_top": "cute.flash_attn_varlen_func (FA4)", "api_sub": "→ flash_attn_npu_4.varlen_func",
            "cat": "FA4 变长\n含MXFP8", "models": "5×Top全覆盖\n+ ViT",
            "vllm": [("默认走 ", C_T2, FONT_CN), ("torch_npu.npu_fused_infer_attention_score", C_T1, FONT_MONO), (" (未接FA4)", C_T3, FONT_CN)],
            "sglang": [("默认走 ", C_T2, FONT_CN), ("sgl_kernel_npu.fused_infer_attention_score", C_T1, FONT_MONO), (" (未接FA4)", C_T3, FONT_CN)],
            "prio": "P1", "prio_col": C_T1,
            "prog": [("待适配（两框架 FA4 0 接入）", C_T2, False)],
        },
        {
            "style": "norm", "sep": False,
            "api_top": "flash_attn_func", "api_sub": "→ fa3/fa4.flash_attn_func",
            "cat": "FA3/4稠密", "models": "GLM-5.3\nDSV4.1/ViT",
            "vllm": [("默认走 ", C_T2, FONT_CN), ("torch_npu.npu_fused_infer_attention_score", C_T1, FONT_MONO), (" (未接)", C_T3, FONT_CN)],
            "sglang": [("默认走 ", C_T2, FONT_CN), ("sgl_kernel_npu.fused_infer_attention_score", C_T1, FONT_MONO), (" (未接)", C_T3, FONT_CN)],
            "prio": "P1", "prio_col": C_T1,
            "prog": [("待适配", C_T2, False)],
        },
        # --- FlashInfer (rows 10..14) ---
        {
            "style": "norm", "sep": True,
            "api_top": "mla.trtllm_batch_decode_sparse_mla", "api_sub": "→ dsv4_1.mixed_quant_sparse_flash_mla",
            "cat": "稀疏MLA", "models": "5×Top全覆盖\n(DSV4.1主)",
            "vllm": [("cann_ops_transformer", C_T1, FONT_MONO), (" / ", C_T3, FONT_CN), ("_C_ascend.npu_sparse_flash_mla", C_T1, FONT_MONO)],
            "sglang": [("sgl_kernel_npu.mixed_quant_sparse_flash_mla_dsl", C_T1, FONT_MONO)],
            "prio": "P0", "prio_col": C_RED,
            "prog": [("待适配（待 CANN 9.3/CATLASS）", C_T2, False)],
        },
        {
            "style": "norm", "sep": False,
            "api_top": "gemma_fused_add_rmsnorm", "api_sub": "→ flashinfer Triton 原生核",
            "cat": "融合Norm", "models": "MiniMax-M3",
            "vllm": [("torch_npu.npu_gemma_rms_norm", C_T1, FONT_MONO), (" (拆分)", C_T3, FONT_CN)],
            "sglang": [("torch_npu.npu_add_rms_norm", C_T1, FONT_MONO)],
            "prio": "P1", "prio_col": C_T1,
            "prog": [("待适配（950 单算子 PK）", C_T2, False)],
        },
        {
            "style": "muted", "sep": False,
            "api_top": "top_k_top_p / min_p_sampling (4项)", "api_sub": "→ 950 仓仅 CANN 透传",
            "cat": "采样高频", "models": "5×Top全覆盖",
            "vllm": [("torch_npu.npu_top_k_top_p", C_T1, FONT_MONO)],
            "sglang": [("torch_npu.npu_top_k_top_p", C_T1, FONT_MONO)],
            "prio": "—", "prio_col": C_T3,
            "prog": [("CANN 透传，无需性能替换", C_T3, False)],
        },
        {
            "style": "muted", "sep": False,
            "api_top": "comm.allreduce_fusion", "api_sub": "→ flashinfer-ascend 尚未实现",
            "cat": "通信融合", "models": "5×Top全覆盖",
            "vllm": [("HCCL ", C_T2, FONT_CN), ("all_reduce", C_T1, FONT_MONO), (" + 独立 Norm", C_T2, FONT_CN)],
            "sglang": [("HCCL ", C_T2, FONT_CN), ("all_reduce", C_T1, FONT_MONO), (" + ", C_T2, FONT_CN), ("npu_add_rms_norm", C_T1, FONT_MONO)],
            "prio": "P0缺", "prio_col": C_RED,
            "prog": [("反哺算子仓补齐（5/5 最高频）", C_GAP, True)],
        },
        {
            "style": "muted", "sep": False,
            "api_top": "mxfp8_quantize / mm_mxfp8 / BatchMLA", "api_sub": "→ flashinfer-ascend 尚未实现",
            "cat": "MXFP8/\n通用MLA", "models": "DSV4.1/GLM\nKimi/MiniMax",
            "vllm": [("torch_npu.npu_dynamic_mx_quant", C_T1, FONT_MONO), (" / ", C_T3, FONT_CN), ("npu_quant_matmul", C_T1, FONT_MONO)],
            "sglang": [("torch.ops.npu.npu_dynamic_mx_quant", C_T1, FONT_MONO), (" / FIA", C_T2, FONT_CN)],
            "prio": "P0缺", "prio_col": C_RED,
            "prog": [("反哺算子仓补齐 950 原生核", C_GAP, True)],
        },
    ]

    for idx, r in enumerate(data_rows, start=1):
        bg_col = C_ROW_HI if r["style"] == "hi" else (C_ROW_MUTED if r["style"] == "muted" else C_WHITE)
        top_border = ("3F4654", 15875) if r["sep"] else ("D5D9DF", 6350)

        for c_idx in range(1, n_cols):
            cell = tbl.cell(idx, c_idx)
            set_cell_fill(cell, bg_col)
            set_cell_margins(cell, l=0.03, r=0.03, t=0.01, b=0.01)
            set_cell_border(cell, top=top_border)

        # Col 1: API + mapping
        populate_rich_cell(
            tbl.cell(idx, 1),
            [
                [(r["api_top"], 6.6, C_T1, True, FONT_MONO)],
                [(r["api_sub"], 6.1, C_T3, False, FONT_CN)],
            ],
            align=PP_ALIGN.LEFT,
            line_spacing=1.02,
        )
        # Col 2: Category
        cat_lines = r["cat"].split("\n")
        populate_rich_cell(
            tbl.cell(idx, 2),
            [[(ln, 6.6, C_T2, False, FONT_CN)] for ln in cat_lines],
            align=PP_ALIGN.CENTER,
            line_spacing=1.02,
        )
        # Col 3: Models
        m_lines = r["models"].split("\n")
        populate_rich_cell(
            tbl.cell(idx, 3),
            [[(ln, 6.6, C_T2, False, FONT_CN)] for ln in m_lines],
            align=PP_ALIGN.LEFT,
            line_spacing=1.02,
        )
        # Col 4: vLLM-Ascend
        populate_rich_cell(
            tbl.cell(idx, 4),
            [[(txt, 6.3, col, False, fnt) for txt, col, fnt in r["vllm"]]],
            align=PP_ALIGN.LEFT,
            line_spacing=1.02,
        )
        # Col 5: SGLang
        populate_rich_cell(
            tbl.cell(idx, 5),
            [[(txt, 6.3, col, False, fnt) for txt, col, fnt in r["sglang"]]],
            align=PP_ALIGN.LEFT,
            line_spacing=1.02,
        )
        # Col 6: Priority
        populate_rich_cell(
            tbl.cell(idx, 6),
            [[(r["prio"], 6.9, r["prio_col"], True, FONT_CN)]],
            align=PP_ALIGN.CENTER,
            line_spacing=1.0,
        )
        # Col 7: Progress
        populate_rich_cell(
            tbl.cell(idx, 7),
            [[(txt, 6.5, col, bld, FONT_CN) for txt, col, bld in r["prog"]]],
            align=PP_ALIGN.LEFT,
            line_spacing=1.02,
        )

    # Merge Col 0 for the 3 repo groups
    groups = [
        (1, 5, "FLA", "基线 6 项", "含FlashKDA/\nconv1d归口\n原生5 · 缺1", False),
        (6, 9, "FA", "基线 5 项", "原生就绪 4\n官方替代 1", True),
        (10, 14, "FlashInfer", "基线 21 项", "原生就绪 3\nCANN透传 9\n仓缺口 9", True),
    ]
    for r_start, r_end, g_name, g_cnt, g_sub, has_sep in groups:
        top_cell = tbl.cell(r_start, 0)
        top_cell.merge(tbl.cell(r_end, 0))
        set_cell_fill(top_cell, C_RED_SOFT)
        set_cell_margins(top_cell, l=0.025, r=0.025, t=0.015, b=0.015)
        top_b = ("3F4654", 15875) if has_sep else ("D5D9DF", 6350)
        set_cell_border(top_cell, top=top_b)
        segs = [
            [(g_name, 8.0, C_RED, True, FONT_CN)],
            [(g_cnt, 7.1, C_T1, True, FONT_CN)],
        ]
        for ln in g_sub.split("\n"):
            segs.append([(ln, 6.3, C_T3, False, FONT_CN)])
        populate_rich_cell(top_cell, segs, align=PP_ALIGN.CENTER, line_spacing=1.08)

    # ═══════════════════ 4. Left Footnote (Single TextBox) ═══════════════════
    tb_fn = slide.shapes.add_textbox(Inches(0.28), Inches(7.06), Inches(8.66), Inches(0.30))
    tf_fn = tb_fn.text_frame
    tf_fn.word_wrap = True
    tf_fn.margin_left = tf_fn.margin_right = tf_fn.margin_top = tf_fn.margin_bottom = 0
    pfn = tf_fn.paragraphs[0]
    pfn.line_spacing = 1.12
    add_run(pfn, "口径说明：", size=7.1, color=C_T2, bold=True)
    add_run(
        pfn,
        "左表以 5×Top CUDA 固定靶（78 符号→32 项 API，含归口至 fla_npu 的 FlashKDA / causal-conv1d）为基线；完整明细及 Qwen GDN / GLM 稀疏全注意等延伸项见《固定靶 CUDA 基线三方算子全景总表》。",
        size=7.1,
        color=C_T3,
    )

    # Vertical separator line
    add_line_rect(slide, 9.13, 0.70, 0.015, 6.60, C_LINE)

    # ═══════════════════ 5. Right Side: 2 Unified Region TextBoxes (Easy Copy-Paste) ═══════════════════
    # Region 1: 一、关键进展总结 (Heading + 3 bullets all inside ONE single TextBox!)
    tb_r1 = slide.shapes.add_textbox(Inches(9.30), Inches(0.80), Inches(3.75), Inches(2.78))
    tf1 = tb_r1.text_frame
    tf1.word_wrap = True
    tf1.margin_left = tf1.margin_right = tf1.margin_top = tf1.margin_bottom = 0

    p0 = tf1.paragraphs[0]
    p0.space_after = Pt(14)
    add_run(p0, "一、关键进展总结", size=14.5, color=C_RED, bold=True)

    # Thin red rule right under heading 1
    add_line_rect(slide, 9.30, 1.15, 3.75, 0.022, C_RED)

    r1_bullets = [
        [
            ("1. ", C_RED, True), ("摸清目标基线：", C_T1, True),
            ("锚定 5×Top CUDA 固定靶（32 项 API）完成分流——950 原生可用 ", C_T2, False),
            ("12 项", C_RED, True),
            ("（已闭环 5 / 待适配 7）、透传剔除 9 项、反哺仓缺口 11 项。", C_T2, False),
        ],
        [
            ("2. ", C_RED, True), ("跑通首个标杆 PR：", C_T1, True),
            ("完成 SGLang 基于 fla_npu 的 KDA 接入并提交 ", C_T2, False),
            ("PR #61830（Ready）", C_RED, True),
            ("；单算子加速 ", C_T2, False),
            ("1.48x–12.82x", C_RED, True),
            ("，GLM-5.3-Flash 4×950 真实权重整网 9/9 全胜（TPOT/吞吐最高 ", C_T2, False),
            ("1.12x", C_RED, True),
            ("，TTFT 最高 ", C_T2, False),
            ("1.20x", C_RED, True),
            ("，精度 20/20、前缀缓存 5/5）。", C_T2, False),
        ],
        [
            ("3. ", C_RED, True), ("建成复用基线：", C_T1, True),
            ("沉淀合规 Agent 适配环境与进度看板，支撑团队规模化接入。", C_T2, False),
        ],
    ]
    for runs in r1_bullets:
        pb = tf1.add_paragraph()
        pb.line_spacing = 1.38
        pb.space_after = Pt(9)
        for txt, col, bld in runs:
            add_run(pb, txt, size=11.5, color=col, bold=bld)

    # Soft horizontal divider between Region 1 and Region 2
    add_line_rect(slide, 9.30, 3.68, 3.75, 0.012, C_LINE)

    # Region 2: 二、下一步策略与重点工作 (Heading + 4 bullets all inside ONE single TextBox!)
    tb_r2 = slide.shapes.add_textbox(Inches(9.30), Inches(3.86), Inches(3.75), Inches(3.40))
    tf2 = tb_r2.text_frame
    tf2.word_wrap = True
    tf2.margin_left = tf2.margin_right = tf2.margin_top = tf2.margin_bottom = 0

    p2_0 = tf2.paragraphs[0]
    p2_0.space_after = Pt(14)
    add_run(p2_0, "二、下一步策略与重点工作", size=14.5, color=C_T1, bold=True)

    add_line_rect(slide, 9.30, 4.21, 3.75, 0.022, C_T1)

    r2_bullets = [
        [
            ("1. ", C_T1, True), ("推进策略：", C_T1, True),
            ("坚持", C_T2, False),
            ("先 950 单算子 PK → 再整网验证 → 一算子一 PR", C_T1, True),
            ("；只替有净加速的原生核，缺失高频项直接反哺算子仓。", C_T2, False),
        ],
        [
            ("2. ", C_T1, True), ("推动首单合入：", C_T1, True),
            ("已补齐真实完整权重整网报告，跟进 PR #61830 社区合入并推进切默认。", C_T2, False),
        ],
        [
            ("3. ", C_T1, True), ("重点攻关 FA 集成：", C_T1, True),
            ("摸底 ", C_T2, False),
            ("FA3 vs CANN FIA", C_T1, True),
            (" 能力与性能 Gap（破解默认 0 调用），推进 varlen_func 与 FA4 优势场景集成。", C_T2, False),
        ],
        [
            ("4. ", C_T1, True), ("适配与反哺并行：", C_T1, True),
            ("逐一 PK 提单 ", C_T2, False),
            ("KDA MTP、DSV4.1 稀疏 MLA", C_T1, True),
            ("；将 allreduce_fusion / mxfp8_quantize 等缺口反哺三方仓。", C_T2, False),
        ],
    ]
    for runs in r2_bullets:
        pb = tf2.add_paragraph()
        pb.line_spacing = 1.38
        pb.space_after = Pt(9)
        for txt, col, bld in runs:
            add_run(pb, txt, size=11.5, color=col, bold=bld)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"WROTE_PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size} bytes)")


if __name__ == "__main__":
    build_pptx()
