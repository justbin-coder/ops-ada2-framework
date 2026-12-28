#!/usr/bin/env python3
"""Update structured operator-adaptation pipeline status and render the Huawei-Red HTML dashboard.

Single source of truth:
  progress/pipeline_status.json  -->  reports/Ascend950_算子介入Pipeline进度看板.html

Examples:
  # Re-render HTML from current JSON
  python3 harness/update_progress.py --render-only

  # Update one pipeline node on a task (and auto re-render HTML)
  python3 harness/update_progress.py \
    --task sglang-fla-npu-kda \
    --stage e2e_verify \
    --status done \
    --evidence "Track B KL=0.001 + Track A GSM8K parity + TPOT 1.35x" \
    --next-action "提交 Step 2 默认切换 PR 并跟进社区合入"

  # Add a new task to the tracker
  python3 harness/update_progress.py \
    --add-task my-task-id \
    --title "vLLM × flashinfer: ..." \
    --framework "vLLM-Ascend" \
    --op-repo "flashinfer-ascend" \
    --batch "Batch 2" \
    --owner "alice" \
    --operators "op1,op2" \
    --models "DeepSeek-V4.1-Flash"
"""

from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = REPO_ROOT / "progress" / "pipeline_status.json"
DEFAULT_HTML = REPO_ROOT / "reports" / "Ascend950_算子介入Pipeline进度看板.html"
VALID_STATUSES = ("done", "in_progress", "pending", "blocked", "skipped")


def esc(text: object) -> str:
    return html.escape(str(text or ""), quote=True)


def render_html(data: dict) -> str:
    prog = data["program"]
    stages = data["stages"]
    tasks = data["tasks"]

    total_tasks = len(tasks)
    total_nodes = total_tasks * len(stages)
    done_nodes = 0
    in_prog_tasks = 0
    pr_submitted_tasks = 0
    merged_tasks = 0
    blocked_tasks = 0

    for t in tasks:
        nodes = t.get("nodes", {})
        statuses = [nodes.get(s["key"], {}).get("status", "pending") for s in stages]
        done_nodes += sum(1 for st in statuses if st == "done")
        if "blocked" in statuses:
            blocked_tasks += 1
        if "in_progress" in statuses:
            in_prog_tasks += 1
        if nodes.get("pr_submitted", {}).get("status") == "done" or t.get("pr_url"):
            pr_submitted_tasks += 1
        if nodes.get("pr_merged", {}).get("status") == "done":
            merged_tasks += 1

    overall_pct = round(done_nodes * 100.0 / total_nodes, 1) if total_nodes else 0.0

    # Build visual pipeline cards
    cards_html = []
    table_rows_html = []

    for idx, t in enumerate(tasks, 1):
        nodes = t.get("nodes", {})
        statuses = [nodes.get(s["key"], {}).get("status", "pending") for s in stages]
        t_done = sum(1 for st in statuses if st == "done")
        t_pct = int(round(t_done * 100.0 / len(stages)))

        if nodes.get("pr_merged", {}).get("status") == "done":
            state_bucket = "merged"
            badge_cls, badge_txt = "t-merged", "已合入主干"
        elif "blocked" in statuses:
            state_bucket = "blocked"
            badge_cls, badge_txt = "t-blocked", "受阻待解"
        elif "in_progress" in statuses:
            state_bucket = "active"
            badge_cls, badge_txt = "t-active", "推进中"
        elif nodes.get("pr_submitted", {}).get("status") == "done":
            state_bucket = "pr"
            badge_cls, badge_txt = "t-pr", "已提 PR"
        else:
            state_bucket = "planned"
            badge_cls, badge_txt = "t-plan", "待启动"

        # Current active stage description
        cur_stage_name = "已完成"
        cur_evidence = ""
        for s in stages:
            nd = nodes.get(s["key"], {})
            st = nd.get("status", "pending")
            if st in ("in_progress", "blocked"):
                cur_stage_name = f"{s['code']} {s['name']}"
                cur_evidence = nd.get("evidence", "")
                break
        else:
            for s in stages:
                nd = nodes.get(s["key"], {})
                if nd.get("status", "pending") == "pending":
                    cur_stage_name = f"待进入 {s['code']} {s['name']}"
                    cur_evidence = nd.get("evidence", "") or t.get("next_action", "")
                    break

        pr_html = (
            f'<a class="pr-link" href="{esc(t["pr_url"])}" target="_blank" rel="noopener">'
            f'{esc(t.get("pr_number") or "查看 PR")} · {esc(t.get("pr_state") or "Open")} ↗</a>'
            if t.get("pr_url")
            else '<span class="pr-none">尚未提 PR</span>'
        )

        # Horizontal 7-node pipeline stepper
        steps_li = []
        for si, s in enumerate(stages):
            nd = nodes.get(s["key"], {})
            st = nd.get("status", "pending")
            ev = nd.get("evidence", "") or s["desc"]
            dt = nd.get("date", "")
            icon = {"done": "✓", "in_progress": "●", "blocked": "!", "skipped": "—"}.get(st, str(si + 1))
            dt_span = f'<span class="nd-date">{esc(dt)}</span>' if dt else '<span class="nd-date">&nbsp;</span>'
            steps_li.append(
                f'<div class="nd st-{st}" title="{esc(s["code"] + " " + s["name"] + ": " + ev)}">'
                f'  <div class="nd-line"></div>'
                f'  <div class="nd-dot">{icon}</div>'
                f'  <div class="nd-code">{esc(s["code"])}</div>'
                f'  <div class="nd-name">{esc(s["short"])}</div>'
                f'  {dt_span}'
                f'  <div class="nd-tip">{esc(ev)}</div>'
                f'</div>'
            )

        ops_chips = "".join(f"<code>{esc(op)}</code> " for op in t.get("operators", []))
        models_txt = " · ".join(t.get("target_models", []))

        cards_html.append(f"""
      <div class="pipe-card state-{state_bucket}" data-state="{state_bucket}" data-batch="{esc(t.get('batch',''))}" data-fw="{esc(t.get('framework',''))}">
        <div class="pc-head">
          <div class="pc-left">
            <span class="batch-pill">{esc(t.get('batch',''))}</span>
            <span class="prio-pill">{esc(t.get('priority',''))}</span>
            <span class="pc-title">{esc(t['title'])}</span>
            <span class="tag {badge_cls}">{badge_txt}</span>
          </div>
          <div class="pc-right">
            {pr_html}
            <span class="pct-box"><b>{t_done}/{len(stages)}</b> 节点 ({t_pct}%)</span>
          </div>
        </div>
        <div class="pc-meta">
          <span><b>框架：</b>{esc(t.get('framework',''))}</span>
          <span><b>算子仓：</b>{esc(t.get('op_repo',''))}</span>
          <span><b>目标模型：</b>{esc(models_txt)}</span>
          <span><b>负责人：</b>{esc(t.get('owner',''))}</span>
          <span><b>更新：</b>{esc(t.get('updated_at',''))}</span>
        </div>
        <div class="pc-ops"><b>涉及算子：</b>{ops_chips}</div>

        <div class="pipeline">{''.join(steps_li)}</div>

        <div class="pc-foot">
          <div class="pf-item"><b>阶段证据 / 收益：</b>{esc(t.get('metrics_summary',''))}</div>
          <div class="pf-item"><b>当前节点（{esc(cur_stage_name)}）：</b>{esc(cur_evidence)}</div>
          <div class="pf-item"><b>下一步动作：</b>{esc(t.get('next_action',''))}</div>
        </div>
      </div>""")

        # Compact summary table row
        stage_dots = []
        for s in stages:
            st = nodes.get(s["key"], {}).get("status", "pending")
            sym = {"done": "●", "in_progress": "◎", "blocked": "✕", "skipped": "—"}.get(st, "○")
            stage_dots.append(f'<td class="c stc-{st}" title="{esc(s["code"]+" "+s["name"])}">{sym}</td>')

        table_rows_html.append(
            f'<tr class="row" data-state="{state_bucket}" data-batch="{esc(t.get("batch",""))}" data-fw="{esc(t.get("framework",""))}">'
            f'<td class="lbl">{esc(t.get("batch",""))}<span class="sm">{esc(t.get("framework",""))}</span></td>'
            f'<td><b>{esc(t["title"])}</b><span class="sm">{esc(t.get("owner",""))} · {esc(t.get("updated_at",""))}</span></td>'
            f'{"".join(stage_dots)}'
            f'<td class="c">{pr_html}</td>'
            f'<td>{esc(t.get("next_action",""))}</td>'
            f'</tr>'
        )

    stage_headers = "".join(
        f'<th class="c sub" title="{esc(s["desc"])}">{esc(s["code"])}<br><span style="font-weight:400;font-size:10px">{esc(s["short"])}</span></th>'
        for s in stages
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{esc(prog['title'])}</title>
<style>
  :root{{
    --red:#C00000; --red-d:#8E0A0A; --red-soft:#FBF2F2; --red-mid:#E9C5C5;
    --t1:#111827; --t2:#3F4654; --t3:#6B7280; --t4:#9AA1AC;
    --line:#D5D9DF; --line-l:#E8EBEF; --fill:#F4F5F7;
    --stage:#ECEEF2; --paper:#FFFFFF;
  }}
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{
    font-family:"Microsoft YaHei","微软雅黑","PingFang SC","Hiragino Sans GB",sans-serif;
    background:var(--stage);color:var(--t1);-webkit-font-smoothing:antialiased;
    padding:20px 18px 44px;font-size:12px;line-height:1.55;
  }}
  .page{{
    max-width:1380px;margin:0 auto;background:var(--paper);
    box-shadow:0 12px 36px rgba(17,24,39,.09);padding:30px 38px 36px;
  }}
  b{{font-weight:700;color:var(--t1)}}
  code{{
    font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    font-size:11px;color:var(--t1);background:#F3F4F6;padding:1px 5px;border-radius:3px;
  }}

  /* 顶部标题区 */
  .hd{{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;
    border-bottom:2px solid var(--red);padding-bottom:13px;margin-bottom:16px;flex-wrap:wrap}}
  .hd h1{{font-size:21px;font-weight:700;color:var(--red);line-height:1.3}}
  .hd .sub{{font-size:11.5px;color:var(--t3);margin-top:4px}}
  .hd-right{{text-align:right;font-size:11px;color:var(--t3)}}
  .hd-right b{{color:var(--red);font-size:12px}}

  /* 总体目标条 */
  .why{{display:grid;grid-template-columns:126px 1fr;margin-bottom:16px;
    background:var(--red-soft);border-left:4px solid var(--red)}}
  .why .wk{{padding:11px 0 11px 14px;font-size:13px;font-weight:700;color:var(--red)}}
  .why .wv{{padding:11px 16px 11px 8px;font-size:12px;color:var(--t2);line-height:1.65}}

  /* KPI 总览卡片 */
  .kpis{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:20px}}
  .kpi{{border:1px solid var(--line);border-top:3px solid var(--red);padding:10px 12px;background:#fff}}
  .kpi.muted{{border-top-color:var(--t2)}}
  .kpi .kv{{font-size:22px;font-weight:700;color:var(--red);line-height:1.2}}
  .kpi.muted .kv{{color:var(--t1)}}
  .kpi .kl{{font-size:11px;color:var(--t3);margin-top:3px}}

  /* 章节头 */
  .sec-hd{{display:flex;justify-content:space-between;align-items:flex-end;gap:12px;
    margin:22px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--red);flex-wrap:wrap}}
  .sec-hd.dark{{border-bottom-color:var(--t1)}}
  .sec-hd h2{{font-size:15px;font-weight:700;color:var(--red)}}
  .sec-hd.dark h2{{color:var(--t1)}}
  .sec-hd .hint{{font-size:11px;color:var(--t3)}}

  /* 筛选工具栏 */
  .bar{{display:flex;justify-content:space-between;align-items:center;gap:10px;
    margin:0 0 12px;flex-wrap:wrap}}
  .pills{{display:flex;gap:6px;flex-wrap:wrap;align-items:center}}
  .pill{{padding:4px 10px;border:1px solid var(--line);background:#fff;color:var(--t2);
    font-size:11.5px;font-weight:700;cursor:pointer}}
  .pill.active{{background:var(--red);color:#fff;border-color:var(--red)}}
  .search{{padding:4px 9px;border:1px solid var(--line);font-size:11.5px;width:220px;outline:none}}
  .search:focus{{border-color:var(--red)}}

  /* Pipeline 卡片 */
  .pipe-card{{
    border:1px solid var(--line);margin-bottom:14px;background:#fff;
    border-left:4px solid var(--line);
  }}
  .pipe-card.state-active{{border-left-color:var(--red);background:#FFFCFC}}
  .pipe-card.state-merged{{border-left-color:#111827}}
  .pipe-card.state-blocked{{border-left-color:var(--red-d)}}

  .pc-head{{display:flex;justify-content:space-between;align-items:center;gap:10px;
    padding:10px 14px;background:var(--fill);border-bottom:1px solid var(--line-l);flex-wrap:wrap}}
  .pipe-card.state-active .pc-head{{background:var(--red-soft)}}
  .pc-left{{display:flex;align-items:center;gap:7px;flex-wrap:wrap}}
  .pc-right{{display:flex;align-items:center;gap:10px;flex-wrap:wrap}}
  .batch-pill{{background:var(--red);color:#fff;font-size:10.5px;font-weight:700;padding:2px 7px}}
  .prio-pill{{background:#fff;border:1px solid var(--red-mid);color:var(--red-d);font-size:10.5px;font-weight:700;padding:1px 6px}}
  .pc-title{{font-size:13.5px;font-weight:700;color:var(--t1)}}
  .pct-box{{font-size:11px;color:var(--t2);background:#fff;border:1px solid var(--line);padding:2px 8px}}
  .pr-link{{display:inline-block;padding:2px 8px;background:var(--red);color:#fff;text-decoration:none;font-size:11px;font-weight:700}}
  .pr-link:hover{{background:var(--red-d)}}
  .pr-none{{font-size:11px;color:var(--t4)}}

  .tag{{display:inline-block;padding:1px 7px;font-size:10.5px;font-weight:700}}
  .t-active{{background:var(--red);color:#fff}}
  .t-pr{{background:var(--red-soft);color:var(--red);border:1px solid var(--red-mid)}}
  .t-merged{{background:var(--t1);color:#fff}}
  .t-blocked{{background:var(--red-d);color:#fff}}
  .t-plan{{background:#fff;color:var(--t3);border:1px solid var(--line)}}

  .pc-meta{{display:flex;gap:18px;flex-wrap:wrap;padding:7px 14px 3px;font-size:11.5px;color:var(--t2)}}
  .pc-ops{{padding:2px 14px 8px;font-size:11.5px;color:var(--t2);line-height:1.7}}

  /* 7 节点可视化 Pipeline Stepper */
  .pipeline{{
    display:grid;grid-template-columns:repeat(7,1fr);
    padding:12px 14px 10px;border-top:1px dashed var(--line-l);border-bottom:1px dashed var(--line-l);
    background:#fff;
  }}
  .nd{{position:relative;text-align:center;padding:0 5px}}
  .nd-line{{
    position:absolute;top:14px;left:-50%;width:100%;height:3px;background:#DFE3E8;z-index:0;
  }}
  .nd:first-child .nd-line{{display:none}}
  .nd.st-done .nd-line{{background:var(--red)}}
  .nd.st-in_progress .nd-line{{background:linear-gradient(90deg,var(--red) 60%,#DFE3E8 100%)}}

  .nd-dot{{
    position:relative;z-index:1;width:28px;height:28px;line-height:24px;border-radius:50%;
    margin:0 auto 5px;font-size:12px;font-weight:700;
    border:2px solid #CFD5DD;background:#fff;color:var(--t4);
  }}
  .nd.st-done .nd-dot{{background:var(--red);border-color:var(--red);color:#fff}}
  .nd.st-in_progress .nd-dot{{
    background:#fff;border:3px solid var(--red);color:var(--red);
    box-shadow:0 0 0 4px rgba(192,0,0,.14);
  }}
  .nd.st-blocked .nd-dot{{background:var(--red-d);border-color:var(--red-d);color:#fff}}

  .nd-code{{font-size:10px;font-weight:700;color:var(--t3)}}
  .nd.st-done .nd-code,.nd.st-in_progress .nd-code{{color:var(--red)}}
  .nd-name{{font-size:11.5px;font-weight:700;color:var(--t2);margin-top:1px}}
  .nd.st-pending .nd-name{{color:var(--t4);font-weight:400}}
  .nd-date{{display:block;font-size:10px;color:var(--t4);margin-top:1px}}
  .nd-tip{{
    margin-top:5px;padding:4px 6px;font-size:10.5px;line-height:1.4;
    color:var(--t2);background:var(--fill);border-radius:3px;text-align:left;
    min-height:38px;
  }}
  .nd.st-done .nd-tip{{background:var(--red-soft);color:var(--t1)}}
  .nd.st-in_progress .nd-tip{{background:#FFF3F3;border:1px solid var(--red-mid);color:var(--t1)}}
  .nd.st-pending .nd-tip{{background:#FAFAFB;color:var(--t4)}}

  .pc-foot{{padding:8px 14px 10px;background:#FAFBFD;font-size:11.5px;color:var(--t2)}}
  .pf-item{{margin-bottom:3px;line-height:1.55}}
  .pf-item:last-child{{margin-bottom:0}}

  /* 汇总矩阵表 */
  .tbl{{width:100%;border-collapse:collapse;table-layout:fixed}}
  .tbl th{{background:var(--red);color:#fff;font-size:11.5px;font-weight:700;
    padding:7px 7px;text-align:left;border:1px solid var(--red)}}
  .tbl th.sub{{background:var(--red-d)}}
  .tbl th.c,.tbl td.c{{text-align:center}}
  .tbl td{{border:1px solid var(--line);padding:7px 8px;font-size:11.5px;color:var(--t2);vertical-align:middle}}
  .tbl td.lbl{{background:var(--red-soft);font-weight:700;color:var(--t1)}}
  .tbl td .sm{{display:block;font-weight:400;font-size:10.5px;color:var(--t3);margin-top:2px}}
  .stc-done{{color:var(--red);font-size:15px;font-weight:700;background:#FFF7F7}}
  .stc-in_progress{{color:var(--red);font-size:15px;font-weight:700;background:#FDECEC}}
  .stc-pending{{color:#C8CDD6;font-size:14px}}
  .stc-blocked{{color:var(--red-d);font-size:14px;font-weight:700;background:#F9E0E0}}

  .legend{{display:flex;gap:18px;flex-wrap:wrap;font-size:11px;color:var(--t3);margin-top:10px}}
  .sumbar{{margin-top:18px;background:var(--red);color:#fff;padding:11px 16px;display:flex;gap:16px;align-items:center}}
  .sumbar .sk{{font-size:12.5px;font-weight:700;padding-right:16px;border-right:1px solid rgba(255,255,255,.45);flex-shrink:0}}
  .sumbar .sv{{font-size:11.5px;line-height:1.6}}
  .sumbar .sv code{{background:rgba(255,255,255,.18);color:#fff}}

  @media (max-width:980px){{
    .kpis{{grid-template-columns:repeat(2,1fr)}}
    .pipeline{{grid-template-columns:1fr;gap:8px}}
    .nd-line{{display:none}}
  }}
  @media print{{
    body{{background:#fff;padding:0}}
    .page{{box-shadow:none;padding:12px 16px;max-width:none}}
    .bar{{display:none}}
  }}
</style>
</head>
<body>
<div class="page">

  <div class="hd">
    <div>
      <h1>{esc(prog['title'])}</h1>
      <div class="sub">{esc(prog['subtitle'])}</div>
    </div>
    <div class="hd-right">
      最后更新：<b>{esc(prog['updated_at'])}</b><br/>
      数据源：<code>progress/pipeline_status.json</code>
    </div>
  </div>

  <div class="why">
    <div class="wk">总体目标</div>
    <div class="wv">
      {esc(prog['overall_goal'])}<br/>
      <b>全仓基线：</b>{esc(prog['hardware_baseline'])}
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kv">{total_tasks}</div><div class="kl">纳管适配任务组</div></div>
    <div class="kpi"><div class="kv">{done_nodes}/{total_nodes} ({overall_pct}%)</div><div class="kl">Pipeline 节点总完成度</div></div>
    <div class="kpi"><div class="kv">{in_prog_tasks}</div><div class="kl">当前推进中任务</div></div>
    <div class="kpi"><div class="kv">{pr_submitted_tasks}</div><div class="kl">已提交社区 PR</div></div>
    <div class="kpi muted"><div class="kv">{merged_tasks}</div><div class="kl">已正式合入主干 (S7)</div></div>
  </div>

  <div class="sec-hd">
    <h2>一、逐任务可视化 Pipeline 跟踪（S1 Gap 审计 → S7 PR 合入主干）</h2>
    <span class="hint">每次 Agent 或成员完成一个节点后，执行 <code>python3 harness/update_progress.py</code> 自动刷新本看板</span>
  </div>

  <div class="bar">
    <div class="pills">
      <button class="pill active" data-filter="ALL">全部任务 ({total_tasks})</button>
      <button class="pill" data-filter="active">推进中 ({in_prog_tasks})</button>
      <button class="pill" data-filter="pr">已提 PR ({pr_submitted_tasks})</button>
      <button class="pill" data-filter="planned">待启动</button>
      <button class="pill" data-filter="merged">已合入 ({merged_tasks})</button>
    </div>
    <input class="search" id="q" type="search" placeholder="筛选任务 / 算子 / 模型 / 负责人…" />
  </div>

  <div id="cards">{''.join(cards_html)}</div>

  <div class="sec-hd dark">
    <h2>二、全局任务节点进度矩阵（一页打印/周报视图）</h2>
    <span class="hint">● 已完成 &nbsp; ◎ 执行中 &nbsp; ○ 待执行 &nbsp; ✕ 受阻</span>
  </div>
  <table class="tbl">
    <colgroup>
      <col style="width:120px"><col style="width:280px">
      <col style="width:62px"><col style="width:62px"><col style="width:62px"><col style="width:62px"><col style="width:62px"><col style="width:62px"><col style="width:62px">
      <col style="width:160px"><col style="width:auto">
    </colgroup>
    <thead>
      <tr>
        <th>批次 / 框架</th>
        <th>子任务名称</th>
        {stage_headers}
        <th class="c">社区 PR</th>
        <th>下一步动作</th>
      </tr>
    </thead>
    <tbody id="mat-body">{''.join(table_rows_html)}</tbody>
  </table>

  <div class="legend">
    <span><b style="color:var(--red)">✓ / ●</b> 节点已完成（已验收实测证据）</span>
    <span><b style="color:var(--red)">◎</b> 当前执行中节点</span>
    <span><b style="color:var(--t4)">○</b> 待执行节点</span>
    <span><b style="color:var(--red-d)">! / ✕</b> 受阻需介入</span>
  </div>

  <div class="sumbar">
    <div class="sk">团队更新约定</div>
    <div class="sv">
      所有 Agent 与研发同学在完成任一 Pipeline 节点（S1–S7）后，必须执行
      <code>python3 harness/update_progress.py --task &lt;id&gt; --stage &lt;S1..S7&gt; --status done --evidence "&lt;实测结论&gt;"</code>
      刷新 <code>progress/pipeline_status.json</code> 与本 HTML 看板并随代码提交，保持仓内全局目标与子任务进展 100% 实时一致。
    </div>
  </div>

</div>

<script>
(function(){{
  var cur="ALL";
  var cards=Array.prototype.slice.call(document.querySelectorAll(".pipe-card"));
  var rows=Array.prototype.slice.call(document.querySelectorAll("#mat-body tr.row"));
  function apply(){{
    var q=document.getElementById("q").value.trim().toLowerCase();
    function match(el){{
      var st=el.dataset.state;
      var okSt=(cur==="ALL"||(cur==="pr"?(st==="active"||st==="pr"||st==="merged")&&el.textContent.indexOf("#")!==-1:st===cur));
      var okQ=(!q||el.textContent.toLowerCase().indexOf(q)!==-1);
      return okSt&&okQ;
    }}
    cards.forEach(function(c){{ c.style.display=match(c)?"":"none"; }});
    rows.forEach(function(r){{ r.style.display=match(r)?"":"none"; }});
  }}
  document.querySelectorAll(".pill").forEach(function(b){{
    b.addEventListener("click",function(){{
      document.querySelectorAll(".pill").forEach(function(x){{x.classList.remove("active")}});
      b.classList.add("active"); cur=b.dataset.filter; apply();
    }});
  }});
  document.getElementById("q").addEventListener("input",apply);
  apply();
}})();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Update pipeline progress JSON and render HTML dashboard.")
    ap.add_argument("--json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--html", type=Path, default=DEFAULT_HTML)
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--task", help="Existing task id to update")
    ap.add_argument("--stage", help="Stage key (gap_audit|single_op_bench|framework_integrate|pr_submitted|e2e_verify|community_review|pr_merged)")
    ap.add_argument("--status", choices=VALID_STATUSES)
    ap.add_argument("--evidence", help="Short verified evidence string for this stage")
    ap.add_argument("--metrics", help="Updated task metrics_summary")
    ap.add_argument("--next-action", help="Updated task next_action")
    ap.add_argument("--pr-number", help="e.g. sgl-project/sglang#61830")
    ap.add_argument("--pr-url", help="PR URL")
    ap.add_argument("--pr-state", help="e.g. Ready (Opt-in) / Merged")
    ap.add_argument("--owner", help="Task owner")
    # Add new task
    ap.add_argument("--add-task", help="Create a new task with this id")
    ap.add_argument("--title", help="New task title")
    ap.add_argument("--framework", default="SGLang")
    ap.add_argument("--op-repo", default="flashinfer-ascend")
    ap.add_argument("--batch", default="Batch 2")
    ap.add_argument("--priority", default="P1")
    ap.add_argument("--operators", default="", help="Comma-separated operator APIs")
    ap.add_argument("--models", default="", help="Comma-separated target models")
    args = ap.parse_args()

    data = json.loads(args.json.read_text(encoding="utf-8"))
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    today_str = datetime.now().strftime("%Y-%m-%d")
    stage_keys = [s["key"] for s in data["stages"]]

    if args.add_task:
        if any(t["id"] == args.add_task for t in data["tasks"]):
            print(f"ERROR: task id '{args.add_task}' already exists", file=sys.stderr)
            return 1
        data["tasks"].append({
            "id": args.add_task,
            "batch": args.batch,
            "priority": args.priority,
            "title": args.title or args.add_task,
            "framework": args.framework,
            "op_repo": args.op_repo,
            "operators": [x.strip() for x in args.operators.split(",") if x.strip()],
            "target_models": [x.strip() for x in args.models.split(",") if x.strip()],
            "owner": args.owner or "待认领",
            "pr_number": args.pr_number or "",
            "pr_url": args.pr_url or "",
            "pr_state": args.pr_state or "未提单",
            "metrics_summary": args.metrics or "",
            "next_action": args.next_action or "",
            "updated_at": now_str,
            "nodes": {k: {"status": "pending", "date": "", "evidence": ""} for k in stage_keys},
        })
        data["program"]["updated_at"] = now_str

    if args.task and not args.render_only:
        matches = [t for t in data["tasks"] if t["id"] == args.task]
        if not matches:
            print(f"ERROR: unknown task '{args.task}'. Available: {[t['id'] for t in data['tasks']]}", file=sys.stderr)
            return 1
        t = matches[0]
        if args.stage:
            if args.stage not in stage_keys:
                print(f"ERROR: unknown stage '{args.stage}'. Valid: {stage_keys}", file=sys.stderr)
                return 1
            nd = t["nodes"].setdefault(args.stage, {"status": "pending", "date": "", "evidence": ""})
            if args.status:
                nd["status"] = args.status
            if args.evidence is not None:
                nd["evidence"] = args.evidence
            nd["date"] = today_str
        if args.metrics is not None:
            t["metrics_summary"] = args.metrics
        if args.next_action is not None:
            t["next_action"] = args.next_action
        if args.pr_number is not None:
            t["pr_number"] = args.pr_number
        if args.pr_url is not None:
            t["pr_url"] = args.pr_url
        if args.pr_state is not None:
            t["pr_state"] = args.pr_state
        if args.owner is not None:
            t["owner"] = args.owner
        t["updated_at"] = now_str
        data["program"]["updated_at"] = now_str

    args.json.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(render_html(data), encoding="utf-8")
    print(f"Updated {args.json} and rendered {args.html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
