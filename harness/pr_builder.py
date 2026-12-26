#!/usr/bin/env python3
"""Render a community-compliant PR description from a task spec and 950 benchmark JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if yaml is None:
        raise RuntimeError("PyYAML is required: pip install pyyaml")
    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    bench = json.loads(args.bench.read_text(encoding="utf-8"))

    lines = [
        "## Motivation",
        "",
        f"Integrate validated Ascend 950 (`{spec.get('soc_gate', 'arch35')}`) operators from "
        f"`{spec['third_party']['repo']}` (`{spec['third_party']['package']}`) into `{spec['framework']}` "
        f"for target models: {', '.join(spec.get('target_models', []))}.",
        "",
        "## Modifications",
        "",
    ]
    for op in spec.get("operators", []):
        decision = op.get("decision", "evaluate")
        lines.append(
            f"- **`{op['name']}`** ({decision}): `{op['baseline']}` → `{op['candidate']}`"
        )
    lines += [
        "",
        "## Speed Tests and Profiling (Ascend 950, L2-Flush + 21-Trial P50 & ACLGraph)",
        "",
    ]
    if bench.get("decode"):
        lines += [
            "### Decode",
            "",
            "| Batch | Eager L2-Flush P50 (us) | Eager Speedup | ACLGraph P50 (us) | ACLGraph Speedup |",
            "|---:|---:|---:|---:|---:|",
        ]
        for r in bench["decode"]:
            lines.append(
                f"| {r['batch']} | {r['eager_base_p50_us']} → {r['eager_cand_p50_us']} | "
                f"**{r['eager_speedup']}x** | {r['graph_base_p50_us']} → {r['graph_cand_p50_us']} | "
                f"**{r['graph_speedup']}x** |"
            )
        lines.append("")
    if bench.get("prefill"):
        lines += [
            "### Prefill",
            "",
            "| SeqLen `T` | Eager L2-Flush P50 (us) | Eager Speedup | Candidate ACLGraph P50 (us) |",
            "|---:|---:|---:|---:|",
        ]
        for r in bench["prefill"]:
            lines.append(
                f"| {r['T']} | {r['eager_base_p50_us']} → {r['eager_cand_p50_us']} | "
                f"**{r['eager_speedup']}x** | {r['graph_cand_p50_us']} |"
            )
        lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rendered PR body to {args.out}")


if __name__ == "__main__":
    main()
