#!/usr/bin/env python3
"""Initialize a clean personal-fork + git worktree workspace for a framework PR.

Keeps framework checkouts isolated under gitignored ``workspaces/`` with
``origin`` pointing to the developer's GitHub fork and ``upstream`` pointing to
the community repository. Never writes any token into ``.git/config``.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

UPSTREAMS = {
    "sglang": "https://github.com/sgl-project/sglang.git",
    "vllm-ascend": "https://github.com/vllm-project/vllm-ascend.git",
}


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=sorted(UPSTREAMS), required=True)
    parser.add_argument("--fork-owner", required=True, help="Your GitHub username")
    parser.add_argument("--branch", required=True, help="Feature branch name (e.g. feat/npu-kda-fla-npu)")
    parser.add_argument("--depth", type=int, default=30, help="Shallow clone depth")
    parser.add_argument(
        "--workspaces-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "workspaces",
    )
    args = parser.parse_args()

    fork_url = f"https://github.com/{args.fork_owner}/{args.framework}.git"
    upstream_url = UPSTREAMS[args.framework]
    base_repo = args.workspaces_dir / args.framework
    wt_dir = args.workspaces_dir / f"{args.framework}-{args.branch.replace('/', '_')}"

    args.workspaces_dir.mkdir(parents=True, exist_ok=True)
    if not base_repo.exists():
        _run(["git", "clone", "--depth", str(args.depth), fork_url, str(base_repo)])
        _run(["git", "remote", "add", "upstream", upstream_url], cwd=base_repo)
    else:
        _run(["git", "remote", "set-url", "origin", fork_url], cwd=base_repo)
        _run(["git", "fetch", "--depth", str(args.depth), "origin", "main"], cwd=base_repo)

    if not wt_dir.exists():
        _run(
            ["git", "worktree", "add", "-B", args.branch, str(wt_dir), "origin/main"],
            cwd=base_repo,
        )
    print(f"\nWorkspace ready: {wt_dir}\n  origin   = {fork_url}\n  upstream = {upstream_url}")


if __name__ == "__main__":
    main()
