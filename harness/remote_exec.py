#!/usr/bin/env python3
"""Execute commands inside a configured Ascend 950 Docker container over SSH.

Reads connection parameters strictly from gitignored ``configs/machines.local.yaml``
so team scripts never hardcode IPs, usernames, or container names.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


def load_machine_config(config_path: Path, machine_name: str | None) -> dict:
    if yaml is None:
        raise RuntimeError("PyYAML is required: pip install pyyaml")
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing {config_path}. Copy configs/machines.example.yaml to "
            f"{config_path} and fill in your Ascend 950 machine details."
        )
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    name = machine_name or data.get("default_machine")
    machines = data.get("machines", {})
    if name not in machines:
        raise KeyError(f"Machine {name!r} not found in {config_path}")
    return machines[name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/machines.local.yaml",
    )
    parser.add_argument("--machine", default=None)
    parser.add_argument("--cmd", required=True, help="Shell command to execute inside container")
    args = parser.parse_args()

    cfg = load_machine_config(args.config, args.machine)
    target = f"{cfg['ssh_user']}@{cfg['ssh_host']}" if cfg.get("ssh_user") else cfg["ssh_host"]
    cann_env = cfg.get("cann_env_script", "/usr/local/Ascend/cann/set_env.sh")
    inner = f"source {shlex.quote(cann_env)} 2>/dev/null || true; {args.cmd}"
    docker_cmd = f"docker exec {shlex.quote(cfg['docker_container'])} bash -c {shlex.quote(inner)}"
    res = subprocess.run(["ssh", "-o", "BatchMode=yes", target, docker_cmd])
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()
