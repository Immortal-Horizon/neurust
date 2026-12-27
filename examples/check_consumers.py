#!/usr/bin/env python3
"""Compile every standalone Neurust consumer against the locked workspace API."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CONSUMERS = (
    "consumers/provider-only",
    "consumers/protocol-only",
    "consumers/agent-no-providers",
    "consumers/agent-no-sqlite",
    "consumers/agent-no-workspace",
    "consumers/sqlite-no-shell-jobs",
    "consumers/mcp-no-providers",
    "consumers/complete",
    "custom-provider",
    "custom-tool",
    "local-only-agent",
    "non-coding-assistant",
)


def main() -> int:
    for consumer in CONSUMERS:
        manifest = ROOT / "examples" / consumer / "Cargo.toml"
        print(f"Checking {consumer}", flush=True)
        result = subprocess.run(
            ["cargo", "check", "--manifest-path", str(manifest), "--locked"],
            cwd=ROOT,
            check=False,
        )
        if result.returncode:
            return result.returncode
    return subprocess.run(
        ["cargo", "check", "--package", "neurust", "--no-default-features", "--locked"],
        cwd=ROOT,
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
