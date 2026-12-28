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
    examples_root = ROOT / "examples"
    declared = set(CONSUMERS)
    discovered = {
        manifest.parent.relative_to(examples_root).as_posix()
        for manifest in examples_root.rglob("Cargo.toml")
    }
    if discovered != declared:
        missing = sorted(discovered - declared)
        stale = sorted(declared - discovered)
        if missing:
            print(f"Unlisted standalone consumers: {', '.join(missing)}", file=sys.stderr)
        if stale:
            print(f"Missing declared consumers: {', '.join(stale)}", file=sys.stderr)
        return 2

    failures = []
    for consumer in CONSUMERS:
        manifest = ROOT / "examples" / consumer / "Cargo.toml"
        print(f"Checking {consumer}", flush=True)
        result = subprocess.run(
            ["cargo", "check", "--manifest-path", str(manifest), "--locked"],
            cwd=ROOT,
            check=False,
        )
        if result.returncode:
            failures.append((consumer, result.returncode))
    print("Checking neurust without default features", flush=True)
    result = subprocess.run(
        ["cargo", "check", "--package", "neurust", "--no-default-features", "--locked"],
        cwd=ROOT,
        check=False,
    )
    if result.returncode:
        failures.append(("neurust --no-default-features", result.returncode))
    if failures:
        print("Consumer checks failed:", file=sys.stderr)
        for consumer, code in failures:
            print(f"  {consumer}: exit {code}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
