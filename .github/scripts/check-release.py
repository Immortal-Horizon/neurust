"""Fail before granting registry credentials or running expensive release jobs."""
import os
from pathlib import Path
import re
import subprocess
import tomllib

EXPECTED = set("""
neurust neurust-coding-agents neurust-core neurust-mcp neurust-protocol
neurust-providers neurust-shell neurust-store neurust-tools neurust-worker neurust-workspace
""".split())
PRIVATE = set()


def load(path):
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


workspace = load("Cargo.toml")["workspace"]
version = workspace["package"]["version"]
tag = os.environ["RELEASE_TAG"]
if not re.fullmatch(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag) or tag != "v" + version:
    raise SystemExit(f"Expected stable workspace tag v{version}, got {tag!r}")

packages = [load(path)["package"] for path in Path("crates").glob("*/Cargo.toml")]
public = {p["name"] for p in packages if "publish" not in p}
private = {p["name"] for p in packages if p.get("publish") is False}
if public != EXPECTED or private != PRIVATE or len(packages) != len(EXPECTED | PRIVATE):
    raise SystemExit(f"Review changed publication set: {public=}, {private=}")
for package in packages:
    if package["version"] != {"workspace": True}:
        raise SystemExit(f'{package["name"]} must inherit the workspace version')

revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
    print(f"revision={revision}\nversion={version}", file=output)
