"""Repo-level guards from bootstrap: registries are consistent and every platform locks one torch release."""

import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_registry_check_passes() -> None:
    """The registry consistency check (BOOT-4, BOOT-11) reports no errors from inside the repo."""
    proc = subprocess.run(
        [sys.executable, "tools/registry/registry.py", "check"], cwd=REPO, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_torch_release_same_on_every_platform() -> None:
    """CI's CPU wheel and the Windows CUDA wheel share one release, so CI tests what runs here (A001)."""
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    torches = [pkg for pkg in lock["package"] if pkg["name"] == "torch"]
    releases = {pkg["version"].split("+")[0] for pkg in torches}
    assert len(releases) == 1, f"torch locked at several releases: {sorted(releases)}"
    # PyPI's Windows wheel is CPU-only, so losing the cu128 source would silently drop the GPU.
    windows_sources = {
        pkg["source"].get("registry", "") for pkg in torches if pkg["version"].endswith("+cu128")
    }
    assert windows_sources == {"https://download.pytorch.org/whl/cu128"}, windows_sources
