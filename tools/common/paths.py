"""Where things live. The workspace holds docs, logs and tools; the project repo is cloned at repo/
(track checkouts at worktrees/<track>/). At bootstrap registries/ moves into repo/registries/, which then
becomes the single source of truth; every workspace tool resolves it through registries_dir()."""

from __future__ import annotations

from pathlib import Path

WS = Path(__file__).resolve().parents[2]
REPO = WS / "repo"


def registries_dir() -> Path:
    moved = REPO / "registries"
    return moved if moved.is_dir() else WS / "registries"


def results_dir() -> Path:
    """Code-written results (JSON). Before the repo exists there are none."""
    return REPO / "results"


def repo_exists() -> bool:
    return (REPO / ".git").exists()
