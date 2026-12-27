from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


def validate_run_id(run_id: str) -> str:
    """Accept a single portable path component, including legacy run IDs."""
    if (
        not isinstance(run_id, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id)
        or ".." in run_id
        or run_id.endswith(".")
    ):
        raise ValueError("Invalid run_id")
    return run_id


def normalized_root(root: Path | str) -> Path:
    return Path(os.path.normpath(os.path.abspath(root)))


def storage_boundary(root: Path, run_id: str | None = None) -> tuple[Path, Path]:
    """Resolve trusted parents and keep all storage components relative to that base."""
    root = normalized_root(root)
    if root.is_symlink():
        raise ValueError("Unsafe run directory")
    parent = root.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    base = parent.resolve(strict=True)
    tail = root.relative_to(parent)
    if run_id is not None:
        tail /= validate_run_id(run_id)
    path = base
    for component in tail.parts:
        path /= component
        if path.is_symlink():
            raise ValueError("Unsafe run directory")
    return base, tail


def run_directory(root: Path, run_id: str) -> Path:
    base, tail = storage_boundary(root, validate_run_id(run_id))
    return base / tail


@dataclass
class RuntimeConfig:
    """Runtime settings. Only configure MCP commands from trusted sources."""

    persistence_dir: Path | str = Path(".runtime")
    enable_persistence: bool = True
    log_format: Literal["jsonl", "markdown", "both"] = "both"
    verbose: bool = False
    enable_mcp: bool = True
    mcp_servers: dict[str, list[str]] = field(default_factory=dict)
    max_turns: int = 10
    timeout_seconds: float | None = 300.0
    load_project_context: bool = False
    max_project_context_bytes: int = 65536
    strict_resume: bool = True
    strict_mcp: bool = False
    allowed_mcp_commands: set[str] | None = None
    allowed_mcp_env: set[str] = field(default_factory=set)
    redact_secrets: bool = True

    def __post_init__(self) -> None:
        self.persistence_dir = Path(self.persistence_dir)
        if self.log_format not in ("jsonl", "markdown", "both"):
            raise ValueError("log_format must be jsonl, markdown or both")
        for key in ("max_turns", "max_project_context_bytes"):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        timeout = self.timeout_seconds
        if timeout is not None and (
            not isinstance(timeout, (float, int))
            or isinstance(timeout, bool)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite or None")
        self.validate_mcp()

    def validate_mcp(self) -> None:
        """Check again before starting processes because config is mutable."""
        for allowed in (
            self.allowed_mcp_env,
            self.allowed_mcp_commands if self.allowed_mcp_commands is not None else set(),
        ):
            if not isinstance(allowed, (set, frozenset)) or not all(
                isinstance(item, str) and item for item in allowed
            ):
                raise ValueError("MCP allowlists must be sets of nonempty strings")
        if not isinstance(self.mcp_servers, dict):
            raise ValueError("mcp_servers must map server names to argument lists")
        for name, argv in self.mcp_servers.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("MCP servers require a name")
            if (
                not isinstance(argv, list)
                or not argv
                or any(not isinstance(arg, str) or "\0" in arg for arg in argv)
                or not argv[0].strip()
                or re.search(r"[\r\n;&|<>$`]", argv[0])
            ):
                raise ValueError("Expected an MCP executable and string arguments")
            if self.allowed_mcp_commands is not None and argv[0] not in self.allowed_mcp_commands:
                raise ValueError("MCP command is not allowed")

    @property
    def runs_dir(self) -> Path:
        return normalized_root(Path(self.persistence_dir) / "runs")

    def get_run_dir(self, run_id: str) -> Path:
        return run_directory(self.runs_dir, run_id)
