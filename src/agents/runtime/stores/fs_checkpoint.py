from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from ..config import validate_run_id
from ..redaction import redact_record
from ..state import AgentState
from ._files import RunFiles
from .checkpoint import CheckpointStore

logger = logging.getLogger(__name__)


class FileSystemCheckpointStore(RunFiles, CheckpointStore):
    """Save the latest conversation snapshot by atomic replacement."""

    def __init__(self, runs_dir: Path | str, *, redact_secrets: bool = True):
        super().__init__(runs_dir)
        self.redact_secrets = redact_secrets

    async def save(self, state: AgentState) -> None:
        state.touch()
        data = state.to_dict()
        await self.locked(state.run_id, lambda: self._save(data))

    def _save(self, data: dict[str, Any]) -> None:
        if self.redact_secrets:
            data = redact_record(data)
        with self.directory(data["run_id"], create=True) as directory:
            directory.check_file("state.json")
            name = f".state.{uuid.uuid4().hex}.tmp"
            fd = directory.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as file:
                    json.dump(data, file, indent=2)
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(
                    directory.relative(name),
                    directory.relative("state.json"),
                    src_dir_fd=directory.fd,
                    dst_dir_fd=directory.fd,
                )
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(directory.relative(name), dir_fd=directory.fd)

    async def load(self, run_id: str) -> AgentState | None:
        return await self.locked(run_id, lambda: self._load(run_id))

    def _load(self, run_id: str) -> AgentState | None:
        try:
            with self.directory(run_id) as directory:
                with os.fdopen(directory.open("state.json", os.O_RDONLY), "rb") as file:
                    content = file.read()
        except FileNotFoundError:
            return None
        try:
            state = AgentState.from_json(content.decode("utf-8"))
            if state.run_id != run_id:
                raise ValueError("Mismatched checkpoint ID")
            return state
        except (ValueError, TypeError, KeyError, RecursionError):
            logger.warning("Invalid checkpoint for run %s", run_id)
            return None

    async def list_runs(self) -> list[str]:
        return await asyncio.to_thread(self._list_runs)

    def _list_runs(self) -> list[str]:
        runs = []
        with suppress(FileNotFoundError), self.directory() as root:
            with os.scandir(root.path if root.fd is None else root.fd) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        with suppress(ValueError):
                            runs.append(validate_run_id(entry.name))
        return sorted(runs)
