"""Shared filesystem boundaries for runtime stores."""

from __future__ import annotations

import asyncio
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar
from weakref import WeakValueDictionary

from ..config import normalized_root, storage_boundary, validate_run_id

_T = TypeVar("_T")


class RunFiles:
    def __init__(self, runs_dir: Path | str) -> None:
        self.runs_dir = normalized_root(runs_dir)
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    async def locked(self, run_id: str, operation: Callable[[], _T]) -> _T:
        lock = self._locks.setdefault(validate_run_id(run_id), asyncio.Lock())
        await lock.acquire()
        # A cancelled waiter cannot stop an in-flight filesystem operation.
        task = asyncio.create_task(asyncio.to_thread(operation))

        def finished(done: asyncio.Task[_T]) -> None:
            lock.release()
            if not done.cancelled():
                done.exception()

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    def check_root(self) -> tuple[Path, Path]:
        return storage_boundary(self.runs_dir)

    @contextmanager
    def directory(self, run_id: str | None = None, *, create: bool = False) -> Iterator[Directory]:
        base, tail = (
            self.check_root() if run_id is None else storage_boundary(self.runs_dir, run_id)
        )
        path = base / tail
        if os.open not in os.supports_dir_fd:
            if create:
                path.mkdir(mode=0o700, parents=True, exist_ok=True)
            yield Directory(path, None)
            return

        # Pin each component so a rename cannot redirect the next lookup through a link.
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(base, flags)
        try:
            for part in tail.parts:
                try:
                    child = os.open(part, flags, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    try:
                        os.mkdir(part, 0o700, dir_fd=fd)
                    except FileExistsError:
                        # Another run may have just created the shared root.
                        pass
                    child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            yield Directory(path, fd)
        finally:
            os.close(fd)


class Directory:
    def __init__(self, path: Path, fd: int | None) -> None:
        self.path = path
        self.fd = fd

    def relative(self, name: str) -> str:
        return str(self.path / name) if self.fd is None else name

    def check_file(self, name: str) -> None:
        try:
            info = os.stat(self.relative(name), dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Expected a regular runtime file without links")

    def open(self, name: str, flags: int) -> int:
        self.check_file(name)
        return os.open(
            self.relative(name),
            flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0),
            0o600,
            dir_fd=self.fd,
        )
