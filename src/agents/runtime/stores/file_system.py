from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from ..events import Event, EventType
from ..redaction import redact_record
from ._files import RunFiles
from .interface import EventStore

logger = logging.getLogger(__name__)


class FileSystemEventStore(RunFiles, EventStore):
    """Append ordered JSON lines and/or a readable Markdown trace for each run."""

    def __init__(
        self,
        runs_dir: Path | str,
        generate_markdown: bool = True,
        *,
        write_jsonl: bool = True,
        redact_secrets: bool = True,
    ):
        super().__init__(runs_dir)
        self.generate_markdown = generate_markdown
        self.write_jsonl = write_jsonl
        self.redact_secrets = redact_secrets

    async def append(self, event: Event) -> None:
        await self.locked(event.run_id, lambda: self._append(event))

    def _append(self, event: Event) -> None:
        if self.redact_secrets:
            event = Event.from_dict(redact_record(event.to_dict()))
        entries = {}
        if self.write_jsonl:
            entries["events.jsonl"] = event.to_json()
        if self.generate_markdown:
            entries["trace.md"] = self._format_event_markdown(event)
        with self.directory(event.run_id, create=True) as directory:
            for name in entries:
                directory.check_file(name)
            for name, content in entries.items():
                fd = directory.open(name, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
                with os.fdopen(fd, "a", encoding="utf-8", errors="backslashreplace") as file:
                    if hasattr(os, "fchmod"):
                        os.fchmod(fd, 0o600)
                    file.write(content + "\n")
                    file.flush()

    async def get_events(self, run_id: str) -> list[Event]:
        """Read valid JSONL records, skipping corrupt lines without logging their content."""
        return await self.locked(run_id, lambda: self._read(run_id))

    def _read(self, run_id: str) -> list[Event]:
        events = []
        try:
            with self.directory(run_id) as directory:
                with os.fdopen(directory.open("events.jsonl", os.O_RDONLY), "rb") as file:
                    for number, line in enumerate(file, 1):
                        if not line.strip():
                            continue
                        try:
                            event = Event.from_json(line.decode("utf-8"))
                            if event.run_id != run_id:
                                raise ValueError("Mismatched event ID")
                            events.append(event)
                        except (ValueError, TypeError, KeyError, RecursionError):
                            logger.warning("Invalid event in %s at line %d", run_id, number)
        except FileNotFoundError:
            return []
        return events

    def _format_event_markdown(self, event: Event) -> str:
        """Keep untrusted payloads inside a fence longer than any embedded backticks."""
        title = event.event_type.value.replace("_", " ").title()
        if event.event_type == EventType.RUN_STARTED:
            title = f"Agent Run Trace — `{event.run_id}`"
        elif event.event_type == EventType.PHASE_CHANGED:
            title = f"Phase: {event.phase.value}"
        tool = event.payload.get("tool")
        if isinstance(tool, str) and re.fullmatch(r"[\w.-]+", tool):
            title += f": `{tool}`"
        metadata = {"timestamp": event.timestamp, "agent": event.agent_name}
        payload = event.to_dict()["payload"]
        for key in metadata:
            payload.pop(key, None)
        body = json.dumps({**metadata, **payload}, ensure_ascii=False, indent=2)
        if event.event_type == EventType.TOOL_RESULT and len(body) > 1000:
            body = body[:1000] + "... (truncated)"
        fence = "`" * max(3, 1 + max(map(len, re.findall(r"`+", body)), default=0))
        level = "#" if event.event_type == EventType.RUN_STARTED else "###"
        return f"{level} {title}\n\n{fence}json\n{body}\n{fence}\n"
