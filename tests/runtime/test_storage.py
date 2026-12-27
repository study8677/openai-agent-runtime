from __future__ import annotations

import asyncio
import json
import os
import stat
import time
from dataclasses import FrozenInstanceError
from datetime import datetime
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from agents.runtime import (
    AgentPhase,
    AgentState,
    Event,
    EventType,
    FileSystemCheckpointStore,
    FileSystemEventStore,
    RuntimeConfig,
)
from agents.runtime.redaction import redact
from agents.tool import ToolOutputText


def state(run_id="run"):
    return AgentState(run_id, AgentPhase.INIT, 0, "bot", work_dir="/original")


def event(run_id="run", **payload):
    return Event.create(run_id, EventType.TOOL_RESULT, AgentPhase.OBSERVING, "bot", payload)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_turns": 0},
        {"timeout_seconds": -1},
        {"timeout_seconds": float("nan")},
        {"max_project_context_bytes": 0},
        {"log_format": "csv"},
        {"mcp_servers": []},
        {"allowed_mcp_commands": ["python"]},
        {"allowed_mcp_commands": {""}},
        {"allowed_mcp_env": {"PATH", 1}},
        {"allowed_mcp_env": None},
        {"mcp_servers": {"": ["python"]}},
        {"mcp_servers": {"a": []}},
        {"mcp_servers": {"a": [" "]}},
        {"mcp_servers": {"a": ["sh;bad"]}},
        {"mcp_servers": {"a": ["python", None]}},
        {"mcp_servers": {"a": ["python", "\0"]}},
        {"mcp_servers": {"a": ["other"]}, "allowed_mcp_commands": {"python"}},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        RuntimeConfig(**kwargs)


def test_roundtrip():
    output = ToolOutputText(text="ok")
    item = event(output=output, more=[Path("file"), {1}, float("inf"), object()])
    data = item.to_dict()
    assert Event.from_dict(data) == item
    assert type(data["phase"]) is str
    assert datetime.fromisoformat(item.timestamp).utcoffset() is not None
    assert item.payload["output"]["text"] == "ok"
    with pytest.raises(FrozenInstanceError):
        item.timestamp = ""
    snapshot = state().to_dict()
    assert AgentState.from_dict(snapshot).to_dict() == snapshot
    assert type(snapshot["phase"]) is str
    assert datetime.fromisoformat(snapshot["updated_at"]).utcoffset() is not None


@pytest.mark.parametrize(
    "bad", ["", ".", "..", "a..b", "/tmp", "../test", "a/b", "a\\b", "a\x00", "a\n", "a" * 129]
)
async def test_unsafe_run_id(tmp_path, bad):
    config = RuntimeConfig(tmp_path)
    events = FileSystemEventStore(config.runs_dir)
    checkpoints = FileSystemCheckpointStore(config.runs_dir)
    with pytest.raises(ValueError):
        config.get_run_dir(bad)
    with pytest.raises(ValueError):
        await events.get_events(bad)
    with pytest.raises(ValueError):
        await events.append(event(bad))
    with pytest.raises(ValueError):
        await checkpoints.save(state(bad))
    with pytest.raises(ValueError):
        await checkpoints.load(bad)
    assert not config.runs_dir.exists()


async def test_missing_and_corrupt(tmp_path):
    root = tmp_path / "runs"
    events = FileSystemEventStore(root)
    checkpoints = FileSystemCheckpointStore(root)
    assert await checkpoints.list_runs() == []
    assert await checkpoints.load("run") is None
    assert await events.get_events("run") == []
    assert not root.exists()
    path = root / "run"
    path.mkdir(parents=True)
    (root / "file").touch()
    (root / ".invalid").mkdir()
    (root / "link").symlink_to(path)
    assert await checkpoints.list_runs() == ["run"]
    for data in [
        "{",
        "null",
        "{}",
        "[]",
        state("other").to_json(),
        json.dumps({**state().to_dict(), "phase": "bogus"}),
        json.dumps({**state().to_dict(), "messages": [42]}),
    ]:
        (path / "state.json").write_text(data)
        assert await checkpoints.load("run") is None
    (path / "events.jsonl").write_text(
        "\n".join(
            [
                "null",
                "{}",
                "{",
                "",
                event("other").to_json(),
                event().to_json(),
                json.dumps({**event().to_dict(), "payload": 42}),
            ]
        )
    )
    assert len(await events.get_events("run")) == 1


@pytest.mark.parametrize("component", ["root", "run", "state.json", "events.jsonl", "trace.md"])
async def test_reject_symlinks(tmp_path, component):
    root = tmp_path / "runs"
    outside = tmp_path / "outside"
    outside.mkdir()
    if component == "root":
        root.symlink_to(outside)
    elif component == "run":
        root.mkdir()
        (root / "run").symlink_to(outside)
    else:
        (root / "run").mkdir(parents=True)
        (root / "run" / component).symlink_to(outside / "file")
    if component in ("root", "run"):
        with pytest.raises(ValueError):
            RuntimeConfig(tmp_path).get_run_dir("run")
        if component == "root":
            with pytest.raises(ValueError):
                await FileSystemCheckpointStore(root).list_runs()
        else:
            assert await FileSystemCheckpointStore(root).list_runs() == []
    if component in ("root", "run", "state.json"):
        checkpoints = FileSystemCheckpointStore(root)
        with pytest.raises(ValueError):
            await checkpoints.save(state())
        with pytest.raises(ValueError):
            await checkpoints.load("run")
    if component != "state.json":
        events = FileSystemEventStore(root)
        with pytest.raises(ValueError):
            await events.append(event())
        if component != "trace.md":
            with pytest.raises(ValueError):
                await events.get_events("run")
    assert not list(outside.iterdir())


async def test_atomic_failure(tmp_path, monkeypatch):
    store = FileSystemCheckpointStore(tmp_path)
    snapshot = state()
    before = snapshot.updated_at
    await store.save(snapshot)
    assert snapshot.updated_at != before
    snapshot.turn_index = 42

    def fail(*args, **kwargs):
        raise OSError("disk error")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        await store.save(snapshot)
    loaded = await store.load("run")
    assert loaded and loaded.turn_index == 0 and loaded.work_dir == "/original"
    assert [p.name for p in (tmp_path / "run").iterdir()] == ["state.json"]


async def test_dual_write_order_and_concurrent_checkpoints(tmp_path):
    events = FileSystemEventStore(tmp_path)
    checkpoints = FileSystemCheckpointStore(tmp_path)
    await asyncio.gather(
        *(events.append(event(output=f"item-{i:02}")) for i in range(50)),
        *(checkpoints.save(state()) for _ in range(50)),
    )
    assert await checkpoints.load("run")
    records = await events.get_events("run")
    markdown = (tmp_path / "run" / "trace.md").read_text()
    assert len(records) == 50
    offsets = [markdown.index(e.payload["output"]) for e in records]
    assert sorted(offsets) == offsets


@pytest.mark.parametrize("enabled", [True, False])
async def test_redaction_permissions_and_fences(tmp_path, enabled):
    events = FileSystemEventStore(tmp_path, redact_secrets=enabled)
    checkpoints = FileSystemCheckpointStore(tmp_path, redact_secrets=enabled)
    sensitive = [
        "sk-proj-abc123",
        "ghp_abc123",
        "Bearer abc.def",
        "AKIA1234567890ABCDEF",
        "eyJabc.def.ghi",
        "https://login:pass@host",
        "--token=private",
    ]
    data = {
        "token": "secret1",
        "nested": [{"Authorization": "secret2", "cookie": "secret3"}],
        "args": ["--api-key", "secret4", *sensitive],
        "arguments": '{"api_key": "secret5"}',
        "output": "````\n<script>",
    }
    snapshot = state()
    snapshot.memory = data
    await checkpoints.save(snapshot)
    await events.append(event(**data))
    folder = tmp_path / "run"
    assert snapshot.memory["token"] == "secret1"
    if os.name == "posix":
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    for name in ("events.jsonl", "state.json", "trace.md"):
        path = folder / name
        if os.name == "posix":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
        text = path.read_text()
        assert ("[REDACTED]" in text) == enabled
        for value in [*sensitive, *(f"secret{i}" for i in range(1, 6))]:
            assert (value not in text) == enabled
    assert "`````json" in (folder / "trace.md").read_text()
    loaded = await checkpoints.load("run")
    assert loaded and json.loads(loaded.memory["arguments"])


@pytest.mark.parametrize("markdown", [True, False])
async def test_select_one_format(tmp_path, markdown):
    events = FileSystemEventStore(tmp_path, generate_markdown=markdown, write_jsonl=not markdown)
    await events.append(event(output="x" * 2000))
    folder = tmp_path / "run"
    assert (folder / "trace.md").exists() == markdown
    assert (folder / "events.jsonl").exists() != markdown


def test_non_serializable_payload_and_idempotent_redaction():
    class Invalid:
        def __str__(self):
            raise ValueError

    nested: list[object] = [Invalid()]
    nested.append(nested)
    assert event(items=nested).payload["items"] == ["<Invalid>", "[depth limit]"]
    data = [
        "AWS_SECRET_ACCESS_KEY=sensitive",
        "Authorization: Bearer sensitive",
        "{invalid",
        "--token",
        "sensitive",
    ]
    cleaned = redact(data)
    assert cleaned == redact(cleaned)
    assert "sensitive" not in str(cleaned)


async def test_cancelled_writer_keeps_lock(tmp_path, monkeypatch):
    import threading

    store = FileSystemCheckpointStore(tmp_path)
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    write = store._save

    def delayed(data):
        if data["turn_index"] == 0:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
        write(data)

    monkeypatch.setattr(store, "_save", delayed)
    old = asyncio.create_task(store.save(state()))
    await asyncio.wait_for(started.wait(), 5)
    old.cancel()
    with pytest.raises(asyncio.CancelledError):
        await old
    latest = state()
    latest.turn_index = 1
    new = asyncio.create_task(store.save(latest))
    try:
        await asyncio.sleep(0)
        assert not new.done()
    finally:
        release.set()
    await new
    stored = await store.load("run")
    assert stored and stored.turn_index == 1


async def test_portable_file_operations(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "supports_dir_fd", set())
    store = FileSystemCheckpointStore(tmp_path)
    await store.save(state())
    assert await store.load("run")


@pytest.mark.parametrize("portable", [False, True])
async def test_storage_below_symlinked_workspace(tmp_path, monkeypatch, portable):
    if portable:
        monkeypatch.setattr(os, "supports_dir_fd", set())
    workspace = tmp_path / "work"
    workspace.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(workspace, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    config = RuntimeConfig("alias/nonexistent/../new/actual")
    checkpoints = FileSystemCheckpointStore(config.runs_dir)
    events = FileSystemEventStore(config.runs_dir)
    expected = workspace.resolve() / "new/actual/runs/run"
    assert config.runs_dir == alias / "new/actual/runs"
    assert config.get_run_dir("run") == expected
    assert await checkpoints.list_runs() == []
    assert await checkpoints.load("run") is None
    assert await events.get_events("run") == []
    assert not list(workspace.iterdir())

    await checkpoints.save(state())
    record = event(output="ok")
    await events.append(record)
    assert config.get_run_dir("run") == expected
    assert (expected / "state.json").is_file()
    assert await checkpoints.load("run")
    assert await events.get_events("run") == [record]
    assert await checkpoints.list_runs() == ["run"]
    assert not (workspace / "nonexistent").exists()


@pytest.mark.parametrize(
    ("fragment", "count"),
    [("-----BEGIN PRIVATE KEY----- ", 400), ("secret_", 4000), ("api-", 3000)],
)
def test_redaction_bounds_backtracking(fragment, count):
    text = fragment * count + "!"
    start = time.process_time()
    assert redact(text) == text
    # Allow ample CPU time for a scan that normally takes a few milliseconds.
    assert time.process_time() - start < 0.5


@pytest.mark.parametrize(
    "key_format",
    [serialization.PrivateFormat.PKCS8, serialization.PrivateFormat.TraditionalOpenSSL],
)
def test_redaction_stops_at_next_pem_header(key_format):
    key = ec.generate_private_key(ec.SECP256R1())
    pem = (
        key.private_bytes(serialization.Encoding.PEM, key_format, serialization.NoEncryption())
        .decode()
        .strip()
    )
    header = pem.splitlines()[0]
    assert redact(f"{header}\nunfinished\n{pem}!") == f"{header}\nunfinished\n[REDACTED]!"


def test_redaction_free_text_boundaries():
    adjacent = "url='https://host.com',email='alice@example.com'"
    assert redact(adjacent) == adjacent
    assert redact("https://host.com<alice@example.com>") == "https://host.com<alice@example.com>"
    assert redact("https://user:p@ss@host.com/db") == "https://[REDACTED]@host.com/db"
    assert redact("--api-key-v2 raw-value") == "--api-key-v2 [REDACTED]"
    assert redact("--max-tokens=12 token=") == "--max-tokens=12 token="
    assert redact("error: --api-key-v2 raw-value --max-tokens 12") == (
        "error: --api-key-v2 [REDACTED] --max-tokens 12"
    )
    assert redact("https://host.com?token=raw-value&total_tokens=12") == (
        "https://host.com?token=[REDACTED]&total_tokens=12"
    )


async def test_redaction_preserves_telemetry_and_url_queries(tmp_path):
    sensitive = {
        "api_keys": ["one", "two"],
        "secret_value": "three",
        "password_hash": "four",
        "access_token_v2": "five",
        "DB-CREDENTIALS": "six",
        "private_keys": "seven",
        "clientSecret": "eight",
    }
    metrics = {
        "total_tokens": 12,
        "input_tokens": 8,
        "output_tokens": 4,
        "input_tokens_details": {"cached_tokens": 3},
        "output_tokens_details": {"reasoning_tokens": 2},
        "max_tokens": 100,
    }
    query = "https://example.com?email=alice@example.com"
    data = {
        **sensitive,
        "usage": metrics,
        "url": "https://user:p@ss@host.com/db",
        "query": query,
        "error": "failed: -----BEGIN RSA PRIVATE KEY-----\nraw-pem\n-----END RSA PRIVATE KEY-----!",
        "args": ["--api-keys", "raw-value", "secret_value=raw-value total_tokens=12"],
        "encoded": json.dumps({"password_hash": "raw-value"}),
    }
    snapshot = state()
    snapshot.memory = data
    checkpoints = FileSystemCheckpointStore(tmp_path)
    await checkpoints.save(snapshot)
    events = FileSystemEventStore(tmp_path)
    await events.append(event(**data))
    saved = await checkpoints.load("run")
    assert saved
    for clean in (saved.memory, (await events.get_events("run"))[0].payload):
        assert all(clean[key] == "[REDACTED]" for key in sensitive)
        assert clean["usage"] == metrics
        assert clean["url"] == "https://[REDACTED]@host.com/db"
        assert clean["query"] == query
        assert clean["error"] == "failed: [REDACTED]!"
        assert clean["args"] == [
            "--api-keys",
            "[REDACTED]",
            "secret_value=[REDACTED] total_tokens=12",
        ]
        assert json.loads(clean["encoded"]) == {"password_hash": "[REDACTED]"}
    for path in (tmp_path / "run").iterdir():
        text = path.read_text()
        assert "raw-pem" not in text and "raw-value" not in text and "ss@host" not in text


async def test_markdown_metadata_is_authoritative(tmp_path):
    record = event(timestamp="fake time", agent="fake agent", output="data")
    await FileSystemEventStore(tmp_path).append(record)
    markdown = (tmp_path / "run/trace.md").read_text()
    body = json.loads(markdown.split("```json\n")[1].split("\n```")[0])
    assert body == {"timestamp": record.timestamp, "agent": "bot", "output": "data"}
