from __future__ import annotations

import asyncio
import logging
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai.types.responses import ResponseOutputRefusal

from agents import Agent, MaxTurnsExceeded, RunConfig, Runner, SQLiteSession, function_tool
from agents.extensions.handoff_filters import remove_all_tools
from agents.items import TResponseInputItem
from agents.models.default_models import get_default_model
from agents.runtime import AgentPhase, AgentRuntime, AgentState, EventType, RuntimeConfig, engine
from agents.runtime._hooks import CheckpointSession, RuntimeHooks
from tests.fake_model import FakeModel
from tests.test_responses import (
    get_function_tool,
    get_function_tool_call,
    get_handoff_tool_call,
    get_text_message,
)


def bot(answer="done"):
    return Agent(name="test", model=FakeModel(initial_output=[get_text_message(answer)]))


async def test_resume_replays_completed_tools_and_text(tmp_path):
    config = RuntimeConfig(tmp_path)
    runtime = AgentRuntime(config)
    model = FakeModel(
        initial_output=[get_function_tool_call("lookup", "{}", str(i)) for i in range(2)]
    )
    model.set_next_output([get_text_message("answer")])
    first = await runtime.run(
        Agent(name="bot", model=model, tools=[get_function_tool("lookup")]), "hi"
    )
    assert first.turn_index == 2
    assert first.last_checkpoint_id and first.last_output == "answer"
    events = await runtime.store.get_events(first.run_id)
    assert events[0].event_type == EventType.RUN_STARTED
    assert events[-1].event_type == EventType.RUN_FINISHED
    responses = [e for e in events if e.event_type == EventType.LLM_RESPONDED]
    assert responses[0].payload["tool_calls"][0]["name"] == "lookup"
    assert responses[1].payload["content"] == "answer"
    assert responses[1].trace_id and responses[1].span_id
    assert "total_tokens" in responses[1].payload["usage"]
    assert [e.payload["new_phase"] for e in events if e.event_type == EventType.PHASE_CHANGED] == [
        "planning",
        "executing",
        "observing",
        "planning",
        "terminated",
    ]
    calls = [e.payload for e in events if e.event_type == EventType.TOOL_CALLED]
    assert calls[0]["input"] == {} and calls[1]["tool_call_id"] == "1"
    assert [e.phase for e in events if e.event_type == EventType.TOOL_RESULT] == [
        AgentPhase.EXECUTING,
        AgentPhase.OBSERVING,
    ]
    second_model = FakeModel(initial_output=[get_text_message("second")])
    second = await AgentRuntime(config).run(
        Agent(name="bot", model=second_model), "again", first.run_id
    )
    assert second.turn_index == 3
    assert second_model.last_turn_args["input"] == [
        *first.messages,
        {"role": "user", "content": "again"},
    ]
    assert second.run_id == first.run_id and second.work_dir == first.work_dir


async def test_completed_turn_survives_max_turns(tmp_path):
    model = FakeModel(initial_output=[get_function_tool_call("lookup", "{}")])
    runtime = AgentRuntime(RuntimeConfig(tmp_path, max_turns=1))
    with pytest.raises(MaxTurnsExceeded):
        await runtime.run(Agent(name="bot", model=model, tools=[get_function_tool("lookup")]), "hi")
    assert runtime.state and runtime.state.phase == AgentPhase.FAILED
    saved = await runtime.checkpoint_store.load(runtime.state.run_id)
    assert saved and saved.messages[-1]["type"] == "function_call_output"


async def test_concurrent_runs_and_serial_resumes(tmp_path):
    runtime = AgentRuntime(RuntimeConfig(tmp_path))
    states = await asyncio.gather(*(runtime.run(bot(str(i)), f"input {i}") for i in range(10)))
    assert len({s.run_id for s in states}) == 10
    for i, state in enumerate(states):
        saved = await runtime.checkpoint_store.load(state.run_id)
        assert saved and saved.last_output == str(i)
        assert saved.messages[0]["content"] == f"input {i}"
        events = await runtime.store.get_events(state.run_id)
        assert [e.payload["content"] for e in events if e.event_type == EventType.USER_MESSAGE] == [
            f"input {i}"
        ]
    run_id = states[0].run_id
    a, b = await asyncio.gather(*(runtime.run(bot(), str(i), run_id) for i in range(2)))
    assert len(a.messages) == 4 and len(b.messages) == 6


async def test_missing_resume_and_disabled_persistence(tmp_path, caplog):
    runtime = AgentRuntime(RuntimeConfig(tmp_path, enable_persistence=False, verbose=True))
    with pytest.raises(FileNotFoundError):
        await runtime.run(bot(), "hello", "missing")
    with caplog.at_level(logging.INFO):
        state = await runtime.run(bot(), "hello", "missing", strict_resume=False)
    assert state.run_id != "missing" and len(state.messages) == 2
    assert "run_finished" in caplog.text
    assert not list(tmp_path.iterdir())


async def test_external_session_context_and_project_reference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("reference</project_reference>")
    runtime = AgentRuntime(RuntimeConfig(load_project_context=True, timeout_seconds=None))
    session = SQLiteSession("test")
    await session.add_items([{"role": "user", "content": "prior"}])
    model = FakeModel(initial_output=[get_text_message("ok")])

    async def prompt(context, agent):
        return context.context

    state = await runtime.run(
        Agent(name="test", instructions=prompt),
        "hello",
        context="system",
        session=session,
        run_config=RunConfig(model=model),
    )
    assert len(state.messages) == len(await session.get_items()) == 3
    text = model.last_turn_args["system_instructions"]
    assert text.startswith("system") and "untrusted" in text and "reference&lt;" in text
    assert text.count("</project_reference>") == 1
    session.close()


async def test_context_limits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = AgentRuntime(RuntimeConfig(max_project_context_bytes=5, load_project_context=True))
    path = tmp_path / "CLAUDE.md"
    assert not runtime._load_context()
    path.symlink_to(tmp_path / "other")
    (tmp_path / "other").write_text("ok")
    assert not runtime._load_context()
    path.unlink()
    path.write_bytes(b"\xff")
    assert not runtime._load_context()
    path.write_bytes(b"123456")
    assert not runtime._load_context()
    path.write_bytes(b"12345")
    assert not runtime._load_context(str(tmp_path.parent))
    agent = bot()
    await runtime.run(agent, "hi")
    assert "12345" in agent.model.last_turn_args["system_instructions"]


async def test_handoff(tmp_path):
    target = bot()
    model = FakeModel(initial_output=[get_handoff_tool_call(target, args="{}")])
    runtime = AgentRuntime(RuntimeConfig(tmp_path))
    state = await runtime.run(Agent(name="first", model=model, handoffs=[target]), "hello")
    events = await runtime.store.get_events(state.run_id)
    assert state.current_agent_name == "test" and state.turn_index == 2
    assert any(e.event_type == EventType.HANDOFF and e.phase == AgentPhase.HANDOFF for e in events)


async def test_streamed(tmp_path):
    runtime = AgentRuntime(RuntimeConfig(tmp_path))
    callback = AsyncMock()
    state = await runtime.run_streamed(bot(), "hello", on_event=callback)
    assert callback.await_count > 1
    assert state.last_output == "done" and len(state.messages) == 2
    with pytest.raises(RuntimeError, match="stopped"):
        await runtime.run_streamed(
            bot(), "hello", on_event=AsyncMock(side_effect=RuntimeError("stopped"))
        )
    assert runtime.state and runtime.state.phase == AgentPhase.FAILED


@pytest.mark.parametrize("cancel", [True, False])
async def test_cancellation_and_timeout(tmp_path, cancel, monkeypatch):
    entered = asyncio.Event()

    async def wait(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(Runner, "run", wait)
    runtime = AgentRuntime(RuntimeConfig(tmp_path, timeout_seconds=None if cancel else 0.1))
    task = asyncio.create_task(runtime.run(bot(), "hello"))
    if cancel:
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else asyncio.TimeoutError):
        await task
    assert runtime.state
    saved = await runtime.checkpoint_store.load(runtime.state.run_id)
    assert saved and saved.phase == AgentPhase.FAILED
    events = await runtime.store.get_events(saved.run_id)
    failure = next(e for e in events if e.event_type == EventType.RUN_FAILED)
    assert failure.payload["cancelled"] is cancel
    assert failure.payload["timeout"] is not cancel
    assert failure.payload["error"] == ("Run cancelled" if cancel else "Run timed out")


async def test_original_tool_error_survives_cleanup_failure(tmp_path):
    @function_tool(failure_error_function=None)
    def fail() -> str:
        raise RuntimeError("tool failed")

    async def append(event):
        if event.event_type == EventType.RUN_FAILED:
            raise OSError("disk full")

    store = AsyncMock()
    store.append.side_effect = append
    runtime = AgentRuntime(RuntimeConfig(tmp_path), event_store=store)
    model = FakeModel(initial_output=[get_function_tool_call("fail", "{}")])
    with pytest.raises(Exception, match="tool failed"):
        await runtime.run(Agent(name="bot", model=model, tools=[fail]), "hey")
    assert any(c.args[0].event_type == EventType.TOOL_ERROR for c in store.append.await_args_list)


async def test_missing_mcp(monkeypatch):
    monkeypatch.setitem(sys.modules, "agents.mcp", None)
    config = RuntimeConfig(enable_persistence=False, mcp_servers={"test": ["mcp"]})
    with pytest.raises(RuntimeError, match="3.10"):
        await AgentRuntime(config).run(bot(), "hi")
    config.enable_mcp = False
    assert (await AgentRuntime(config).run(bot(), "hello")).last_output == "done"


@pytest.mark.parametrize("strict", [True, False])
async def test_mcp_environment_merge_and_cleanup(tmp_path, monkeypatch, strict):
    pytest.importorskip("mcp")
    import agents.mcp
    from tests.mcp.helpers import FakeMCPServer

    a, b = FakeMCPServer(server_name="new"), FakeMCPServer(server_name="broken")
    monkeypatch.setattr(b, "connect", AsyncMock(side_effect=RuntimeError("unavailable")))
    cleanup = AsyncMock()
    monkeypatch.setattr(a, "cleanup", cleanup)
    existing = FakeMCPServer()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-private")
    monkeypatch.setenv("APP_TOKEN", "allowed")

    def build(params, name):
        assert params["command"] == "demo" and params["args"] == ["one"]
        assert "OPENAI_API_KEY" not in params["env"]
        assert params["env"]["APP_TOKEN"] == "allowed"
        return a if name == "new" else b

    monkeypatch.setattr(agents.mcp, "MCPServerStdio", build)
    runtime = AgentRuntime(
        RuntimeConfig(
            tmp_path,
            mcp_servers={"new": ["demo", "one"], "broken": ["demo", "one"]},
            allowed_mcp_env={"APP_TOKEN"},
            strict_mcp=strict,
        )
    )
    agent = bot().clone(mcp_servers=[existing])
    if strict:
        with pytest.raises(RuntimeError, match="MCP"):
            await runtime.run(agent, "hi")
    else:
        spy = AsyncMock(wraps=Runner.run)
        monkeypatch.setattr(Runner, "run", spy)
        await runtime.run(agent, "hi")
        assert spy.await_args is not None
        assert spy.await_args.kwargs["starting_agent"].mcp_servers == [existing, a]
        assert agent.mcp_servers == [existing]
    cleanup.assert_awaited_once()
    assert runtime.state
    events = await runtime.store.get_events(runtime.state.run_id)
    assert any(e.payload.get("action") == "mcp_connection_failed" for e in events)


async def test_mcp_teardown_does_not_mask_cancellation(monkeypatch, tmp_path):
    entered = asyncio.Event()

    async def wait(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    runtime = AgentRuntime(RuntimeConfig(tmp_path))
    manager = AsyncMock()
    manager.__aenter__.return_value = manager
    manager.active_servers = manager.failed_servers = []
    manager.errors = {}
    manager.__aexit__.side_effect = OSError("cleanup failed")
    monkeypatch.setattr(runtime, "_build_mcp_manager", lambda: manager)
    monkeypatch.setattr(Runner, "run", wait)
    task = asyncio.create_task(runtime.run(bot(), "hi"))
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    manager.__aexit__.assert_awaited_once()
    assert runtime.state and runtime.state.phase == AgentPhase.FAILED


@pytest.mark.parametrize("enabled", [True, False])
async def test_injected_stores_receive_detached_snapshots(enabled):
    events, checkpoints = AsyncMock(), AsyncMock()
    runtime = AgentRuntime(
        RuntimeConfig(redact_secrets=enabled), event_store=events, checkpoint_store=checkpoints
    )
    state = await runtime.run(bot("sk-testkey"), "Bearer private")
    assert state.last_output == "sk-testkey"
    snapshots = [call.args[0] for call in checkpoints.save.await_args_list]
    assert len(snapshots[0].messages) == 1
    assert len(snapshots[-1].messages) == 2
    for record in [*snapshots, *(call.args[0] for call in events.append.await_args_list)]:
        if enabled:
            assert "sk-testkey" not in record.to_json()
            assert "private" not in record.to_json()
    assert snapshots[-1].last_output == ("[REDACTED]" if enabled else "sk-testkey")


def make_hooks():
    return RuntimeHooks(
        AgentState("run", AgentPhase.INIT, 0, "bot"),
        RuntimeConfig(),
        None,
        AsyncMock(),
        AsyncMock(),
    )


async def test_checkpoint_session_limits_and_mutations():
    hooks = make_hooks()
    session = CheckpointSession(hooks)
    first: TResponseInputItem = {"role": "user", "content": "one"}
    last: TResponseInputItem = {"role": "user", "content": [{"type": "input_text", "text": "two"}]}
    await session.add_items([first, last])
    assert await session.get_items(0) == await session.get_items(-1) == []
    for limit in (None, 1, 10):
        items = await session.get_items(limit)
        assert items == ([last] if limit == 1 else [first, last])
        content = items[-1].get("content")
        assert isinstance(content, list)
        content.clear()
        assert hooks.state.messages == [first, last]
    assert await session.pop_item() == last
    assert await session.get_items() == [first]
    await session.clear_session()
    assert await session.get_items() == []
    assert await session.pop_item() is None
    snapshots = [call.args[0].messages for call in hooks.checkpoints.save.await_args_list]
    assert snapshots == [[first, last], [first], []]


@pytest.mark.parametrize("streamed", [False, True])
async def test_resume_keeps_history_with_session_input_callback(tmp_path, streamed):
    runtime = AgentRuntime(RuntimeConfig(tmp_path))
    first = await runtime.run(bot(), "original")
    before = await runtime.store.get_events(first.run_id)
    agent = bot("reply")

    def trim(history, new):
        history[0]["content"] = "modified"
        return history[-1:] + new

    config = RunConfig(session_input_callback=trim)
    if streamed:
        resumed = await runtime.run_streamed(
            agent, "next", first.run_id, on_event=AsyncMock(), run_config=config
        )
    else:
        resumed = await runtime.run(agent, "next", first.run_id, run_config=config)
    assert len(agent.model.last_turn_args["input"]) == 2
    assert resumed.messages[:2] == first.messages
    assert len(resumed.messages) == 4 and resumed.messages[2]["content"] == "next"
    saved = await runtime.checkpoint_store.load(first.run_id)
    assert saved and saved.messages == resumed.messages
    events = (await runtime.store.get_events(first.run_id))[len(before) :]
    assert events[0].event_type == EventType.RUN_STARTED and events[0].payload["resumed"]
    assert events[1].event_type == EventType.PHASE_CHANGED
    assert events[1].payload == {"old_phase": "terminated", "new_phase": "init"}


async def test_resume_keeps_tool_history_with_handoff_filter(tmp_path):
    runtime = AgentRuntime(RuntimeConfig(tmp_path))
    model = FakeModel(initial_output=[get_function_tool_call("lookup", "{}", "original")])
    original_target = bot()
    model.set_next_output([get_handoff_tool_call(original_target, args="{}")])
    first = await runtime.run(
        Agent(
            name="first",
            model=model,
            tools=[get_function_tool("lookup")],
            handoffs=[original_target],
        ),
        "original",
    )
    assert [item.get("type") for item in first.messages[1:]] == [
        "function_call",
        "function_call_output",
        "function_call",
        "function_call_output",
        "message",
    ]
    target = bot()
    transfer = FakeModel(initial_output=[get_handoff_tool_call(target, args="{}")])
    resumed = await runtime.run(
        Agent(name="first", model=transfer, handoffs=[target]),
        "transfer",
        first.run_id,
        run_config=RunConfig(handoff_input_filter=remove_all_tools),
    )
    assert not any("call_id" in item for item in target.model.last_turn_args["input"])
    assert resumed.messages[: len(first.messages)] == first.messages
    assert resumed.messages[len(first.messages)] == {"role": "user", "content": "transfer"}
    assert resumed.messages[-1]["type"] == "message"
    saved = await runtime.checkpoint_store.load(first.run_id)
    assert saved and saved.messages == resumed.messages


async def test_mismatched_checkpoint_id():
    store = AsyncMock()
    store.load.return_value = AgentState("other", AgentPhase.TERMINATED, 1, "test")
    runtime = AgentRuntime(RuntimeConfig(), checkpoint_store=store)
    with pytest.raises(ValueError, match="run_id"):
        await runtime.run(bot(), "hi", "run")
    store.save.assert_not_awaited()


async def test_sync_project_instructions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("local context")
    agent = bot().clone(instructions=lambda context, current: f"{current.name} {context.context}")
    runtime = AgentRuntime(RuntimeConfig(load_project_context=True))
    await runtime.run(agent, "hi", context="system")
    prompt = agent.model.last_turn_args["system_instructions"]
    assert prompt.startswith("test system") and "local context" in prompt


async def test_model_and_tool_event_fallbacks():
    hooks = make_hooks()
    context = SimpleNamespace(tool_arguments="{invalid")
    agent = Agent(name="agent", model=None)
    await hooks.on_llm_start(context, agent, None, [])
    agent.model = "test-model"
    await hooks.on_llm_start(context, agent, None, [])
    message = SimpleNamespace(
        type="message",
        content=[
            SimpleNamespace(type="output_text", text="answer "),
            SimpleNamespace(type="output_text"),
            SimpleNamespace(type="unknown"),
            ResponseOutputRefusal(type="refusal", refusal="refused"),
        ],
    )
    hosted = SimpleNamespace(type="web_search_call", id="hosted")
    response = SimpleNamespace(
        output=[message, SimpleNamespace(type="reasoning"), hosted], response_id="test", usage={}
    )
    await hooks.on_llm_end(context, agent, response)
    await hooks.on_tool_start(context, agent, get_function_tool("lookup"))
    events = [call.args[0] for call in hooks.events.append.await_args_list]
    assert [e.payload["model"] for e in events if e.event_type == EventType.LLM_CALLED] == [
        get_default_model(),
        "test-model",
    ]
    reply = next(e.payload for e in events if e.event_type == EventType.LLM_RESPONDED)
    assert reply["content"] == "answer refused"
    assert reply["tool_calls"][0]["call_id"] == "hosted"
    assert events[-1].payload["input"] == "{invalid"


@pytest.mark.parametrize("deadline", [None, 30])
@pytest.mark.parametrize("source", ["model", "tool"])
async def test_inner_timeout_preserves_message(tmp_path, deadline, source):
    @function_tool(failure_error_function=None)
    def slow() -> str:
        raise TimeoutError("custom")

    model = FakeModel(
        initial_output=TimeoutError("custom")
        if source == "model"
        else [get_function_tool_call("slow", "{}")]
    )
    runtime = AgentRuntime(RuntimeConfig(tmp_path, timeout_seconds=deadline))
    with pytest.raises(Exception, match="custom"):
        await runtime.run(Agent(name="test", model=model, tools=[slow]), "hi")
    assert runtime.state
    events = await runtime.store.get_events(runtime.state.run_id)
    failure = next(e for e in events if e.event_type == EventType.RUN_FAILED)
    assert failure.payload["timeout"] is False
    assert "custom" in failure.payload["error"]


async def test_delayed_parallel_tool_cannot_reopen_failure(tmp_path, monkeypatch):
    runtime = AgentRuntime(RuntimeConfig(tmp_path))
    delayed = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    start = RuntimeHooks.on_tool_start
    end = RuntimeHooks.on_tool_end

    async def defer_start(self, context, agent, tool):
        if tool.name == "sibling":
            delayed.set()
            await release.wait()
        await start(self, context, agent, tool)

    async def track_end(self, context, agent, tool, result):
        await end(self, context, agent, tool, result)
        finished.set()

    monkeypatch.setattr(RuntimeHooks, "on_tool_start", defer_start)
    monkeypatch.setattr(RuntimeHooks, "on_tool_end", track_end)

    @function_tool(failure_error_function=None)
    async def fail() -> str:
        await delayed.wait()
        raise RuntimeError("tool failed")

    model = FakeModel(
        initial_output=[
            get_function_tool_call("fail", "{}", "failed"),
            get_function_tool_call("sibling", "{}", "delayed"),
        ]
    )
    agent = Agent(name="test", model=model, tools=[fail, get_function_tool("sibling")])
    try:
        with pytest.raises(Exception, match="tool failed"):
            await asyncio.wait_for(runtime.run(agent, "hi"), 5)
        assert runtime.state and runtime.state.phase == AgentPhase.FAILED
        run_id = runtime.state.run_id
        events = await runtime.store.get_events(run_id)
        error = next(e for e in events if e.event_type == EventType.TOOL_ERROR)
        assert error.payload["tools"] == [{"tool": "fail", "tool_call_id": "failed"}]
        snapshot = await runtime.checkpoint_store.load(run_id)
        assert snapshot and snapshot.phase == AgentPhase.FAILED
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 5)
    assert runtime.state.phase == AgentPhase.FAILED
    assert await runtime.checkpoint_store.load(run_id) == snapshot
    assert await runtime.store.get_events(run_id) == events


@pytest.mark.parametrize("failed", [False, True])
async def test_terminal_callbacks_and_session_writes_are_noops(tmp_path, monkeypatch, failed):
    runtime = AgentRuntime(RuntimeConfig(tmp_path))
    spy = AsyncMock(wraps=Runner.run)
    monkeypatch.setattr(Runner, "run", spy)
    if failed:
        model = FakeModel(initial_output=RuntimeError("stopped"))
        with pytest.raises(RuntimeError, match="stopped"):
            await runtime.run(Agent(name="test", model=model), "hi")
    else:
        await runtime.run(bot(), "hi")
    assert spy.await_args and runtime.state
    hooks = spy.await_args.kwargs["hooks"]
    session = spy.await_args.kwargs["session"]
    run_id = runtime.state.run_id
    events = await runtime.store.get_events(run_id)
    snapshot = await runtime.checkpoint_store.load(run_id)
    before = runtime.state.to_dict()
    agent = Agent(name="late")
    tool = get_function_tool("late")
    await hooks.on_agent_start(None, agent)
    await hooks.on_llm_start(None, agent, None, [])
    await hooks.on_llm_end(None, agent, None)
    await hooks.on_tool_start(None, agent, tool)
    await hooks.on_tool_end(None, agent, tool, "late")
    await hooks.on_handoff(None, agent, bot())
    await hooks.on_agent_end(None, agent, "late")
    await session.add_items([{"role": "user", "content": "late"}])
    assert await session.pop_item() is None
    await session.clear_session()
    assert runtime.state.to_dict() == before
    assert await runtime.store.get_events(run_id) == events
    assert await runtime.checkpoint_store.load(run_id) == snapshot


@pytest.mark.parametrize("reason", ["error", "cancel", "timeout"])
async def test_stream_cleanup_precedes_mcp_exit_and_failure(tmp_path, monkeypatch, reason):
    order = []
    entered = asyncio.Event()

    async def worker(name):
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            order.append(name)
            if name == "guardrail":
                raise RuntimeError("late error")

    async def events():
        try:
            await asyncio.sleep(0)
            yield object()
        finally:
            order.append("closed")

    def stream(**kwargs):
        tasks = [asyncio.create_task(worker(name)) for name in ("runner", "guardrail", "output")]

        def cancel():
            for task in tasks:
                task.cancel()

        return SimpleNamespace(
            stream_events=events,
            cancel=cancel,
            _run_impl_task=tasks[0],
            _input_guardrails_task=tasks[1],
            _output_guardrails_task=tasks[2],
        )

    async def consume(event):
        entered.set()
        if reason == "error":
            raise ValueError("consumer")
        await asyncio.Event().wait()

    async def append(event):
        if event.event_type == EventType.RUN_FAILED:
            order.append("failure")

    manager = AsyncMock()
    manager.__aenter__.return_value = manager
    manager.active_servers = manager.failed_servers = []
    manager.errors = {}
    manager.__aexit__.side_effect = lambda *args: order.append("mcp")
    store = AsyncMock()
    store.append.side_effect = append
    runtime = AgentRuntime(
        RuntimeConfig(tmp_path, timeout_seconds=0.1 if reason == "timeout" else 5),
        event_store=store,
    )
    monkeypatch.setattr(runtime, "_build_mcp_manager", lambda: manager)
    monkeypatch.setattr(Runner, "run_streamed", stream)
    task = asyncio.create_task(runtime.run_streamed(bot(), "hi", on_event=consume))
    await asyncio.wait_for(entered.wait(), 5)
    if reason == "cancel":
        task.cancel()
    errors = {
        "error": ValueError,
        "cancel": asyncio.CancelledError,
        "timeout": asyncio.TimeoutError,
    }
    with pytest.raises(errors[reason]):
        await task
    assert sorted(order[:-2]) == ["closed", "guardrail", "output", "runner"]
    assert order[-2:] == ["mcp", "failure"]
    assert runtime.state and runtime.state.phase == AgentPhase.FAILED


@pytest.mark.parametrize("stalled", [True, False])
async def test_failure_cleanup_bounds_wait_for_sibling_hook(monkeypatch, stalled):
    hooks = make_hooks()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def append(event):
        if event.event_type == EventType.TOOL_CALLED:
            entered.set()
            await release.wait()

    hooks.events.append.side_effect = append
    monkeypatch.setattr(engine, "_CLEANUP_TIMEOUT", 0.1)
    context = SimpleNamespace(tool_call_id="slow")
    sibling = asyncio.create_task(hooks.on_tool_start(context, bot(), get_function_tool("lookup")))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert hooks._tool_lock.locked()
        failure = asyncio.create_task(engine._record_failure(hooks, RuntimeError("failed")))
        await asyncio.sleep(0)
        assert hooks._closed
        if not stalled:
            release.set()
        await asyncio.wait_for(failure, 0.5)
        assert hooks.state.phase == AgentPhase.FAILED
        assert sibling.done() is not stalled
        events = [call.args[0] for call in hooks.events.append.await_args_list]
        error = next(e for e in events if e.event_type == EventType.TOOL_ERROR)
        assert error.payload["tools"] == [{"tool": "lookup", "tool_call_id": "slow"}]
        assert hooks.checkpoints.save.await_args.args[0].phase == AgentPhase.FAILED
    finally:
        release.set()
        await sibling


@pytest.mark.parametrize("cancel", [False, True])
async def test_failure_cleanup_drains_late_error(monkeypatch, cancel):
    hooks = make_hooks()
    entered = asyncio.Event()
    finished = asyncio.Event()

    async def blocked(event):
        entered.set()
        await asyncio.Event().wait()

    async def save(snapshot):
        await asyncio.sleep(0)
        finished.set()
        raise OSError("late save failure")

    hooks.events.append.side_effect = blocked
    hooks.checkpoints.save.side_effect = save
    monkeypatch.setattr(engine, "_CLEANUP_TIMEOUT", 5 if cancel else 0.02)
    task = asyncio.create_task(engine._record_failure(hooks, RuntimeError("original")))
    await asyncio.wait_for(entered.wait(), 5)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task
    assert finished.is_set()
    assert hooks.state.phase == AgentPhase.FAILED


async def test_stream_cleanup_wait_is_bounded(monkeypatch):
    release = asyncio.Event()
    closing = asyncio.Event()

    async def worker():
        try:
            await asyncio.Event().wait()
        finally:
            await release.wait()

    background = asyncio.create_task(worker())

    async def events():
        try:
            yield object()
        finally:
            closing.set()
            await background

    stream = SimpleNamespace(
        stream_events=events, cancel=background.cancel, _run_impl_task=background
    )
    monkeypatch.setattr(Runner, "run_streamed", lambda **kwargs: stream)
    monkeypatch.setattr(engine, "_CLEANUP_TIMEOUT", 0.02)
    runtime = AgentRuntime(RuntimeConfig(enable_persistence=False))
    callback = AsyncMock(side_effect=ValueError("consumer"))
    try:
        with pytest.raises(ValueError, match="consumer"):
            await asyncio.wait_for(runtime.run_streamed(bot(), "hi", on_event=callback), 5)
        assert closing.is_set() and not background.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await background
