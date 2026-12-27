from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, cast

from agents import Agent, RunConfig, get_current_span, get_current_trace
from agents.items import ModelResponse, TResponseInputItem
from agents.lifecycle import RunHooks
from agents.models.default_models import get_default_model
from agents.run_context import RunContextWrapper
from agents.tool import Tool

from .config import RuntimeConfig
from .events import Event, EventType
from .redaction import json_safe, redact_record
from .state import AgentPhase, AgentState
from .stores import CheckpointStore, EventStore

logger = logging.getLogger(__name__)


class RuntimeHooks(RunHooks[Any]):
    """Track one invocation, including concurrent tool callbacks."""

    def __init__(
        self,
        state: AgentState,
        config: RuntimeConfig,
        run_config: RunConfig | None,
        events: EventStore,
        checkpoints: CheckpointStore,
    ) -> None:
        self.state = state
        self.config = config
        self.run_config = run_config
        self.events = events
        self.checkpoints = checkpoints
        self.active_tools: dict[int, dict[str, Any]] = {}
        self._tool_lock = asyncio.Lock()
        self._closed = False
        self.trace_id: str | None = None

    async def close(
        self, *, completed: bool = False, timeout: float | None = None
    ) -> list[dict[str, Any]]:
        """Reject new callbacks and snapshot active tools even if a store stalls on failure."""
        self._closed = True
        if completed:
            async with self._tool_lock:
                await self.transition(AgentPhase.TERMINATED)
        elif self._tool_lock.locked():
            try:
                await asyncio.wait_for(self._tool_lock.acquire(), timeout=timeout)
            except asyncio.TimeoutError:
                # Tool callbacks update active_tools before their first store await.
                pass
            else:
                self._tool_lock.release()
        return list(self.active_tools.values())

    async def emit(self, kind: EventType, **payload: Any) -> None:
        state = self.state
        if self.config.verbose:
            logger.info("Run %s %s (%s)", state.run_id, kind.value, state.phase.value)
        if not self.config.enable_persistence:
            return
        trace = get_current_trace()
        if trace:
            self.trace_id = trace.trace_id
        span = get_current_span()
        event = Event.create(
            state.run_id,
            kind,
            state.phase,
            state.current_agent_name,
            payload,
            trace_id=self.trace_id,
            span_id=span.span_id if span else None,
        )
        if self.config.redact_secrets:
            event = Event.from_dict(redact_record(event.to_dict()))
        await self.events.append(event)

    async def transition(self, phase: AgentPhase) -> None:
        old = self.state.phase
        if old != phase:
            self.state.phase = phase
            self.state.touch()
            await self.emit(EventType.PHASE_CHANGED, old_phase=old.value, new_phase=phase.value)

    async def save(self) -> None:
        state = self.state
        state.touch()
        if not self.config.enable_persistence:
            return
        checkpoint_id = uuid.uuid4().hex
        data = state.to_dict()
        data["last_checkpoint_id"] = checkpoint_id
        snapshot = AgentState.from_dict(redact_record(data) if self.config.redact_secrets else data)
        await self.checkpoints.save(snapshot)
        state.last_checkpoint_id = checkpoint_id
        await self.emit(EventType.CHECKPOINT_SAVED, checkpoint_id=checkpoint_id)

    async def on_agent_start(self, context: Any, agent: Agent[Any]) -> None:
        async with self._tool_lock:
            if self._closed:
                return
            self.state.current_agent_name = agent.name
            await self.transition(AgentPhase.PLANNING)

    async def on_llm_start(
        self,
        context: RunContextWrapper[Any],
        agent: Agent[Any],
        system_prompt: str | None,
        input_items: list[TResponseInputItem],
    ) -> None:
        async with self._tool_lock:
            if self._closed:
                return
            self.state.turn_index += 1
            self.state.touch()
            await self.transition(AgentPhase.PLANNING)
            model = (self.run_config.model if self.run_config else None) or agent.model
            if model is None:
                model = get_default_model()
            elif not isinstance(model, str):
                model = getattr(model, "model", None) or type(model).__name__
            await self.emit(
                EventType.LLM_CALLED,
                model=model,
                input_count=len(input_items),
                turn=self.state.turn_index,
            )

    async def on_llm_end(
        self, context: RunContextWrapper[Any], agent: Agent[Any], response: ModelResponse
    ) -> None:
        async with self._tool_lock:
            if self._closed:
                return
            parts = []
            calls = []
            for item in response.output:
                if item.type == "message":
                    for part in item.content:
                        field = "text" if part.type == "output_text" else "refusal"
                        text = getattr(part, field, None)
                        if isinstance(text, str):
                            parts.append(text)
                elif item.type.endswith("_call"):
                    calls.append(
                        {
                            "type": item.type,
                            "name": getattr(item, "name", item.type),
                            "call_id": getattr(item, "call_id", None) or getattr(item, "id", None),
                        }
                    )
            await self.emit(
                EventType.LLM_RESPONDED,
                content="".join(parts),
                tool_calls=calls,
                response_id=response.response_id,
                usage=response.usage,
            )
            await self.save()

    async def on_tool_start(
        self, context: RunContextWrapper[Any], agent: Agent[Any], tool: Tool
    ) -> None:
        async with self._tool_lock:
            if self._closed:
                return
            arguments = getattr(context, "tool_arguments", "{}")
            try:
                arguments = json.loads(arguments)
            except (ValueError, TypeError, RecursionError):
                pass
            details = {"tool": tool.name, "tool_call_id": getattr(context, "tool_call_id", None)}
            self.active_tools[id(context)] = details
            await self.transition(AgentPhase.EXECUTING)
            await self.emit(EventType.TOOL_CALLED, input=arguments, **details)

    async def on_tool_end(
        self, context: RunContextWrapper[Any], agent: Agent[Any], tool: Tool, result: Any
    ) -> None:
        async with self._tool_lock:
            if self._closed:
                return
            details = self.active_tools.pop(id(context), {"tool": tool.name})
            if not self.active_tools:
                await self.transition(AgentPhase.OBSERVING)
            await self.emit(EventType.TOOL_RESULT, output=result, **details)
            await self.save()

    async def on_handoff(
        self, context: RunContextWrapper[Any], from_agent: Agent[Any], to_agent: Agent[Any]
    ) -> None:
        async with self._tool_lock:
            if self._closed:
                return
            await self.transition(AgentPhase.HANDOFF)
            self.state.current_agent_name = to_agent.name
            await self.emit(EventType.HANDOFF, from_agent=from_agent.name, to_agent=to_agent.name)
            await self.save()

    async def on_agent_end(self, context: Any, agent: Agent[Any], output: Any) -> None:
        async with self._tool_lock:
            if self._closed:
                return
            await self.emit(EventType.LOG_MESSAGE, action="agent_end", agent=agent.name)


class CheckpointSession:
    """Let Runner commit complete turns, including paired tool calls and outputs."""

    def __init__(self, hooks: RuntimeHooks) -> None:
        self.hooks = hooks
        self.session_id = hooks.state.run_id

    async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
        messages = self.hooks.state.messages
        if limit is None:
            return cast(list[TResponseInputItem], json_safe(messages))
        if limit <= 0:
            return []
        return cast(list[TResponseInputItem], json_safe(messages[-limit:]))

    async def add_items(self, items: list[TResponseInputItem]) -> None:
        async with self.hooks._tool_lock:
            if self.hooks._closed:
                return
            self.hooks.state.messages.extend(json_safe(items))
            await self.hooks.save()

    async def pop_item(self) -> TResponseInputItem | None:
        async with self.hooks._tool_lock:
            if self.hooks._closed:
                return None
            if not self.hooks.state.messages:
                return None
            item = self.hooks.state.messages.pop()
            await self.hooks.save()
            return cast(TResponseInputItem, item)

    async def clear_session(self) -> None:
        async with self.hooks._tool_lock:
            if self.hooks._closed:
                return
            self.hooks.state.messages.clear()
            await self.hooks.save()
