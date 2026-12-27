"""Interactive runtime demo with optional Rich output and local Chat Completions support."""

from __future__ import annotations

import asyncio
import os
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from openai import AsyncOpenAI

from agents import Agent, OpenAIChatCompletionsModel, RunConfig, function_tool
from agents.runtime import AgentRuntime, RuntimeConfig, validate_run_id
from agents.runtime.redaction import redact

try:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
except ImportError:
    console: Console | None = None
else:
    console = Console()

LAST_RUN_FILE = Path(".last_run_id")


@function_tool
def get_current_time() -> str:
    """Get the local time."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def last_run_id() -> str | None:
    try:
        if LAST_RUN_FILE.is_symlink() or not LAST_RUN_FILE.is_file():
            return None
        with LAST_RUN_FILE.open(encoding="utf-8") as file:
            return validate_run_id(file.read(130).strip())
    except (OSError, ValueError):
        return None


async def main() -> None:
    base_url = os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key and not base_url:
        print("Set OPENAI_API_KEY or configure OPENAI_BASE_URL and MODEL for a local server.")
        return

    model_name = os.getenv("MODEL", "gpt-4o")
    config = RuntimeConfig(persistence_dir=".runtime_repl_data", strict_resume=False)
    runtime = AgentRuntime(config)
    current_id = last_run_id()
    print(f"Model: {model_name} | Logs: {config.runs_dir} | Type 'exit' to quit.")
    if current_id:
        print(f"Resuming {current_id}")

    client = AsyncOpenAI(api_key=api_key or "ollama", base_url=base_url) if base_url else None
    try:
        agent = Agent(
            name="demo_bot",
            model=OpenAIChatCompletionsModel(model_name, client) if client else model_name,
            instructions="You are a helpful AI assistant. Be concise.",
            tools=[get_current_time],
        )
        run_config = RunConfig(tracing_disabled=bool(base_url))
        while True:
            try:
                message = (await asyncio.to_thread(input, "\n> ")).strip()
            except EOFError:
                return
            if message.lower() in ("exit", "quit"):
                return
            if not message:
                continue
            try:
                with console.status("Processing...") if console is not None else nullcontext():
                    state = await runtime.run(
                        agent, message, resume_from=current_id, run_config=run_config
                    )
            except Exception as exc:
                print(f"Runtime error: {redact(str(exc))}")
                continue

            output = state.last_output or "(No output returned)"
            if console is not None:
                console.print(Panel(Markdown(output), title="Agent", border_style="green"))
            else:
                print(f"Agent: {output}")
            current_id = state.run_id
            try:
                if not LAST_RUN_FILE.is_symlink():
                    LAST_RUN_FILE.write_text(current_id, encoding="utf-8")
            except OSError:
                print(f"Could not remember run ID {current_id}.")

    finally:
        if client is not None:
            await client.close()


def main_cli() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting...")


if __name__ == "__main__":
    main_cli()
