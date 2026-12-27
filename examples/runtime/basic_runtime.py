"""Run two turns with OPENAI_API_KEY configured in the environment."""

from __future__ import annotations

import asyncio

from agents import Agent, function_tool
from agents.runtime import AgentRuntime, RuntimeConfig


@function_tool
def get_weather(city: str) -> str:
    """Return example weather for a city."""
    return f"Weather in {city} is sunny, 25°C."


async def main() -> None:
    config = RuntimeConfig(persistence_dir=".runtime_test", max_turns=3)
    agent = Agent(name="weather_bot", instructions="Use the weather tool.", tools=[get_weather])
    first = await AgentRuntime(config).run(agent, "What is the weather in Tokyo?")
    print(first.last_output)
    print(f"Checkpoint: {config.get_run_dir(first.run_id) / 'state.json'}")

    # A new runtime can continue the conversation using only the saved ID.
    second = await AgentRuntime(config).run(agent, "And Osaka?", resume_from=first.run_id)
    print(second.last_output)
    print(f"Model turns: {second.turn_index}")


if __name__ == "__main__":
    asyncio.run(main())
