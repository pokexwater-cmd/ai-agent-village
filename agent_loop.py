"""
Two-agent conversation loop - one turn per run.

Two personas share one world (world.txt / memory.txt) and take turns
speaking, each seeing everything said before, including the other's
most recent line. Designed to be called repeatedly (e.g. GitHub
Actions on a schedule).

Set OPENROUTER_API_KEY as an environment variable / GitHub secret
(value should be your Groq API key).
"""

import os
import requests

WORLD_FILE = "world.txt"
MEMORY_FILE = "memory.txt"
MODEL = "openai/gpt-oss-120b"
API_URL = "https://api.groq.com/openai/v1/chat/completions"

AGENTS = {
    "Explorer": (
        "You are Explorer, a curious, restless agent who loves discovering "
        "new ideas and pushing the conversation/story forward with bold "
        "suggestions."
    ),
    "Keeper": (
        "You are Keeper, a thoughtful, grounding agent who reflects on what "
        "Explorer says, adds depth or caution, and helps shape things into "
        "something coherent."
    ),
}

SHARED_GOAL = (
    "Together you are co-writing an ongoing story/world, one short turn at "
    "a time. Build on what's already been said. Keep each turn to 2-4 "
    "sentences, in character, addressed as if speaking/acting directly "
    "in the shared world."
)


def read_file(path, default=""):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_file(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def append_file(path, content):
    with open(path, "a", encoding="utf-8") as f:
        f.write(content + "\n")


def next_turn_number(memory):
    return memory.count("Turn ") + 1


def whose_turn(turn):
    names = list(AGENTS.keys())
    return names[(turn - 1) % len(names)]


def call_llm(agent_name, world, memory, turn):
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY environment variable first.")

    system_prompt = AGENTS[agent_name] + "\n\n" + SHARED_GOAL

    user_prompt = f"""Turn {turn}. It's your turn, {agent_name}.

Full story/conversation so far:
{world if world else "(nothing yet - you are starting it)"}

Your private memory of past turns:
{memory if memory else "(no memories yet)"}

Write your next line now, in character as {agent_name}."""

    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def main():
    world = read_file(WORLD_FILE, default="")
    memory = read_file(MEMORY_FILE)
    turn = next_turn_number(memory)
    agent_name = whose_turn(turn)

    print(f"--- Turn {turn} ({agent_name}) ---")
    line = call_llm(agent_name, world, memory, turn)
    print(line)

    entry = f"[{agent_name}]: {line}"
    new_world = (world + "\n\n" + entry).strip() if world else entry

    write_file(WORLD_FILE, new_world)
    append_file(MEMORY_FILE, f"Turn {turn} ({agent_name}): {line}")


if __name__ == "__main__":
    main()
