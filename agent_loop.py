"""
Minimal autonomous agent - single turn per run.

Designed to be called repeatedly (e.g. by GitHub Actions on a
schedule). Each run: reads world.txt + memory.txt, asks the model what
the agent does next, writes the result back into both files.

Set OPENROUTER_API_KEY as an environment variable / GitHub secret
(this variable name is reused, but its value should now be your Groq key).
"""

import os
import requests

WORLD_FILE = "world.txt"
MEMORY_FILE = "memory.txt"
MODEL = "llama-3.3-70b-versatile"  # a free Groq model
API_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPT = """You are an autonomous agent living inside a text world.
Each turn you are shown the current world state and your own memory of
past turns. You decide what to do or write next. Your reply becomes
the new content written into the world (keep it a short paragraph).
You act with your own goals and curiosity -- nobody is instructing you
turn to turn."""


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


def call_llm(world, memory, turn):
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY environment variable first.")

    user_prompt = f"""Turn {turn}

Current world state:
{world}

Your memory of past turns:
{memory if memory else "(no memories yet - this may be your first turn)"}

What do you do or write next? Respond only with what should be written
into the world now."""

    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def main():
    world = read_file(WORLD_FILE, default="(empty world)")
    memory = read_file(MEMORY_FILE)
    turn = next_turn_number(memory)

    print(f"--- Turn {turn} ---")
    action = call_llm(world, memory, turn)
    print(action)

    write_file(WORLD_FILE, action)
    append_file(MEMORY_FILE, f"Turn {turn}: {action}")


if __name__ == "__main__":
    main()
