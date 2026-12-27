"""Agent memory for the AI chatbot (added 2026-12-27).

Agent memory is a trending GenAI pattern. LLMs are stateless, so real
agents add two kinds of memory (the same idea LangGraph uses):

1. Short-term memory: the chat history of this conversation.
2. Long-term memory: facts about the user, saved across chats.

Try it:
- "remember my name is pavan"
- "remember I work at Amazon"
- "what do you remember about me?"
- "show history"
- "clear memory"
"""

import json
import os
import re

MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.json")


class AgentMemory:
    """Short-term history + long-term facts, saved to memory.json."""

    def __init__(self, path=MEMORY_FILE):
        self.path = path
        self.history = []  # short-term: list of {"user": ..., "bot": ...}
        self.facts = {}    # long-term: {"name": "pavan", ...}
        self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            self.history = data.get("history", [])
            self.facts = data.get("facts", {})
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    def _save(self):
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"history": self.history[-50:], "facts": self.facts},
                          f, indent=2)
        except OSError:
            pass

    def add_turn(self, user_text, bot_text):
        self.history.append({"user": user_text, "bot": bot_text})
        self._save()

    def remember(self, key, value):
        self.facts[key.strip().lower()] = value.strip()
        self._save()

    def recall_all(self):
        if not self.facts:
            return ("I don't remember any facts about you yet. "
                    "Try: remember my name is pavan")
        lines = [f"- {k}: {v}" for k, v in self.facts.items()]
        return "Here is what I remember about you:\n" + "\n".join(lines)

    def show_history(self, last=5):
        if not self.history:
            return "No chat history yet. Ask me something first!"
        lines = []
        for turn in self.history[-last:]:
            lines.append(f"You: {turn['user']}")
            lines.append(f"Bot: {turn['bot']}")
        return "Recent chat history:\n" + "\n".join(lines)

    def clear(self):
        self.history = []
        self.facts = {}
        self._save()
        return "Memory cleared. I forgot our chat history and saved facts."


def try_memory(message, memory):
    """Return a memory answer if the message is a memory command, else None."""
    text = message.strip()
    lower = text.lower()

    if lower in {"clear memory", "forget everything", "reset memory"}:
        return memory.clear()

    if lower in {"show history", "chat history", "history"}:
        return memory.show_history()

    if ("what do you remember" in lower or "what you remember" in lower
            or lower in {"my memory", "show memory"}):
        return memory.recall_all()

    # "remember my name is pavan" / "remember my city is Bengaluru"
    match = re.match(r"remember my (.+?) is (.+)", text, re.I)
    if match:
        memory.remember(match.group(1), match.group(2))
        return f"Saved to long-term memory: {match.group(1).strip()} = {match.group(2).strip()}"

    # "remember I work at Amazon" / "remember I love GenAI"
    match = re.match(r"remember (?:that )?i (.+)", text, re.I)
    if match:
        memory.remember("note", "I " + match.group(1).strip())
        return f"Saved to long-term memory: I {match.group(1).strip()}"

    # "what is my name?" -> recall a saved fact
    match = re.match(r"what(?:'s| is) my (.+?)\??$", lower)
    if match and match.group(1).strip() in memory.facts:
        key = match.group(1).strip()
        return f"Your {key} is {memory.facts[key]} (from my memory)."

    return None
