"""Local LLM mode with Ollama (added 2026-12-30).

A local LLM runs on your own computer instead of a cloud API:
no API key, no per-token cost, and your data stays on your machine.
Ollama is the popular beginner tool for this. It serves models on
http://localhost:11434, so this file just talks to that local server
with plain Python (urllib) - no extra packages needed.

Setup (one time, on your laptop):
    1. Install Ollama from https://ollama.com
    2. ollama pull llama3.2
    3. ollama serve        (often starts automatically)

Then in this chatbot:
    ollama status                  -> is Ollama running? which models?
    ask local llm: What is RAG?    -> answer from your local model
    local llm help                 -> this guide

If Ollama is not running, the chatbot says so clearly and keeps
working with its built-in knowledge base - nothing breaks.
Set OLLAMA_MODEL to use a different model, e.g. OLLAMA_MODEL=qwen3.
"""

import json
import os
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

HELP = (
    "Local LLM mode (Ollama): run an AI model on your own laptop - "
    "no API key, no cost, data stays private.\n"
    "1. Install Ollama from https://ollama.com\n"
    "2. Run: ollama pull llama3.2\n"
    "3. Run: ollama serve\n"
    "Then try: 'ollama status' or 'ask local llm: What is RAG?'"
)

NOT_RUNNING = (
    "Ollama is not running on this computer yet, so I cannot ask a "
    "local LLM. Install it from https://ollama.com, run "
    "'ollama pull llama3.2', then 'ollama serve' and try again. "
    "Until then, ask me normally - my built-in knowledge still works."
)


def _get(path, timeout=3):
    with urllib.request.urlopen(OLLAMA_URL + path, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_status():
    """Return a friendly status line, whether Ollama runs or not."""
    try:
        data = _get("/api/tags")
    except (urllib.error.URLError, OSError, ValueError):
        return NOT_RUNNING
    models = [m.get("name", "?") for m in data.get("models", [])]
    if not models:
        return ("Ollama is running, but no model is downloaded yet. "
                "Run: ollama pull llama3.2")
    return (f"Ollama is running. Models on this computer: "
            f"{', '.join(models)}. I will use '{OLLAMA_MODEL}' - "
            f"try: ask local llm: What is RAG?")


def ask_local_llm(question, timeout=120):
    """Ask the local model. Returns its answer, or a clear fallback."""
    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system",
             "content": "You are a friendly GenAI tutor. Answer in "
                        "simple English, in 3-4 short sentences."},
            {"role": "user", "content": question},
        ],
    }).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL + "/api/chat", data=payload,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return (f"Ollama is running, but model '{OLLAMA_MODEL}' is "
                    f"not downloaded. Run: ollama pull {OLLAMA_MODEL}")
        return f"Local LLM error ({error.code}). Is Ollama healthy? Try: ollama status"
    except (urllib.error.URLError, OSError, ValueError):
        return NOT_RUNNING
    answer = (data.get("message") or {}).get("content", "").strip()
    if not answer:
        return "The local LLM replied with an empty answer. Try again."
    return f"Local LLM ({OLLAMA_MODEL}): {answer}"


def try_local_llm(message):
    """Handle local-LLM commands; return None for normal questions."""
    text = message.strip()
    lower = text.lower()
    if lower in {"local llm help", "ollama help", "local llm", "ollama"}:
        return HELP
    if lower in {"ollama status", "local llm status", "is ollama running"}:
        return ollama_status()
    for prefix in ("ask local llm:", "ask ollama:", "ollama:", "local llm:"):
        if lower.startswith(prefix):
            question = text[len(prefix):].strip()
            if not question:
                return "Ask me something, like: ask local llm: What is RAG?"
            return ask_local_llm(question)
    return None
