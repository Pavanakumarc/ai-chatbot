# AI Chatbot 🤖

A beginner-friendly AI chatbot built by **pavan** while learning Generative AI.

It answers questions about GenAI, Machine Learning, LLMs, RAG, AI agents,
classification vs regression, overfitting, and prompt engineering.

## How it works

This project uses the same core idea as **RAG (Retrieval-Augmented Generation)**:

1. A small knowledge base holds short facts.
2. Your question is matched against the facts using TF-IDF scoring.
3. The most relevant fact is retrieved and returned as the answer.

No API key and no paid service are needed — it runs with plain Python.

## Run it

Web version:

```bash
python3 app.py
# open http://localhost:8000
```

Terminal version:

```bash
python3 chatbot.py
```

## Example questions

- What is GenAI?
- What is RAG?
- Classification vs regression?
- What is an AI agent?
- How do I get a free GenAI certificate?

## Agent tools (added 2026-12-26)

Tool-calling is a trending GenAI pattern, so the chatbot can now use tools:

- `calculate 25 * 4 + 10` → calculator tool
- `what time is it` → clock tool
- `count words in: I love Generative AI` → word counter tool

## Agent memory (added 2026-12-27)

Agent memory is a trending GenAI idea: LLMs forget everything between
calls, so agents add memory. This chatbot now has both kinds, like
LangGraph agents do:

- **Short-term memory** — chat history of this conversation
- **Long-term memory** — facts about you, saved in `memory.json`

Try it:

- `remember my name is pavan` → saves a fact
- `remember I work at Amazon` → saves a note
- `what do you remember about me?` → shows saved facts
- `what is my name?` → recalls from memory
- `show history` → recent chat history
- `clear memory` → forgets everything

## Chat with your own text — mini RAG (added 2026-12-28)

"Chat with your PDFs/documents" is a trending GenAI project, and RAG is
one of the most-asked GenAI skills in interviews. This chatbot now does
a beginner version with your own text (`rag.py`):

1. Teach it text or load a file — the text is split into small chunks.
2. Ask a question — the most relevant chunk is retrieved with TF-IDF
   scoring (real RAG systems use embeddings for this step).
3. The answer comes from your text, and the source is named.

Try it:

- `load file sample_notes.txt` → learn from the sample file
- `Where does Pavan work in Bengaluru?` → answer from your text
- `learn: The capital of Karnataka is Bengaluru.` → teach any text
- `show docs` → what the bot has learned
- `forget docs` → clear learned text

Questions that don't match your text still use the built-in knowledge
base, so nothing old breaks.

## Voice mode — talk to the chatbot (added 2026-12-29)

Voice agents are a top trending GenAI idea: you talk, the AI talks back.
Big apps chain three steps — speech-to-text (STT) → chatbot brain →
text-to-speech (TTS). This chatbot now does the same beginner pipeline
in the web version, using your browser's free built-in speech tools
(no API key):

1. Run `python3 app.py` and open http://localhost:8000 (Chrome works best).
2. Tap **🎤** and speak your question — it becomes text and is sent.
3. Tap **🔊** to turn voice replies on — answers are spoken aloud.

In the terminal version, type `voice help` to learn how it works, or
`speak: Hello pavan` to see text cleaned for speaking. Ask
`What is a voice agent?` for the concept.

## Local LLM with Ollama (added 2026-12-30)

Running LLMs locally is a top trending GenAI idea: the model runs on
your own laptop — no API key, no per-token cost, and your data stays
private. **Ollama** is the popular beginner tool for this. This
chatbot can now ask your local model (`local_llm.py`, plain Python,
no extra packages):

1. Install Ollama from https://ollama.com
2. `ollama pull llama3.2` (download a small model)
3. `ollama serve` (starts the local server, often automatic)

Try it:

- `ollama status` → is Ollama running? which models do you have?
- `ask local llm: What is RAG?` → answer from your local model
- `local llm help` → setup guide
- `What is a local LLM?` → the concept, in simple English

If Ollama is not running, the chatbot says so clearly and keeps
working with its built-in knowledge — nothing breaks. Use another
model with `OLLAMA_MODEL=qwen3 python3 chatbot.py`.

## LangGraph-style agent graph (added 2026-12-31)

**LangGraph** (from the LangChain team) is a trending framework for
building AI agents as a graph, used for production agents that need
control, memory and retry logic. Three ideas explain it:

- **State** — a shared notebook every step reads and updates
- **Nodes** — steps that do work
- **Edges** — arrows deciding the next step; conditional edges can
  loop back, so the agent can retry and self-correct

This chatbot now has a beginner mini version in pure Python
(`agent_graph.py`, no API key): **plan -> act -> check**, and if the
check fails, it loops back once with a simpler question. The steps
are shown after the answer, like a trace.

Try it:

- `agent graph: What is RAG?` -> plan/act/check trace + answer
- `run agent: calculate 25 * 4 + 10` -> tool intent, answer 110
- `langgraph help` -> the concept in simple English
- `What is LangGraph?` -> the concept, in simple English


## Structured output — JSON answers (added 2027-01-01)

**Structured output** is a trending GenAI pattern: instead of free
text, the model must reply in a fixed JSON shape called a **schema**,
so your code can parse it safely without guessing. OpenAI, Anthropic
(Claude) and Google (Gemini) all ship schema-constrained output.
Remember: JSON mode only guarantees *valid JSON*; structured output
also guarantees it *matches your schema* — required fields present,
right types, no extra fields.

This chatbot now has a beginner pure-Python version
(`structured_output.py`, no API key): answers are wrapped in a schema
and validated, sentences are extracted into JSON fields (unknown
fields stay `null`, like real strict schemas), and pasted JSON can be
checked against a demo schema.

Try it:

- `json answer: What is RAG?` -> validated JSON answer
- `extract json: My name is pavan and I work at Amazon in Bengaluru`
- `validate json: {"name": "pavan", "topic": "RAG", "score": 9}`
- `structured help` -> the concept in simple English
- `What is structured output?` -> the concept, in simple English

## LLM evaluation — evals (added 2027-01-02)

**Evals** are unit tests for AI, and a top trending GenAI skill:
how do you know a change made the chatbot better, not worse?

1. **Golden dataset** — fixed questions with expected answers/keywords.
2. **Scoring** — code checks first (keywords, exact match, JSON schema);
   **LLM-as-judge** (another model grades with a rubric) for open-ended quality.
3. **Regression gate** — run evals after every prompt/model/RAG change
   and compare the score; ship only if it does not drop.

Tools: LangSmith, Langfuse. This chatbot now has a beginner pure-Python
version (`evaluation.py`, no API key) with an 8-question golden dataset.

Try it:

- `run evals` -> PASS/FAIL per question + score (currently 8/8, 100%)
- `golden dataset` -> the fixed test questions
- `eval help` -> the concept in simple English
- `What is LLM evaluation?` -> the concept, in simple English

## Daily trending upgrade

Every day, one trending GenAI tool/idea is researched and added to this
repo in a small, tested step.

## Next steps

- [x] Chat with your own text (mini RAG, added 2026-12-28)
- [ ] Chat with your own PDF (full RAG with embeddings)
- [x] Connect a local LLM with Ollama (added 2026-12-30)
- [ ] Connect a real LLM API (Gemini / OpenAI)
- [x] Add voice input and output (voice mode, added 2026-12-29)
- [ ] Deploy online

## Tech

Python 3 · TF-IDF retrieval · HTML/CSS/JavaScript
