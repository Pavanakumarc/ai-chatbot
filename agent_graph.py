"""LangGraph-style agent graph (added 2026-12-31).

LangGraph (from the LangChain team) is a trending framework for
building AI agents as a graph:

- State  = a shared notebook every step can read and update
- Nodes  = steps that do work (plan, act, check)
- Edges  = arrows deciding which step runs next; a conditional
           edge can loop back, so the agent can retry / self-correct

This is a beginner, pure-Python version of that idea (no API key,
no extra packages) so the concept is easy to see and explain.
Real LangGraph does the same thing with checkpoints, human approval
pauses, and an LLM inside the nodes.

Try:
    agent graph: What is RAG?
    run agent: calculate 25 * 4 + 10
    langgraph help
"""

HELP = (
    "LangGraph builds agents as a graph: State (shared notebook) + "
    "Nodes (steps) + Edges (arrows, some conditional so it can loop). "
    "This chatbot has a mini version: plan -> act -> check, and if the "
    "check fails it loops back once with a simpler question. "
    "Try: agent graph: What is RAG?"
)

PREFIXES = ("agent graph:", "run agent:", "langgraph:")


def _plan_node(state):
    """Node 1: decide what kind of task this is."""
    q = state["question"].lower()
    if any(w in q for w in ("calculate", "time", "count words")):
        intent = "tool"
    elif any(w in q for w in ("remember", "my name")):
        intent = "memory"
    else:
        intent = "knowledge"
    state["intent"] = intent
    state["trace"].append(f"plan: intent = {intent}")
    return state


def _act_node(state, answer_fn):
    """Node 2: do the work (ask the chatbot brain)."""
    state["answer"] = answer_fn(state["question"])
    state["trace"].append("act: got an answer from the chatbot brain")
    return state


def _check_node(state):
    """Node 3: quality check. Conditional edge decides the next step."""
    ok = bool(state.get("answer")) and "I don't know" not in state["answer"]
    state["ok"] = ok
    state["trace"].append("check: answer looks good" if ok
                           else "check: answer weak, will retry simpler")
    return state


def run_agent_graph(question, answer_fn, max_loops=2):
    """Run plan -> act -> check, looping back if the check fails."""
    state = {"question": question.strip(), "trace": [], "loops": 0}
    while True:
        state = _plan_node(state)
        state = _act_node(state, answer_fn)
        state = _check_node(state)
        # Conditional edge: done, or loop back to plan with a simpler try.
        if state["ok"] or state["loops"] >= max_loops - 1:
            break
        state["loops"] += 1
        state["question"] = "What is GenAI?"  # safe fallback question
        state["trace"].append("edge: loop back to plan (retry)")
    trace = " -> ".join(state["trace"])
    return f"{state['answer']}\n\n[agent graph: {trace}]"


def try_agent_graph(message, answer_fn):
    """Return a reply if this message asks for the agent graph, else None."""
    text = message.strip().lower()
    if text in ("langgraph help", "agent graph help"):
        return HELP
    for prefix in PREFIXES:
        if text.startswith(prefix):
            question = message.strip()[len(prefix):].strip()
            if not question:
                return "Give me a question, like: agent graph: What is RAG?"
            return run_agent_graph(question, answer_fn)
    return None
