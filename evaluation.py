"""LLM evaluation (evals) - added 2027-01-02.

Evals are unit tests for AI: a fixed set of questions (a "golden
dataset") with expected keywords, run after every change to check
the chatbot did not get worse (a regression). Real teams score with
code checks first, then LLM-as-judge for open-ended quality, and
track the score over time (tools: LangSmith, Langfuse).
Pure Python, no API key.
"""

# Golden dataset: question -> words a good answer must contain.
GOLDEN = [
    ("What is RAG?", ["retrieval", "documents"]),
    ("What is an AI agent?", ["tools"]),
    ("Classification vs regression?", ["category", "number"]),
    ("What is overfitting?", ["memorises", "new data"]),
    ("What is structured output?", ["json", "schema"]),
    ("What is LangGraph?", ["graph", "nodes", "edges"]),
    ("calculate 25 * 4 + 10", ["110"]),
    ("What is a local LLM?", ["ollama"]),
]


def run_evals(reply_fn):
    """Run the golden dataset and score each answer by keyword checks."""
    lines, passed = [], 0
    for question, must_include in GOLDEN:
        answer = reply_fn(question).lower()
        missing = [w for w in must_include if w not in answer]
        ok = not missing
        passed += ok
        mark = "PASS" if ok else f"FAIL (missing: {', '.join(missing)})"
        lines.append(f"{mark}  {question}")
    score = round(100 * passed / len(GOLDEN))
    lines.append(f"Eval score: {passed}/{len(GOLDEN)} passed ({score}%)")
    lines.append("Tip: run evals after every change. If the score drops, "
                 "your change broke something (a regression).")
    return "\n".join(lines)


HELP = (
    "LLM evaluation (evals) = unit tests for AI. Three ideas:\n"
    "1. Golden dataset - fixed questions with expected answers/keywords.\n"
    "2. Scoring - code checks (exact match, keywords, JSON schema) first; "
    "LLM-as-judge (another model grades with a rubric) for open-ended quality.\n"
    "3. Regression gate - run evals on every prompt/model/RAG change and "
    "compare the score with last time; ship only if it does not drop.\n"
    "Tools: LangSmith, Langfuse. Try: run evals"
)


def try_evaluation(message, reply_fn):
    text = message.strip().lower()
    if text in {"run evals", "run evaluation", "evaluate chatbot", "eval"}:
        return run_evals(reply_fn)
    if text in {"eval help", "evaluation help", "evals help"}:
        return HELP
    if text in {"show golden dataset", "golden dataset"}:
        rows = [f"- {q}  (must include: {', '.join(k)})" for q, k in GOLDEN]
        return "Golden dataset (fixed test questions):\n" + "\n".join(rows)
    return None
