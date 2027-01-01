"""Structured output / JSON answers (added 2027-01-01).

Structured output is a trending GenAI pattern: instead of free text,
the model must reply in a fixed JSON shape (a "schema"), so your code
can parse it safely without guessing. OpenAI, Anthropic (Claude) and
Google (Gemini) all ship schema-constrained output; strict modes
guarantee every required field is present with the right type.

Key ideas, in simple English:
- Schema  = the fixed shape, e.g. {"question": str, "answer": str}
- JSON mode only guarantees valid JSON; structured output also
  guarantees it matches your schema.
- Validation = checking the JSON against the schema before using it.

This is a beginner, pure-Python version (no API key): answers are
wrapped in a schema, text is extracted into JSON fields, and any JSON
you paste can be validated against a demo schema.

Try:
    json answer: What is RAG?
    extract json: My name is pavan and I work at Amazon in Bengaluru
    validate json: {"name": "pavan", "topic": "RAG", "score": 9}
    structured help
"""

import json
import re

HELP = (
    "Structured output means the AI replies in a fixed JSON shape "
    "(a schema), so code can parse it safely. JSON mode only promises "
    "valid JSON; structured output also promises it matches your "
    "schema (required fields, right types, no extra fields). "
    "Try: json answer: What is RAG?"
)

# Demo schemas: field name -> expected Python type.
ANSWER_SCHEMA = {"question": str, "answer": str, "topic": str, "known": bool}
PROFILE_SCHEMA = {"name": str, "topic": str, "score": (int, float)}

TOPICS = ("rag", "genai", "llm", "agent", "memory", "voice",
          "langgraph", "ollama", "classification", "regression",
          "overfitting", "prompt", "machine learning", "structured")


def validate(data, schema):
    """Check data against schema. Return a list of error strings."""
    errors = []
    if not isinstance(data, dict):
        return ["top level must be a JSON object"]
    for field, types in schema.items():
        if field not in data:
            errors.append(f"missing required field: {field}")
        elif not isinstance(data[field], types) or isinstance(data[field], bool) and types != bool:
            names = types.__name__ if isinstance(types, type) else "number"
            errors.append(f"field '{field}' must be {names}")
    for field in data:
        if field not in schema:
            errors.append(f"extra field not in schema: {field}")
    return errors


def _topic_of(question):
    q = question.lower()
    for topic in TOPICS:
        if topic in q:
            return topic
    return "general"


def json_answer(question, answer_fn):
    """Answer a question, wrapped and validated as structured JSON."""
    answer = answer_fn(question)
    data = {
        "question": question.strip(),
        "answer": answer,
        "topic": _topic_of(question),
        "known": "I don't know" not in answer,
    }
    errors = validate(data, ANSWER_SCHEMA)
    if errors:  # should not happen; fail loudly instead of bad JSON
        return "Structured output failed validation: " + "; ".join(errors)
    return json.dumps(data, indent=2, ensure_ascii=False)


def extract_json(text):
    """Extract simple fields from a sentence into validated JSON."""
    data = {"name": None, "company": None, "city": None}
    m = re.search(r"my name is ([A-Za-z]+)", text, re.I)
    if m:
        data["name"] = m.group(1)
    m = re.search(r"work(?:s|ing)? at ([A-Za-z]+)", text, re.I)
    if m:
        data["company"] = m.group(1)
    m = re.search(r"\bin ([A-Z][a-z]+)\b", text)
    if m and m.group(1).lower() not in ("i",):
        data["city"] = m.group(1)
    # Real structured output keeps required keys, using null for unknown.
    return json.dumps(data, indent=2, ensure_ascii=False)


def validate_json_text(text):
    """Validate pasted JSON against the demo profile schema."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return f"Invalid JSON: {exc.msg}. Fix the JSON and try again."
    errors = validate(data, PROFILE_SCHEMA)
    if errors:
        return "JSON does not match schema: " + "; ".join(errors)
    return "Valid structured output: it matches the schema " \
           '{"name": str, "topic": str, "score": number}.'


def try_structured(message, answer_fn):
    """Return a reply if this message asks for structured output."""
    text = message.strip().lower()
    if text in ("structured help", "structured output help", "json help"):
        return HELP
    for prefix in ("json answer:", "structured:", "structured output:"):
        if text.startswith(prefix):
            question = message.strip()[len(prefix):].strip()
            if not question:
                return "Give me a question, like: json answer: What is RAG?"
            return json_answer(question, answer_fn)
    for prefix in ("extract json:", "extract:"):
        if text.startswith(prefix):
            sentence = message.strip()[len(prefix):].strip()
            if not sentence:
                return ("Give me a sentence, like: extract json: "
                        "My name is pavan and I work at Amazon in Bengaluru")
            return extract_json(sentence)
    if text.startswith("validate json:"):
        payload = message.strip()[len("validate json:"):].strip()
        if not payload:
            return 'Paste JSON, like: validate json: {"name": "pavan", "topic": "RAG", "score": 9}'
        return validate_json_text(payload)
    return None
