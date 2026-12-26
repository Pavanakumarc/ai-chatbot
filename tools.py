"""Agent tools for the AI chatbot.

Tool-calling agents are a trending GenAI pattern: the chatbot decides
when to use a tool (calculator, clock, word counter) instead of only
answering from its knowledge base.
"""

import ast
import operator
import re
from datetime import datetime

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression):
    """Safely evaluate a maths expression like '25 * 4 + 10'."""
    result = _safe_eval(ast.parse(expression, mode="eval"))
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression.strip()} = {result}"


def current_datetime():
    return "Now: " + datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def word_count(text):
    words = len(re.findall(r"\S+", text))
    return f"That text has {words} word(s) and {len(text)} character(s)."


def try_tool(message):
    """Return a tool answer if the message matches a tool, else None."""
    text = message.strip()
    lower = text.lower()

    if lower in {"time", "date", "what is the time", "what is the date",
                 "current time", "today date"} or "what time" in lower:
        return current_datetime()

    match = re.match(r"(?:calculate|calc|what is)\s+(.+)", lower)
    if match and re.fullmatch(r"[0-9\s+\-*/().%]+", match.group(1)):
        try:
            return calculator(match.group(1))
        except Exception:
            return "Sorry, I could not calculate that. Try: calculate 25 * 4"

    if re.fullmatch(r"[0-9][0-9\s+\-*/().%]*[0-9)]", text) and any(
            op in text for op in "+-*/%"):
        try:
            return calculator(text)
        except Exception:
            return None

    match = re.match(r"(?:count words|word count)(?:\s+in)?[:\s]+(.+)", text, re.I | re.S)
    if match:
        return word_count(match.group(1))

    return None
