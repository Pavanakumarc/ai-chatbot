"""Chat with your own text (mini RAG) for the AI chatbot.

RAG (Retrieval-Augmented Generation) is a trending GenAI skill:
instead of answering only from what the model memorised, the chatbot
first retrieves the most relevant passage from YOUR documents, then
answers from that passage and shows the source.

How it works here (plain Python, no API key, no paid service):
1. You teach the bot text:  learn: <your text>
   or load a file:          load file sample_notes.txt
2. The text is split into small chunks (a few sentences each).
3. Your question is matched against the chunks with TF-IDF scoring,
   the same retrieval idea real RAG systems use with embeddings.
4. The best chunk is returned as the answer, with its source named.
"""

import math
import os
import re
from collections import Counter

STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "to", "in", "and", "or", "for",
    "how", "why", "when", "where", "who", "me", "tell", "about", "please",
    "do", "does", "can", "you", "i", "it", "this", "that", "my", "your",
}


def _tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOPWORDS]


def chunk_text(text, max_chars=400):
    """Split text into chunks: paragraphs first, then sentences."""
    chunks = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
        current = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if current and len(current) + len(sentence) + 1 > max_chars:
                chunks.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            chunks.append(current)
    return chunks


class DocumentStore:
    """Holds learned chunks and finds the best one for a question."""

    def __init__(self):
        self.chunks = []  # list of (source, text)

    def add_text(self, text, source="your text"):
        new_chunks = chunk_text(text)
        for chunk in new_chunks:
            self.chunks.append((source, chunk))
        return len(new_chunks)

    def add_file(self, path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return self.add_text(f.read(), source=os.path.basename(path))

    def clear(self):
        count = len(self.chunks)
        self.chunks = []
        return count

    def sources(self):
        return sorted({source for source, _ in self.chunks})

    def search(self, question):
        """Return (source, chunk) for the best match, or None.

        A match must share at least 2 content words with the question,
        so unrelated questions still fall through to the knowledge base.
        """
        if not self.chunks:
            return None
        query_words = set(_tokenize(question))
        if not query_words:
            return None

        doc_counts = [Counter(_tokenize(chunk)) for _, chunk in self.chunks]
        doc_freq = Counter()
        for counts in doc_counts:
            for word in counts:
                doc_freq[word] += 1
        total = len(self.chunks)

        best, best_score = None, 0.0
        for (source, chunk), counts in zip(self.chunks, doc_counts):
            matched = query_words & set(counts)
            if len(matched) < 2:
                continue
            score = sum(
                counts[word] * (math.log((total + 1) / (doc_freq[word] + 1)) + 1)
                for word in matched
            )
            if score > best_score:
                best, best_score = (source, chunk), score
        return best


def try_rag(message, store):
    """Handle learn/load/forget commands. Return answer or None."""
    text = message.strip()
    lower = text.lower()

    match = re.match(r"learn[:\s]+(.+)", text, re.I | re.S)
    if match:
        count = store.add_text(match.group(1))
        return (f"Learned! I saved {count} chunk(s) from your text. "
                "Now ask me a question about it.")

    match = re.match(r"load file[:\s]+(.+)", text, re.I)
    if match:
        path = match.group(1).strip().strip('"').strip("'")
        try:
            count = store.add_file(path)
        except OSError:
            return (f"I could not open '{path}'. Check the file name and "
                    "try again, e.g. load file sample_notes.txt")
        return (f"Loaded {os.path.basename(path)}: {count} chunk(s) saved. "
                "Now ask me a question about it.")

    if lower in {"forget docs", "clear docs", "forget documents"}:
        count = store.clear()
        return f"Done — forgot {count} chunk(s) of your text."

    if lower in {"show docs", "my docs", "show documents"}:
        if not store.chunks:
            return ("No documents learned yet. Try: learn: <your text> "
                    "or load file sample_notes.txt")
        return (f"I have {len(store.chunks)} chunk(s) from: "
                + ", ".join(store.sources()))

    return None
