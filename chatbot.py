"""A small AI chatbot brain.

It answers from a knowledge base using TF-IDF style matching
(the same idea behind RAG: retrieve the most relevant text, then answer).
No API key needed, so it runs anywhere Python runs.
"""

import math
import re
from collections import Counter

from agent_graph import try_agent_graph
from evaluation import try_evaluation
from local_llm import try_local_llm
from memory import AgentMemory, try_memory
from rag import DocumentStore, try_rag
from structured_output import try_structured
from tools import try_tool
from voice import try_voice

KNOWLEDGE = [
    ("Generative AI (GenAI) is AI that creates new content like text, images, video and voice. "
     "Examples are ChatGPT, Gemini and Claude."),
    ("Machine Learning (ML) is when a computer learns patterns from data instead of following "
     "hand-written rules. Traditional programming is input plus rules gives output. "
     "Machine learning is input plus output gives the model."),
    ("A Large Language Model (LLM) generates text by predicting the next token. "
     "A token is a small piece of text, not always a full word."),
    ("RAG means Retrieval-Augmented Generation. The chatbot first retrieves relevant text "
     "from your documents, then uses it to answer. This reduces wrong answers and lets "
     "the chatbot use your own data."),
    ("An AI agent is software that can decide steps, use tools, and complete a task with "
     "minimal human help. Examples: a research agent that searches the web and writes a report."),
    ("Classification predicts a category, like spam or inbox. Regression predicts a number, "
     "like house price or arrival time in minutes."),
    ("Overfitting is when a model memorises training data and fails on new data, "
     "like memorising exam questions without understanding the concept."),
    ("Prompt engineering is writing good instructions for an AI model: give context, "
     "be specific, give examples, and ask for the output format you want."),
    ("Python is the main language for AI work. Popular libraries are NumPy, Pandas, "
     "scikit-learn, PyTorch, LangChain and Streamlit."),
    ("Agent memory lets a chatbot remember. Short-term memory is the chat history "
     "of one conversation. Long-term memory is facts about you saved across chats, "
     "like your name and job. Try: remember my name is pavan"),
    ("To get a free GenAI certificate, good options are Career Essentials in Generative AI "
     "by Microsoft and LinkedIn, and Artificial Intelligence Fundamentals by IBM SkillsBuild."),
    ("A voice agent is an AI you talk to and it talks back. The classic design is a cascaded "
     "pipeline: speech-to-text turns your voice into text, the chatbot brain answers, and "
     "text-to-speech speaks the reply. Newer speech-to-speech models do it in one step. "
     "Try: voice help"),
    ("LangGraph is a trending framework from the LangChain team for building AI agents "
     "as a graph: state is a shared notebook, nodes are steps, and edges are arrows "
     "deciding the next step. Conditional edges let the agent loop back and retry, "
     "which is how production agents self-correct. Try: agent graph: What is RAG?"),
    ("A local LLM runs on your own computer instead of a cloud API, so there is no API key, "
     "no per-token cost, and your data stays private. Ollama is the popular beginner tool: "
     "install it, run 'ollama pull llama3.2', then 'ollama serve'. This chatbot can ask it "
     "with: ask local llm: What is RAG? Check with: ollama status"),
    ("Structured output means the AI replies in a fixed JSON shape called a schema, so code "
     "can parse it safely without guessing. JSON mode only guarantees valid JSON; structured "
     "output also guarantees required fields and right types. OpenAI, Claude and Gemini all "
     "support it. Try: json answer: What is RAG?"),
    ("LLM evaluation (evals) is unit tests for AI: a golden dataset of fixed questions "
     "with expected answers, scored by code checks or an LLM-as-judge, run after every "
     "change to catch regressions. Tools include LangSmith and Langfuse. Try: run evals"),
]

GREETINGS = {"hi", "hello", "hey", "namaste", "hii", "yo"}
STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "to", "in", "and", "or", "for",
    "how", "why", "when", "where", "who", "me", "tell", "about", "please",
    "do", "does", "can", "you", "i", "it", "this", "that",
}


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class ChatBot:
    def __init__(self, knowledge=None):
        self.memory = AgentMemory()
        self.documents = DocumentStore()
        self.knowledge = knowledge or KNOWLEDGE
        self.docs = [Counter(tokenize(doc)) for doc in self.knowledge]
        self.doc_freq = Counter()
        for doc in self.docs:
            for word in doc:
                self.doc_freq[word] += 1
        self.total = len(self.docs)

    def _idf(self, word):
        return math.log((self.total + 1) / (self.doc_freq.get(word, 0) + 1)) + 1

    def _score(self, query_words, doc):
        score = 0.0
        for word in query_words:
            if word in doc:
                score += doc[word] * self._idf(word)
        return score

    def reply(self, message):
        answer = self._reply(message)
        self.memory.add_turn(message, answer)
        return answer

    def _reply(self, message):
        text = message.strip().lower()
        if not text:
            return "Ask me something about GenAI, ML, RAG, or AI agents."
        if text in GREETINGS or any(text.startswith(g + " ") for g in GREETINGS):
            return ("Hi pavan! I'm your AI chatbot. Ask me about GenAI, ML, LLMs, "
                    "RAG, AI agents, or free GenAI certificates.")
        if "your name" in text:
            return "I'm Kai's AI Chatbot, built for pavan's GenAI learning project."
        if text in {"bye", "goodbye", "see you"}:
            return "Bye pavan! Keep learning — one project at a time."

        eval_answer = try_evaluation(message, self._reply)
        if eval_answer:
            return eval_answer

        structured_answer = try_structured(message, self._reply)
        if structured_answer:
            return structured_answer

        graph_answer = try_agent_graph(message, self._reply)
        if graph_answer:
            return graph_answer

        local_llm_answer = try_local_llm(message)
        if local_llm_answer:
            return local_llm_answer

        voice_answer = try_voice(message)
        if voice_answer:
            return voice_answer

        memory_answer = try_memory(message, self.memory)
        if memory_answer:
            return memory_answer

        tool_answer = try_tool(message)
        if tool_answer:
            return tool_answer

        rag_answer = try_rag(message, self.documents)
        if rag_answer:
            return rag_answer

        # Chat with your own text: if a learned chunk matches the
        # question well, answer from it and name the source (RAG).
        found = self.documents.search(message)
        if found:
            source, chunk = found
            return f"From your text ({source}): {chunk}"

        query_words = tokenize(message)
        best_doc, best_score = None, 0.0
        for doc_text, doc_counts in zip(self.knowledge, self.docs):
            score = self._score(query_words, doc_counts)
            if score > best_score:
                best_doc, best_score = doc_text, score

        if best_doc and best_score > 0:
            return best_doc
        return ("I don't know that yet. Try asking about GenAI, ML, LLM, RAG, "
                "AI agents, classification, regression, overfitting, or prompting.")


if __name__ == "__main__":
    bot = ChatBot()
    print("AI Chatbot ready. Type 'bye' to exit.")
    while True:
        try:
            user = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break
        print("Bot:", bot.reply(user))
        if user.strip().lower() in {"bye", "goodbye"}:
            break
