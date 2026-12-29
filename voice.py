"""Voice mode helpers — the beginner version of a voice agent.

A trending GenAI pattern in 2026 is the *voice agent*: you talk to the
AI and it talks back. The classic design is a cascaded pipeline:

    microphone -> speech-to-text (STT) -> chatbot brain
               -> text-to-speech (TTS) -> speaker

Big systems use paid models for each step. This project uses the
browser's free built-in speech tools instead (see app.py):

- SpeechRecognition  -> turns your voice into text (STT)
- speechSynthesis    -> turns the bot's reply into voice (TTS)

No API key is needed. This module holds the small Python-side pieces:
cleaning a reply so it sounds good when spoken, and voice commands.
"""

import re

# Emoji and symbols sound bad (or get skipped oddly) when spoken aloud.
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]", flags=re.UNICODE
)
_LINK_RE = re.compile(r"https?://\S+")
_MARKDOWN_RE = re.compile(r"[*_`#>]+")


def clean_for_speech(text):
    """Make a chatbot reply sound natural when read aloud by TTS."""
    text = _LINK_RE.sub("the link", text)
    text = _EMOJI_RE.sub("", text)
    text = _MARKDOWN_RE.sub("", text)
    text = text.replace("GenAI", "Gen A I").replace("LLM", "L L M")
    text = text.replace("RAG", "R A G").replace("TF-IDF", "T F I D F")
    return re.sub(r"\s+", " ", text).strip()


VOICE_HELP = (
    "Voice mode (added 2026-12-29): open the web version (python3 app.py), "
    "tap the mic button and speak your question, and turn on the speaker "
    "toggle to hear my reply spoken aloud. It uses your browser's free "
    "speech tools, so no API key is needed. Chrome works best. "
    "This is the same cascaded voice-agent idea big AI apps use: "
    "speech-to-text, then the chatbot brain, then text-to-speech."
)


def try_voice(message):
    """Handle voice commands. Returns a reply string or None."""
    text = message.strip().lower()
    if text in {"voice help", "voice mode", "how to use voice",
                "how do i use voice", "talk to me"}:
        return VOICE_HELP
    if text.startswith("speak:"):
        spoken = message.split(":", 1)[1].strip()
        if spoken:
            return f"🔊 {clean_for_speech(spoken)}"
    return None
