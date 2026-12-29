"""Web UI for the AI chatbot. Run: python3 app.py  then open http://localhost:8000"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from chatbot import ChatBot

bot = ChatBot()

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Chatbot by pavan</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0;
         display: flex; justify-content: center; }
  .wrap { width: min(720px, 94vw); padding: 24px 0 40px; }
  h1 { font-size: 28px; margin: 8px 0 4px; }
  p.sub { color: #94a3b8; margin: 0 0 20px; }
  #chat { display: flex; flex-direction: column; gap: 10px; min-height: 300px; }
  .msg { padding: 12px 16px; border-radius: 16px; max-width: 85%; line-height: 1.5; }
  .user { background: #2563eb; color: white; align-self: flex-end; }
  .bot { background: #1e293b; align-self: flex-start; }
  form { display: flex; gap: 8px; margin-top: 20px; }
  input { flex: 1; padding: 14px; border-radius: 12px; border: 1px solid #334155;
          background: #020617; color: #e2e8f0; font-size: 16px; }
  button { padding: 14px 22px; border: 0; border-radius: 12px; background: #22c55e;
           color: #052e16; font-weight: 700; font-size: 16px; cursor: pointer; }
  button.icon { padding: 14px 16px; background: #1e293b; color: #e2e8f0;
                border: 1px solid #334155; }
  button.icon.on { background: #2563eb; color: white; }
  button.icon.listening { background: #dc2626; color: white; }
  #voice-note { color: #94a3b8; font-size: 14px; margin-top: 10px; min-height: 18px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>🤖 AI Chatbot</h1>
  <p class="sub">Built by pavan · Ask about GenAI, ML, RAG and AI agents</p>
  <div id="chat"><div class="msg bot">Hi pavan! Ask me anything about GenAI.</div></div>
  <form id="form">
    <button type="button" id="mic" class="icon" title="Speak your question">🎤</button>
    <input id="input" placeholder="What is RAG? Or tap 🎤 and speak" autocomplete="off" autofocus>
    <button type="button" id="speaker" class="icon" title="Hear replies spoken aloud">🔊</button>
    <button>Send</button>
  </form>
  <div id="voice-note"></div>
</div>
<script>
const chat = document.getElementById('chat');
const form = document.getElementById('form');
const input = document.getElementById('input');
function add(text, who) {
  const div = document.createElement('div');
  div.className = 'msg ' + who;
  div.textContent = text;
  chat.appendChild(div);
  window.scrollTo(0, document.body.scrollHeight);
}
async function send(message) {
  add(message, 'user');
  const res = await fetch('/chat', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({message})
  });
  const data = await res.json();
  add(data.reply, 'bot');
  speak(data.reply);
}
form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const message = input.value.trim();
  if (!message) return;
  input.value = '';
  send(message);
});

// --- Voice mode (added 2026-12-29): a beginner voice agent ---
// Cascaded pipeline: speech-to-text -> chatbot brain -> text-to-speech,
// using the browser's free built-in speech tools. No API key needed.
const micBtn = document.getElementById('mic');
const speakerBtn = document.getElementById('speaker');
const voiceNote = document.getElementById('voice-note');
let speakReplies = false;

speakerBtn.addEventListener('click', () => {
  speakReplies = !speakReplies;
  speakerBtn.classList.toggle('on', speakReplies);
  voiceNote.textContent = speakReplies
    ? '🔊 Voice replies ON — I will speak my answers.'
    : 'Voice replies OFF.';
  if (!speakReplies && window.speechSynthesis) speechSynthesis.cancel();
});

function speak(text) {
  if (!speakReplies || !window.speechSynthesis) return;
  const clean = text.replace(/https?:\/\/\S+/g, 'the link')
                    .replace(/[\u{1F300}-\u{1FAFF}\u2600-\u27BF]/gu, '');
  const utter = new SpeechSynthesisUtterance(clean);
  utter.lang = 'en-IN';
  speechSynthesis.cancel();
  speechSynthesis.speak(utter);
}

const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!Recognition) {
  micBtn.disabled = true;
  voiceNote.textContent = '🎤 Voice input needs Chrome or Edge. Typing still works.';
} else {
  const recog = new Recognition();
  recog.lang = 'en-IN';
  recog.interimResults = false;
  micBtn.addEventListener('click', () => {
    voiceNote.textContent = '🎤 Listening… speak now.';
    micBtn.classList.add('listening');
    recog.start();
  });
  recog.onresult = (e) => {
    const heard = e.results[0][0].transcript.trim();
    voiceNote.textContent = 'Heard: "' + heard + '"';
    if (heard) send(heard);
  };
  recog.onerror = () => { voiceNote.textContent = '🎤 Could not hear that. Try again.'; };
  recog.onend = () => micBtn.classList.remove('listening');
}
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(PAGE.encode())

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        reply = bot.reply(str(payload.get("message", "")))
        body = json.dumps({"reply": reply}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("AI Chatbot running at http://localhost:8000")
    HTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
