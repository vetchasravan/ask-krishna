# Ask Krishna

A real-time voice agent powered by the wisdom of the Bhagavad Gita. Speak your question and receive guidance in Krishna's cloned voice.

```
mic → Silero VAD → Groq Whisper (STT) → DeepSeek LLM → Cartesia TTS (Krishna voice) → speaker
                                              ↑
                                      ChromaDB RAG
                                   (562 Gita passages)
```

| Layer | Technology |
|-------|------------|
| Voice (TTS) | Cartesia Sonic-2 — Krishna voice cloned from MP3 |
| Speech-to-text | Groq Whisper large-v3-turbo |
| Brain (LLM) | DeepSeek Chat |
| Knowledge base | ChromaDB + sentence-transformers (Bhagavad Gita As It Is) |
| Transport | LiveKit (local dev server) |
| UI | Browser — krishna.png hero, chips, transcript, Hold/Mute/New |

## Run

```bash
# Terminal 1 — LiveKit server
livekit-server --dev

# Terminal 2 — Agent worker
.venv/bin/python3 agent.py dev

# Terminal 3 — Frontend + token server
.venv/bin/python3 token_server.py
```

Open **http://localhost:8080** and click **Begin Conversation**.

## One-time setup

Build the Gita knowledge index (only needed once):
```bash
.venv/bin/python3 build_index.py
```

Regenerate Krishna greeting WAVs (only if voice ID changes):
```bash
.venv/bin/python3 generate_greetings.py
```

## Files

| File | Purpose |
|------|---------|
| `agent.py` | LiveKit agent — VAD → STT → RAG → LLM → TTS pipeline |
| `token_server.py` | FastAPI server — serves UI and mints LiveKit tokens |
| `build_index.py` | One-time script — chunks Gita text into ChromaDB |
| `generate_greetings.py` | Pre-generates 20 greeting WAVs via Cartesia |
| `frontend/index.html` | Browser UI |
| `frontend/krishna.png` | Hero image (Krishna and Arjuna) |
| `frontend/greetings/` | Pre-generated greeting audio files |
| `gita_index/` | ChromaDB vector store (562 chunks) |
