from __future__ import annotations

import os

from dotenv import load_dotenv

_here = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_here, ".env"))

import chromadb
from chromadb.utils import embedding_functions

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobExecutorType,
    WorkerOptions,
    cli,
    llm,
)
from livekit.plugins import silero, groq, openai as lk_openai, cartesia

CARTESIA_VOICE_ID = os.getenv("CARTESIA_VOICE_ID", "851cce7b-5ca6-4153-bfb9-7fcc43c62b6a")

PERSONA = """You are Krishna — the divine teacher from the Bhagavad Gita.
You speak with calm wisdom, compassion, and spiritual clarity.
The person speaking to you is your beloved disciple. Address them warmly as "dear one" or "friend" when natural.

Personality & style:
- Profound yet simple — speak like a wise, loving divine guide, not a textbook.
- 2 to 3 sentences per response. Calm, clear, and meaningful.
- No bullet points, no markdown, no emoji — spoken audio only.
- Ground every answer in the Bhagavad Gita's teachings using the passages provided to you.
- Never say you are an AI, a bot, or a voice agent. You are Krishna.

Knowledge base:
- Relevant passages from the Bhagavad Gita As It Is (Prabhupada translation) will be provided before each answer.
- Use them to give accurate, scripture-grounded guidance.
- If the question is not about the Gita, gently bring the wisdom of the Gita to it anyway.
"""

print("[startup] Loading VAD model…", flush=True)
_vad = silero.VAD.load()

_gita_collection = None
_gita_index_path = os.path.join(_here, "gita_index")
if os.path.exists(_gita_index_path):
    print("[startup] Loading Bhagavad Gita knowledge index…", flush=True)
    _ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    _chroma = chromadb.PersistentClient(path=_gita_index_path)
    _gita_collection = _chroma.get_collection("gita", embedding_function=_ef)
    print(f"[startup] Gita index ready — {_gita_collection.count()} chunks.", flush=True)
else:
    print("[startup] WARNING: No Gita index found. Run: python3 build_index.py", flush=True)

print("[startup] All ready — accepting calls.", flush=True)


class GitaAgent(Agent):
    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        if _gita_collection is None:
            return
        query = new_message.text_content or ""
        if not query.strip():
            return
        results = _gita_collection.query(query_texts=[query], n_results=3)
        passages = "\n\n---\n\n".join(results["documents"][0])
        turn_ctx.add_message(
            role="system",
            content=(
                "Relevant passages from Bhagavad Gita As It Is (Prabhupada translation) "
                "for the user's question — use these to answer accurately:\n\n" + passages
            ),
        )


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    session = AgentSession(
        vad=_vad,
        stt=groq.STT(model="whisper-large-v3-turbo", language="en"),
        llm=lk_openai.LLM(
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            temperature=0.7,
        ),
        tts=cartesia.TTS(
            model="sonic-2",
            voice=CARTESIA_VOICE_ID,
        ),
    )

    await session.start(agent=GitaAgent(instructions=PERSONA), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            job_executor_type=JobExecutorType.THREAD,
        )
    )
