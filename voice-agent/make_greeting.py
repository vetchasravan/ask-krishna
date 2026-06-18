"""Generate the greeting WAV using Cartesia and save to frontend/greeting.wav"""
import os, wave, requests
from dotenv import load_dotenv

_here = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_here, ".env"))

CARTESIA_API_KEY = os.environ["CARTESIA_API_KEY"]
CARTESIA_VOICE_ID = os.getenv("CARTESIA_VOICE_ID", "851cce7b-5ca6-4153-bfb9-7fcc43c62b6a")

GREETING = (
    "Hey! You're talking with Sravan. Thanks for calling. "
    "Tell me what's on your mind, and I'll do my best to help you out quickly and easily. "
    "What can I help you with today?"
)

print("Synthesizing greeting via Cartesia…", flush=True)

resp = requests.post(
    "https://api.cartesia.ai/tts/bytes",
    headers={
        "Cartesia-Version": "2024-06-10",
        "X-API-Key": CARTESIA_API_KEY,
        "Content-Type": "application/json",
    },
    json={
        "model_id": "sonic-2",
        "transcript": GREETING,
        "voice": {"mode": "id", "id": CARTESIA_VOICE_ID},
        "output_format": {
            "container": "raw",
            "encoding": "pcm_s16le",
            "sample_rate": 24000,
        },
    },
    timeout=30,
)
resp.raise_for_status()
pcm = resp.content

out = os.path.join(_here, "frontend", "greeting.wav")
with wave.open(out, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(24000)
    w.writeframes(pcm)

print(f"Saved to {out}  ({len(pcm)//2} samples, {len(pcm)//2/24000:.1f}s)", flush=True)
