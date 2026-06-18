import os
import wave
import requests
from dotenv import load_dotenv

_here = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_here, ".env"))

OUT_DIR = os.path.join(_here, "frontend", "greetings")
os.makedirs(OUT_DIR, exist_ok=True)

CARTESIA_API_KEY = os.environ["CARTESIA_API_KEY"]
CARTESIA_VOICE_ID = os.getenv("CARTESIA_VOICE_ID", "851cce7b-5ca6-4153-bfb9-7fcc43c62b6a")

FULL_GREETINGS = [
    "Welcome, dear one. Ask with a calm heart, and let us reflect through the wisdom of the Gita.",
    "I am here with you. Speak your question, and let us seek clarity through dharma and devotion.",
    "Welcome. May your mind become steady as we explore your question through Krishna's guidance.",
    "Come, dear one. Share what is on your heart, and let wisdom arise from the teachings of the Gita.",
    "I am listening. Ask freely, and let us walk toward clarity, courage, and inner peace.",
    "Welcome to this sacred conversation. Speak your question, and let us reflect with patience and truth.",
    "Dear one, bring your confusion, your doubt, or your longing. Let us understand it through the light of the Gita.",
    "I am here. Ask what troubles your mind, and let us seek the path of right action together.",
    "Welcome back to wisdom. Speak with sincerity, and let the answer unfold with calmness.",
    "Let your heart become still. Ask your question, and let us listen for the guidance within the Gita.",
]

RESUME_GREETINGS = [
    "Welcome back.",
    "I am here again.",
    "Let us continue.",
    "I am listening.",
    "We may continue now.",
    "Welcome back, dear one.",
    "Speak when ready.",
    "Let us return to your question.",
    "I am with you.",
    "Let us continue with clarity.",
]


def synthesize(text: str) -> bytes:
    resp = requests.post(
        "https://api.cartesia.ai/tts/bytes",
        headers={
            "Cartesia-Version": "2024-06-10",
            "X-API-Key": CARTESIA_API_KEY,
            "Content-Type": "application/json",
        },
        json={
            "model_id": "sonic-2",
            "transcript": text,
            "voice": {"mode": "id", "id": CARTESIA_VOICE_ID},
            "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24000},
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.content


def save_wav(pcm: bytes, path: str) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm)


def main() -> None:
    print(f"Saving to {OUT_DIR}\n")

    for i, text in enumerate(FULL_GREETINGS, 1):
        path = os.path.join(OUT_DIR, f"full_{i}.wav")
        print(f"  [full {i:2d}] {text[:60]}…")
        save_wav(synthesize(text), path)

    for i, text in enumerate(RESUME_GREETINGS, 1):
        path = os.path.join(OUT_DIR, f"resume_{i}.wav")
        print(f"  [resume {i:2d}] {text}")
        save_wav(synthesize(text), path)

    total = len(FULL_GREETINGS) + len(RESUME_GREETINGS)
    print(f"\nDone — {total} files saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
