"""Quick proof-of-concept: clone the user's voice and speak an English sentence."""
import os, sys, time
os.environ["COQUI_TOS_AGREED"] = "1"  # auto-agree to the XTTS model license

import torch
from TTS.api import TTS

REF = "voices/me_ref.wav"
OUT = "out_test.wav"
TEXT = ("Hey, this is my voice running locally on my own machine. "
        "If this sounds like me, the clone is working.")

device = "cpu"  # CPU is the most reliable for a first proof; MPS can be flaky for XTTS
print(f"[1/3] Loading XTTS-v2 on {device} (first run downloads ~1.8GB)...", flush=True)
t0 = time.time()
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
print(f"      loaded in {time.time()-t0:.1f}s", flush=True)

print("[2/3] Synthesizing...", flush=True)
t0 = time.time()
tts.tts_to_file(text=TEXT, speaker_wav=REF, language="en", file_path=OUT)
print(f"      synthesized in {time.time()-t0:.1f}s -> {OUT}", flush=True)

print("[3/3] Done.", flush=True)
