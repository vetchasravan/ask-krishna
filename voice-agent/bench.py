"""Benchmark XTTS streaming inference: measure time-to-first-chunk and real-time factor."""
import os, sys, time
os.environ["COQUI_TOS_AGREED"] = "1"
import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
from TTS.utils.manage import ModelManager

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
REF = "voices/me_ref.wav"
TEXT = "Hey, this is a quick test of how fast my cloned voice can generate speech in real time."

print(f"[device={device}] locating model...", flush=True)
mm = ModelManager()
model_path, _, _ = mm.download_model("tts_models/multilingual/multi-dataset/xtts_v2")
config = XttsConfig(); config.load_json(os.path.join(model_path, "config.json"))
model = Xtts.init_from_config(config)
model.load_checkpoint(config, checkpoint_dir=model_path, use_deepspeed=False)
model.to(device)
print("model loaded; computing speaker latents (the 'cloning' step)...", flush=True)

t0 = time.time()
gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=[REF])
print(f"  latents computed in {time.time()-t0:.2f}s", flush=True)

print("streaming synth...", flush=True)
t0 = time.time(); first = None; n = 0; total_samples = 0
chunks = model.inference_stream(TEXT, "en", gpt_cond_latent, speaker_embedding)
for chunk in chunks:
    if first is None:
        first = time.time() - t0
        print(f"  time-to-first-chunk: {first:.2f}s", flush=True)
    n += 1
    total_samples += chunk.shape[-1]
gen_time = time.time() - t0
audio_sec = total_samples / 24000
print(f"  chunks={n} audio={audio_sec:.2f}s gen={gen_time:.2f}s RTF={gen_time/audio_sec:.2f} (need <1.0 for real-time)", flush=True)
