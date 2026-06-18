"""Hybrid: compute speaker latents on CPU (avoids MPS conv limit), synth on MPS."""
import os, time
os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
from TTS.utils.manage import ModelManager

REF = "voices/me_ref.wav"
TEXT = "Hey, this is a quick test of how fast my cloned voice can generate speech in real time."

mm = ModelManager()
model_path, _, _ = mm.download_model("tts_models/multilingual/multi-dataset/xtts_v2")
config = XttsConfig(); config.load_json(os.path.join(model_path, "config.json"))
model = Xtts.init_from_config(config)
model.load_checkpoint(config, checkpoint_dir=model_path, use_deepspeed=False)

# 1) latents on CPU (speaker encoder uses an op MPS can't do)
model.to("cpu")
t0 = time.time()
gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=[REF])
print(f"latents on cpu in {time.time()-t0:.2f}s", flush=True)

# 2) move model + latents to MPS for synthesis
model.to("mps")
gpt_cond_latent = gpt_cond_latent.to("mps")
speaker_embedding = speaker_embedding.to("mps")

print("streaming synth on mps...", flush=True)
t0 = time.time(); first = None; n = 0; total = 0
for chunk in model.inference_stream(TEXT, "en", gpt_cond_latent, speaker_embedding):
    if first is None:
        first = time.time() - t0
        print(f"  time-to-first-chunk: {first:.2f}s", flush=True)
    n += 1; total += chunk.shape[-1]
gen = time.time() - t0; audio_sec = total / 24000
print(f"  chunks={n} audio={audio_sec:.2f}s gen={gen:.2f}s RTF={gen/audio_sec:.2f} (need <1.0)", flush=True)
