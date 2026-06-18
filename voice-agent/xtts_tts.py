"""
Custom LiveKit TTS plugin wrapping local Coqui XTTS-v2.

Uses inference_stream so the first audio chunk plays in ~2-3s instead of
waiting for the full response to synthesize (~15-20s on M2 CPU).
"""
from __future__ import annotations

import asyncio
import os
import queue
import threading
import time

import numpy as np
import torch

from livekit.agents import APIConnectionError, APIConnectOptions, tts
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

os.environ.setdefault("COQUI_TOS_AGREED", "1")

SAMPLE_RATE = 24000
NUM_CHANNELS = 1
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

_SENTINEL = object()


class XTTS(tts.TTS):
    def __init__(
        self,
        *,
        reference_wav: str,
        language: str = "en",
        device: str = "cpu",
        num_threads: int | None = 6,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
        )
        self._reference_wav = reference_wav
        self._language = language
        self._device = device
        self._lock = threading.Lock()
        self._model = None
        self._gpt_cond_latent = None
        self._speaker_embedding = None

        if num_threads:
            torch.set_num_threads(num_threads)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
        from TTS.utils.manage import ModelManager

        t0 = time.time()
        model_path, _, _ = ModelManager().download_model(MODEL_NAME)
        config = XttsConfig()
        config.load_json(os.path.join(model_path, "config.json"))
        model = Xtts.init_from_config(config)
        model.load_checkpoint(config, checkpoint_dir=model_path, use_deepspeed=False)
        model.to(self._device)
        model.eval()
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
            audio_path=[self._reference_wav]
        )
        self._model = model
        self._gpt_cond_latent = gpt_cond_latent
        self._speaker_embedding = speaker_embedding
        print(f"[XTTS] loaded + cloned in {time.time()-t0:.1f}s (device={self._device})", flush=True)

    def prewarm(self) -> None:
        self._ensure_loaded()

    def _stream_chunks(self, text: str, out_q: "queue.Queue") -> None:
        """Run inference_stream in a thread, putting int16 PCM chunks on out_q."""
        try:
            self._ensure_loaded()
            with self._lock, torch.no_grad():
                for chunk in self._model.inference_stream(
                    text,
                    self._language,
                    self._gpt_cond_latent,
                    self._speaker_embedding,
                    temperature=0.7,
                ):
                    wav = chunk.squeeze().cpu().numpy().astype(np.float32)
                    wav = np.clip(wav, -1.0, 1.0)
                    pcm = (wav * 32767.0).astype("<i2").tobytes()
                    out_q.put(pcm)
        except Exception as e:
            out_q.put(e)
        finally:
            out_q.put(_SENTINEL)

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.ChunkedStream:
        return _XTTSStream(tts=self, input_text=text, conn_options=conn_options)


class _XTTSStream(tts.ChunkedStream):
    def __init__(self, *, tts: XTTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._xtts = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        out_q: queue.Queue = queue.Queue()

        # Run the blocking generator in a thread; we drain it asynchronously.
        thread = threading.Thread(
            target=self._xtts._stream_chunks,
            args=(self.input_text, out_q),
            daemon=True,
        )
        thread.start()

        output_emitter.initialize(
            request_id="xtts",
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )

        loop = asyncio.get_event_loop()
        try:
            while True:
                # Poll the queue without blocking the event loop.
                item = await loop.run_in_executor(None, out_q.get)
                if item is _SENTINEL:
                    break
                if isinstance(item, Exception):
                    raise APIConnectionError() from item
                output_emitter.push(item)
        finally:
            output_emitter.flush()
