"""Pure-ONNX Silero VAD segmentation (MIT license, zero PyTorch required)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .audio import SAMPLE_RATE


@dataclass(frozen=True)
class SpeechChunk:
    start_s: float
    end_s: float
    audio: np.ndarray


def detect_speech_chunks(
    wav_16k: np.ndarray,
    threshold: float = 0.38,
    min_speech_ms: int = 250,
    min_silence_ms: int = 900,
    speech_pad_ms: int = 220,
    max_chunk_s: float = 28.0,
) -> Tuple[List[SpeechChunk], float]:
    """Run bundled ONNX Silero VAD and return merged speech chunks + speech ratio in [0, 1].

    Eliminates silent/hold-music spans before ASR decoding to prevent autoregressive
    Whisper hallucination loops ('Thank you for watching', repeated filler text).
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    n = len(x)
    if n == 0:
        return [], 0.0

    opts = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
        max_speech_duration_s=max_chunk_s,
    )
    stamps = get_speech_timestamps(x, vad_options=opts, sampling_rate=SAMPLE_RATE)
    if not stamps:
        return [], 0.0

    chunks: List[SpeechChunk] = []
    speech_samples = 0
    for st in stamps:
        s0 = max(0, int(st["start"]))
        s1 = min(n, int(st["end"]))
        if s1 <= s0:
            continue
        speech_samples += s1 - s0
        chunks.append(SpeechChunk(start_s=s0 / float(SAMPLE_RATE), end_s=s1 / float(SAMPLE_RATE), audio=x[s0:s1]))

    speech_ratio = min(1.0, speech_samples / float(max(1, n)))
    return chunks, speech_ratio
