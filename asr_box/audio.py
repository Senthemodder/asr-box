"""Telephony audio I/O, 8 kHz PSTN preprocessing, and reproducible G.711 u-law simulator."""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

SAMPLE_RATE = 16000


def _build_ulaw_lut() -> np.ndarray:
    """Exact ITU-T G.711 mu-law 8-bit byte -> float32 [-1, 1] lookup table (Asterisk/Twilio/RTP)."""
    u = np.arange(256, dtype=np.int32) ^ 0xFF
    sign = np.where((u & 0x80) != 0, -1.0, 1.0)
    exp = (u >> 4) & 0x07
    mant = u & 0x0F
    sample = ((mant << 3) + 0x84) << exp
    sample = sample - 0x84
    return (sign * (sample / 32768.0)).astype(np.float32)


_ULAW_LUT = _build_ulaw_lut()


def decode_pcm_chunk(raw: bytes, encoding: str = "pcm16_16k") -> np.ndarray:
    """Decode live streaming telephony frame (`pcm16_16k`, `pcm16_8k`, or `ulaw_8k`) to 16 kHz float32."""
    if not raw:
        return np.empty(0, dtype=np.float32)
    enc = (encoding or "pcm16_16k").strip().lower()
    if enc in ("ulaw_8k", "mulaw", "pcmu", "g711_ulaw"):
        u8 = np.frombuffer(raw, dtype=np.uint8)
        wav_8k = _ULAW_LUT[u8]
        return np.ascontiguousarray(resample_poly(wav_8k, 2, 1), dtype=np.float32)
    if enc in ("pcm16_8k", "slin", "slin8"):
        n = (len(raw) // 2) * 2
        if n == 0:
            return np.empty(0, dtype=np.float32)
        wav_8k = np.frombuffer(raw[:n], dtype="<i2").astype(np.float32) / 32768.0
        return np.ascontiguousarray(resample_poly(wav_8k, 2, 1), dtype=np.float32)
    # Default: 16 kHz signed 16-bit little-endian PCM (Asterisk slin16 / WebAudio)
    n = (len(raw) // 2) * 2
    if n == 0:
        return np.empty(0, dtype=np.float32)
    return np.ascontiguousarray(np.frombuffer(raw[:n], dtype="<i2").astype(np.float32) / 32768.0)


def load_audio_channels_16k(source: Union[str, Path, bytes]) -> Tuple[list[np.ndarray], int]:
    """Load 1-channel (mono) or 2-channel (stereo SIP Agent/Caller) 16 kHz float32 waveforms."""
    if isinstance(source, (bytes, bytearray)):
        wav, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
    else:
        wav, sr = sf.read(str(source), dtype="float32", always_2d=True)
    sr = int(sr)
    n_ch = wav.shape[1]
    raw_channels = [wav[:, c] for c in range(min(n_ch, 2))] if n_ch == 2 else [wav.mean(axis=1)]
    out: list[np.ndarray] = []
    for ch in raw_channels:
        if sr != SAMPLE_RATE and len(ch) > 0:
            g = math.gcd(sr, SAMPLE_RATE)
            ch = resample_poly(ch, SAMPLE_RATE // g, sr // g).astype(np.float32)
        out.append(np.ascontiguousarray(ch, dtype=np.float32))
    return out, SAMPLE_RATE


def load_audio_16k(source: Union[str, Path, bytes]) -> Tuple[np.ndarray, int]:
    """Load mono 16 kHz float32 waveform from file path or raw audio bytes."""
    if isinstance(source, (bytes, bytearray)):
        wav, sr = sf.read(io.BytesIO(source), dtype="float32")
    else:
        wav, sr = sf.read(str(source), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    sr = int(sr)
    if sr != SAMPLE_RATE and len(wav) > 0:
        g = math.gcd(sr, SAMPLE_RATE)
        wav = resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
        sr = SAMPLE_RATE
    return np.ascontiguousarray(wav, dtype=np.float32), sr


def normalize_telephony_audio(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    target_rms_db: float = -20.0,
    highpass_hz: float = 80.0,
) -> np.ndarray:
    """DC offset removal, gentle 80 Hz PSTN hum high-pass, and safe RMS gain normalization."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    x = x - float(np.mean(x))
    if highpass_hz > 0.0 and x.size > 64:
        sos = butter(2, highpass_hz, btype="highpass", fs=sr, output="sos")
        x = sosfiltfilt(sos, x).astype(np.float32)
    rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
    if rms > 1e-5:
        target_rms = 10.0 ** (target_rms_db / 20.0)
        gain = min(target_rms / rms, 10.0)
        x = x * gain
    peak = float(np.max(np.abs(x)) + 1e-8)
    if peak > 0.98:
        x = x * (0.98 / peak)
    return np.ascontiguousarray(x, dtype=np.float32)


def _ulaw_compand(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """Exact ITU-T G.711 8-bit mu-law encode -> quantize -> decode."""
    xc = np.clip(x, -1.0, 1.0)
    encoded = np.sign(xc) * np.log1p(mu * np.abs(xc)) / np.log1p(mu)
    q = np.round((encoded + 1.0) * 127.5) / 127.5 - 1.0
    decoded = np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)
    return decoded.astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    scale = 1.0 / np.maximum(freqs, 60.0) ** 0.5
    pink = np.fft.irfft(spec * scale, n=n)
    pink = pink / (np.std(pink) + 1e-8)
    return pink.astype(np.float32)


def simulate_pstn_8khz(
    wav_16k: np.ndarray,
    snr_db: float = 14.0,
    add_silence_hold: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Degrade clean 16 kHz audio into realistic 8 kHz G.711 mu-law PSTN call audio.

    Pipeline: 300-3400 Hz telephony bandpass -> 8 kHz downsample -> ITU-T G.711 mu-law
    8-bit companding -> upsample back to 16 kHz -> call-center pink background noise ->
    optional leading/trailing silence + low-level 440/480 Hz PSTN hold/ring tone.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if x.size < 64:
        return x.copy()

    # 1. Telephony bandpass (300 - 3400 Hz)
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    bp = sosfiltfilt(sos, x).astype(np.float32)

    # 2. Downsample 16 kHz -> 8 kHz, apply ITU-T G.711 mu-law 8-bit quantization, upsample -> 16 kHz
    x_8k = resample_poly(bp, 1, 2).astype(np.float32)
    peak = float(np.max(np.abs(x_8k)) + 1e-8)
    x_8k_ulaw = _ulaw_compand(x_8k / max(peak, 0.25)) * max(peak, 0.25)
    y = resample_poly(x_8k_ulaw, 2, 1).astype(np.float32)[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))

    # 3. Realistic call-center noise floor at target SNR
    if snr_db < 45.0:
        sig_rms = float(np.sqrt(np.mean(y * y)) + 1e-8)
        noise = _pink_noise(len(y), rng)
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        y = y + noise * noise_rms

    # 4. Optional leading/trailing silence + subtle PSTN hold/ring tone (triggers Whisper loops!)
    if add_silence_hold:
        pad_n = int(2.2 * SAMPLE_RATE)
        t = np.arange(pad_n, dtype=np.float32) / float(SAMPLE_RATE)
        hold_tone = (
            0.015 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.015 * np.sin(2.0 * np.pi * 480.0 * t)
            + 0.004 * rng.standard_normal(pad_n).astype(np.float32)
        )
        lead = hold_tone * (t < 0.7).astype(np.float32)
        trail = 0.003 * rng.standard_normal(pad_n).astype(np.float32)
        y = np.concatenate([lead, y, trail]).astype(np.float32)

    return np.clip(y, -1.0, 1.0).astype(np.float32)
