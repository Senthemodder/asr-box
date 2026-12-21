"""Drop-in OpenAI-compatible offline ASR HTTP server (`POST /v1/audio/transcriptions`)."""
from __future__ import annotations

import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from . import __version__
from .audio import load_audio_16k
from .engines import ASREngine
from .postproc import DomainLexicon

app = FastAPI(title="asr-box", version=__version__, description="Zero-egress commercial-clean offline telephony ASR")

_ENGINE: Optional[ASREngine] = None
_LEXICON: Optional[DomainLexicon] = None
_STATS: Dict[str, Any] = {
    "started_at": time.time(),
    "requests": 0,
    "audio_seconds": 0.0,
    "compute_seconds": 0.0,
    "latencies_ms": deque(maxlen=500),
}


def _get_engine() -> ASREngine:
    global _ENGINE, _LEXICON
    if _ENGINE is None:
        backend = os.environ.get("ASR_BOX_BACKEND", "parakeet")
        device = os.environ.get("ASR_BOX_DEVICE", "auto")
        compute_type = os.environ.get("ASR_BOX_COMPUTE_TYPE", "int8")
        model_path = os.environ.get("ASR_BOX_MODEL_PATH") or None
        threads = int(os.environ.get("ASR_BOX_THREADS", "4"))
        lex_path = os.environ.get("ASR_BOX_LEXICON")
        if lex_path and Path(lex_path).is_file():
            _LEXICON = DomainLexicon.from_json(lex_path)
        _ENGINE = ASREngine(
            backend=backend,
            device=device,
            compute_type=compute_type,
            model_path=model_path,
            cpu_threads=threads,
            use_vad=True,
        )
    return _ENGINE


@app.get("/health")
def health() -> Dict[str, Any]:
    eng = _get_engine()
    return {
        "status": "ok",
        "version": __version__,
        "backend": eng.backend,
        "device": eng.device,
        "offline_mode": os.environ.get("HF_HUB_OFFLINE", "0") == "1",
        "commercial_license": "MIT / Apache-2.0 / CC-BY-4.0 (0 AGPL)",
    }


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    lats: Deque[float] = _STATS["latencies_ms"]
    arr = np.array(list(lats), dtype=np.float64) if lats else np.array([0.0])
    rss_mb = 0.0
    if sys.platform != "win32":
        import resource

        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    audio_s = float(_STATS["audio_seconds"])
    comp_s = float(_STATS["compute_seconds"])
    return {
        "requests": int(_STATS["requests"]),
        "audio_seconds": round(audio_s, 2),
        "compute_seconds": round(comp_s, 2),
        "rtfx": round(audio_s / max(comp_s, 1e-6), 2) if comp_s > 0 else 0.0,
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 1),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 1),
        "peak_rss_mb": rss_mb,
    }


@app.post("/v1/audio/transcriptions")
async def transcribe_openai_compat(
    file: UploadFile = File(...),
    model: str = Form(default="asr-box"),
    language: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
):
    """Drop-in replacement for OpenAI `POST /v1/audio/transcriptions`."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    try:
        wav, _ = load_audio_16k(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or unreadable audio file: {exc}")

    eng = _get_engine()
    lex = _LEXICON
    if prompt and prompt.strip():
        extra_hw = [w.strip() for w in prompt.replace(",", " ").split() if len(w.strip()) >= 4]
        if lex is None:
            lex = DomainLexicon(hotwords=extra_hw)
        else:
            lex = DomainLexicon(
                hotwords=list(dict.fromkeys(lex.hotwords + extra_hw)),
                replacements=lex.replacements,
                normalize_uk_postcodes=lex.normalize_uk_postcodes,
            )

    beam_size = max(1, int(os.environ.get("ASR_BOX_BEAM_SIZE", "1")))
    res = eng.transcribe(wav, language=language or None, lexicon=lex, beam_size=beam_size)
    _STATS["requests"] += 1
    _STATS["audio_seconds"] += res.duration_s
    _STATS["compute_seconds"] += res.elapsed_s
    _STATS["latencies_ms"].append(res.elapsed_s * 1000.0)

    if response_format == "text":
        return PlainTextResponse(res.text)
    if response_format == "verbose_json":
        return JSONResponse(
            {
                "task": "transcribe",
                "language": res.language,
                "duration": res.duration_s,
                "text": res.text,
                "segments": [
                    {"id": i, "start": s.start, "end": s.end, "text": s.text}
                    for i, s in enumerate(res.segments)
                ],
                "asr_box": {"engine": res.engine, "rtf": res.rtf, "speech_ratio": res.speech_ratio},
            }
        )
    return JSONResponse({"text": res.text})
