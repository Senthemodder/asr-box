"""Drop-in OpenAI-compatible offline ASR + Symbolic Decision HTTP/WebSocket server."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from . import __version__
from .audio import decode_pcm_chunk, load_audio_16k, load_audio_channels_16k
from .engines import ASREngine
from .itn import apply_telephony_itn
from .postproc import DomainLexicon
from .rules import RulebookRegistry

_ENGINE: Optional[ASREngine] = None
_STREAM_ENGINE: Optional[Any] = None
_DECISION_ENGINE: Optional[Any] = None
_LEXICON: Optional[DomainLexicon] = None
_RULES_FALLBACK: Optional[RulebookRegistry] = None
_ENGINE_LOCK = threading.Lock()
_STREAM_LOCK = threading.Lock()
_DECISION_LOCK = threading.Lock()
_STATS: Dict[str, Any] = {
    "started_at": time.time(),
    "requests": 0,
    "stream_turns": 0,
    "decision_calls": 0,
    "audio_seconds": 0.0,
    "compute_seconds": 0.0,
    "latencies_ms": deque(maxlen=500),
    "stream_eos_latencies_ms": deque(maxlen=500),
    "decision_latencies_ms": deque(maxlen=500),
}


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Pre-warm configured engines once on startup so first live call has zero cold-start jitter
    if os.environ.get("ASR_BOX_STREAM_MODEL_PATH"):
        _get_stream_engine()
    if os.environ.get("ASR_BOX_DECISION_MODEL_PATH"):
        _get_decision_engine()
    if os.environ.get("ASR_BOX_STREAM_ONLY", "0") != "1" and os.environ.get("ASR_BOX_PRELOAD_BATCH", "0") == "1":
        _get_engine()
    yield


app = FastAPI(
    title="asr-box",
    version=__version__,
    description="Zero-egress commercial-clean offline telephony ASR & Symbolic Decision Engine",
    lifespan=_lifespan,
)


def _get_stream_engine() -> Any:
    global _STREAM_ENGINE
    if _STREAM_ENGINE is None:
        with _STREAM_LOCK:
            if _STREAM_ENGINE is None:
                stream_path = os.environ.get("ASR_BOX_STREAM_MODEL_PATH") or ""
                if not stream_path:
                    raise RuntimeError("Set ASR_BOX_STREAM_MODEL_PATH to a ChunkFormer-RNNT (PyTorch or INT8 ONNX) directory for WS /v1/audio/stream")
                from .streaming import load_streaming_engine

                dev = os.environ.get("ASR_BOX_STREAM_DEVICE", os.environ.get("ASR_BOX_DEVICE", "auto"))
                threads = int(os.environ.get("ASR_BOX_CPU_THREADS", os.environ.get("ASR_BOX_THREADS", "4")))
                _STREAM_ENGINE = load_streaming_engine(model_path=stream_path, device=dev, cpu_threads=threads)
    return _STREAM_ENGINE


def _get_decision_engine(optional: bool = False) -> Optional[Any]:
    global _DECISION_ENGINE
    if _DECISION_ENGINE is None:
        dec_path = os.environ.get("ASR_BOX_DECISION_MODEL_PATH") or ""
        if not dec_path:
            if optional:
                return None
            raise RuntimeError("Set ASR_BOX_DECISION_MODEL_PATH to an exported INT8 ONNX decision router directory")
        with _DECISION_LOCK:
            if _DECISION_ENGINE is None:
                from .decision import SymbolicDecisionEngine

                base_threads = int(os.environ.get("ASR_BOX_CPU_THREADS", os.environ.get("ASR_BOX_THREADS", "4")))
                dec_threads = int(os.environ.get("ASR_BOX_DECISION_THREADS", str(min(2, max(1, base_threads)))))
                rules_dir = os.environ.get("ASR_BOX_RULES_DIR") or None
                _DECISION_ENGINE = SymbolicDecisionEngine(
                    model_dir=dec_path,
                    rules_dir=rules_dir,
                    cpu_threads=dec_threads,
                )
    return _DECISION_ENGINE


def _get_rules_registry() -> RulebookRegistry:
    global _RULES_FALLBACK
    de = _get_decision_engine(optional=True)
    if de is not None:
        return de.rules
    if _RULES_FALLBACK is None:
        _RULES_FALLBACK = RulebookRegistry(os.environ.get("ASR_BOX_RULES_DIR") or None)
    return _RULES_FALLBACK


def _get_engine() -> ASREngine:
    global _ENGINE, _LEXICON
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                backend = os.environ.get("ASR_BOX_BACKEND", "parakeet")
                device = os.environ.get("ASR_BOX_DEVICE", "auto")
                compute_type = os.environ.get("ASR_BOX_COMPUTE_TYPE", "int8")
                model_path = os.environ.get("ASR_BOX_MODEL_PATH") or None
                threads = int(os.environ.get("ASR_BOX_CPU_THREADS", os.environ.get("ASR_BOX_THREADS", "4")))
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
    stream_path = os.environ.get("ASR_BOX_STREAM_MODEL_PATH") or ""
    dec_eng = _get_decision_engine(optional=True)
    presets = [p["preset"] for p in _get_rules_registry().list_presets()]
    dec_info = {
        "decision_ready": bool(dec_eng is not None),
        "decision_presets": presets,
        "decision_model_mb": getattr(dec_eng, "model_size_mb", 0.0) if dec_eng is not None else 0.0,
    }
    batch_only_stream = os.environ.get("ASR_BOX_STREAM_ONLY", "0") == "1"
    if batch_only_stream and stream_path:
        se = _get_stream_engine()
        return {
            "status": "ok",
            "version": __version__,
            "backend": "chunkformer-rnnt-stream",
            "device": se.device,
            "streaming_ready": True,
            **dec_info,
            "offline_mode": os.environ.get("HF_HUB_OFFLINE", "0") == "1",
            "commercial_license": "MIT / Apache-2.0 / CC-BY-4.0 (0 AGPL)",
        }
    eng = _get_engine()
    if stream_path and _STREAM_ENGINE is None:
        _get_stream_engine()
    return {
        "status": "ok",
        "version": __version__,
        "backend": eng.backend,
        "device": eng.device,
        "streaming_ready": bool(_STREAM_ENGINE is not None),
        **dec_info,
        "offline_mode": os.environ.get("HF_HUB_OFFLINE", "0") == "1",
        "commercial_license": "MIT / Apache-2.0 / CC-BY-4.0 (0 AGPL)",
    }


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    lats: Deque[float] = _STATS["latencies_ms"]
    arr = np.array(list(lats), dtype=np.float64) if lats else np.array([0.0])
    slats: Deque[float] = _STATS["stream_eos_latencies_ms"]
    sarr = np.array(list(slats), dtype=np.float64) if slats else np.array([0.0])
    dlats: Deque[float] = _STATS["decision_latencies_ms"]
    darr = np.array(list(dlats), dtype=np.float64) if dlats else np.array([0.0])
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
        "stream_turns": int(_STATS["stream_turns"]),
        "stream_eos_p50_ms": round(float(np.percentile(sarr, 50)), 1),
        "stream_eos_p95_ms": round(float(np.percentile(sarr, 95)), 1),
        "decision_calls": int(_STATS["decision_calls"]),
        "decision_p50_ms": round(float(np.percentile(darr, 50)), 2),
        "decision_p95_ms": round(float(np.percentile(darr, 95)), 2),
        "peak_rss_mb": rss_mb,
    }


@app.get("/v1/presets")
def list_decision_presets() -> Dict[str, Any]:
    """List plug-and-play YAML decision rulebooks loaded from `rules/`."""
    return {"presets": _get_rules_registry().list_presets()}


@app.post("/v1/decide")
async def decide_text(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
    """Run zero-PyTorch INT8 ONNX Symbolic Decision Router + Deterministic YAML CPU Interpreter."""
    de = _get_decision_engine(optional=True)
    if de is None:
        raise HTTPException(
            status_code=503,
            detail="Decision engine disabled. Set ASR_BOX_DECISION_MODEL_PATH to an INT8 ONNX router directory.",
        )
    text = str(payload.get("text") or "")
    preset = str(payload.get("preset") or "clinic")
    use_itn = bool(payload.get("itn", True))
    if use_itn and text.strip():
        text = apply_telephony_itn(text)
    try:
        res = await asyncio.to_thread(de.decide, text, preset)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _STATS["decision_calls"] += 1
    _STATS["decision_latencies_ms"].append(res["timings_ms"]["decision_total_ms"])
    return JSONResponse(res)


@app.get("/demo", response_class=HTMLResponse)
def demo_console() -> HTMLResponse:
    """Zero-CDN airgapped browser pitch console (Live Mic WS + Symbolic Decision + Stereo QA)."""
    html_path = Path(__file__).with_name("demo.html")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/v1/audio/transcriptions")
async def transcribe_openai_compat(
    file: UploadFile = File(...),
    model: str = Form(default="asr-box"),
    language: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    itn: bool = Form(default=False),
    diarize: bool = Form(default=False),
    decide: bool = Form(default=False),
    preset: str = Form(default="clinic"),
):
    """Drop-in replacement for OpenAI `POST /v1/audio/transcriptions` with optional ITN, Stereo SIP diarization & Decision AI."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    try:
        if diarize:
            channels, _ = load_audio_channels_16k(raw)
        else:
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
    if diarize:
        res = eng.transcribe_diarized(channels, language=language or None, lexicon=lex, beam_size=beam_size, apply_itn=itn)
    else:
        res = eng.transcribe(wav, language=language or None, lexicon=lex, beam_size=beam_size, apply_itn=itn)
    _STATS["requests"] += 1
    _STATS["audio_seconds"] += res.duration_s
    _STATS["compute_seconds"] += res.elapsed_s
    _STATS["latencies_ms"].append(res.elapsed_s * 1000.0)

    decision_obj: Optional[Dict[str, Any]] = None
    if decide:
        de = _get_decision_engine(optional=True)
        if de is not None:
            # For stereo SIP calls, route decision on caller turns when present, otherwise full transcript
            caller_text = " ".join(s.text for s in res.segments if s.speaker == "caller").strip()
            target_text = caller_text or res.text
            decision_obj = await asyncio.to_thread(de.decide, target_text, preset)
            _STATS["decision_calls"] += 1
            _STATS["decision_latencies_ms"].append(decision_obj["timings_ms"]["decision_total_ms"])

    if response_format == "text":
        return PlainTextResponse(res.text)
    if response_format == "verbose_json":
        body: Dict[str, Any] = {
            "task": "transcribe",
            "language": res.language,
            "duration": res.duration_s,
            "text": res.text,
            "segments": [
                {
                    "id": i,
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    **({"speaker": s.speaker} if s.speaker else {}),
                }
                for i, s in enumerate(res.segments)
            ],
            "asr_box": {
                "engine": res.engine,
                "rtf": res.rtf,
                "speech_ratio": res.speech_ratio,
                "itn": itn,
                **res.meta,
            },
        }
        if decision_obj is not None:
            body["decision"] = decision_obj
        return JSONResponse(body)
    resp: Dict[str, Any] = {"text": res.text}
    if decision_obj is not None:
        resp["decision"] = decision_obj
    return JSONResponse(resp)


@app.websocket("/v1/audio/stream")
async def stream_telephony_ws(
    ws: WebSocket,
    encoding: str = "pcm16_16k",
    chunk_size: int = 4,
    left_context: int = 64,
    itn: bool = False,
    decide: bool = False,
    preset: str = "clinic",
):
    """Low-latency (<60ms EOS) stateful streaming WebSocket with optional inline Symbolic Decision AI.

    Client sends:
      - Binary frames: raw PCM16 (`pcm16_16k`, `pcm16_8k`) or ITU-T G.711 mu-law (`ulaw_8k`) bytes
      - Text JSON: `{"event": "eos"}` to flush & receive final transcript (+ optional `decision`), `{"event": "reset"}`
    Server emits JSON:
      - `{"type": "partial", "text": ..., "delta": ..., "chunk_latency_ms": ..., "audio_s": ...}`
      - `{"type": "final", "text": ..., "eos_latency_ms": ..., "audio_s": ..., "decision": {...}, "total_voice_to_action_ms": ...}`
    """
    await ws.accept()
    try:
        se = _get_stream_engine()
    except Exception as exc:
        await ws.send_json({"type": "error", "detail": str(exc)})
        await ws.close(code=1011)
        return

    dec_eng = _get_decision_engine(optional=True) if decide else None

    session = se.create_session(
        chunk_size=chunk_size,
        left_context_size=left_context,
        right_context_size=0,
        lexicon=_LEXICON,
        apply_itn=itn,
    )
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            raw_bytes = msg.get("bytes")
            if raw_bytes is not None:
                def _process_chunk(payload: bytes):
                    wav_16k = decode_pcm_chunk(payload, encoding=encoding)
                    return session.push_audio(wav_16k)

                ev = await asyncio.to_thread(_process_chunk, raw_bytes)
                if ev is not None:
                    await ws.send_json(
                        {
                            "type": "partial",
                            "text": ev.text,
                            "delta": ev.delta,
                            "chunk_latency_ms": ev.latency_ms,
                            "audio_s": ev.audio_s,
                        }
                    )
                continue

            raw_text = msg.get("text")
            if raw_text:
                try:
                    cmd = json.loads(raw_text)
                except Exception:
                    cmd = {"event": raw_text.strip().lower()}
                ev_name = str(cmd.get("event") or "").lower()
                if ev_name in ("eos", "end", "finalize"):
                    fin = await asyncio.to_thread(session.finalize, True)
                    _STATS["stream_turns"] += 1
                    _STATS["stream_eos_latencies_ms"].append(fin.latency_ms)
                    out_payload: Dict[str, Any] = {
                        "type": "final",
                        "text": fin.text,
                        "delta": fin.delta,
                        "eos_latency_ms": fin.latency_ms,
                        "audio_s": fin.audio_s,
                    }
                    if dec_eng is not None:
                        dec = await asyncio.to_thread(dec_eng.decide, fin.text, preset)
                        _STATS["decision_calls"] += 1
                        _STATS["decision_latencies_ms"].append(dec["timings_ms"]["decision_total_ms"])
                        out_payload["decision"] = dec
                        out_payload["total_voice_to_action_ms"] = round(
                            fin.latency_ms + dec["timings_ms"]["decision_total_ms"], 2
                        )
                    await ws.send_json(out_payload)
                elif ev_name == "reset":
                    session.reset()
                    await ws.send_json({"type": "ready"})
    except WebSocketDisconnect:
        return
