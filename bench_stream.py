#!/usr/bin/env python3
"""Reproducible End-to-End Live WebSocket Streaming Benchmark (`WS /v1/audio/stream`).

Streams real 8 kHz telephony calls over localhost WebSocket TCP in live binary frames
(`pcm16_16k`, `pcm16_8k`, or `ulaw_8k`) and measures true client-perceived:
  - p50 / p95 partial chunk latency (ms)
  - p50 / p95 End-of-Speech -> Final Transcript latency over TCP (ms)
  - 8 kHz streaming WER on speaker-disjoint unseen calls + hold-tone silence traps
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import jiwer
import numpy as np
import websockets

from asr_box.audio import SAMPLE_RATE, load_audio_16k


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", (s or "").lower())).strip()


def _encode_ulaw_8k(wav_16k: np.ndarray) -> bytes:
    """Encode 16 kHz float32 waveform to exact ITU-T G.711 mu-law 8 kHz bytes for RTP/Asterisk streaming test."""
    from scipy.signal import resample_poly

    x8 = resample_poly(wav_16k, 1, 2).astype(np.float32)
    pcm = np.clip(np.round(x8 * 32767.0), -32768, 32767).astype(np.int32)
    sign = np.where(pcm < 0, 0x80, 0x00)
    mag = np.minimum(np.abs(pcm) + 0x84, 32767)
    # Find exponent 0..7
    exp = np.zeros_like(mag)
    for e in range(7, 0, -1):
        exp = np.where((mag >= (1 << (e + 7))) & (exp == 0), e, exp)
    mant = (mag >> (exp + 3)) & 0x0F
    ulaw = (~(sign | (exp << 4) | mant)) & 0xFF
    return ulaw.astype(np.uint8).tobytes()


async def _run_ws_benchmark(
    ws_url: str,
    rows: List[Dict[str, str]],
    base_dir: Path,
    encoding: str,
    frame_ms: int,
    add_silence_clips: int,
) -> Dict[str, Any]:
    chunk_lats_client: List[float] = []
    chunk_lats_server: List[float] = []
    eos_lats_client: List[float] = []
    eos_lats_server: List[float] = []
    refs: List[str] = []
    hyps: List[str] = []
    samples: List[Dict[str, Any]] = []
    total_audio_s = 0.0

    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
        for idx, r in enumerate(rows):
            p = Path(r["audio_path"])
            if not p.is_absolute():
                p = base_dir / p
            wav, _ = load_audio_16k(p)
            dur_s = len(wav) / float(SAMPLE_RATE)
            total_audio_s += dur_s

            await ws.send(json.dumps({"event": "reset"}))
            _ = json.loads(await ws.recv())

            step_samp = int(SAMPLE_RATE * frame_ms / 1000)
            # Track exact fbank framing so we only await a partial when the server actually stepped a chunk
            # (Chunk 0 buffers the 70ms embed overlap; every subsequent full 320ms frame steps immediately!)
            chunk_idx = 0
            for pos in range(0, len(wav), step_samp):
                seg = wav[pos : pos + step_samp]
                if seg.size == 0:
                    continue
                if encoding == "ulaw_8k":
                    payload = _encode_ulaw_8k(seg)
                else:
                    payload = np.clip(np.round(seg * 32767.0), -32768, 32767).astype("<i2").tobytes()
                t_send = time.perf_counter()
                await ws.send(payload)
                expect_partial = (chunk_idx >= 1) and (seg.size == step_samp)
                chunk_idx += 1
                if expect_partial:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    ev = json.loads(raw)
                    if ev.get("type") == "partial":
                        chunk_lats_client.append((time.perf_counter() - t_send) * 1000.0)
                        chunk_lats_server.append(float(ev.get("chunk_latency_ms", 0.0)))

            # Drain any pending partial? In lockstep above, every full chunk emitted 1 partial.
            t_eos = time.perf_counter()
            await ws.send(json.dumps({"event": "eos"}))
            while True:
                ev = json.loads(await ws.recv())
                if ev.get("type") == "final":
                    eos_client_ms = (time.perf_counter() - t_eos) * 1000.0
                    eos_lats_client.append(eos_client_ms)
                    eos_lats_server.append(float(ev.get("eos_latency_ms", 0.0)))
                    hyp = str(ev.get("text") or "")
                    break

            rn, hn = _norm(r["reference"]), _norm(hyp)
            if rn:
                refs.append(rn)
                hyps.append(hn)
            if len(samples) < 6:
                samples.append(
                    {
                        "id": r["id"],
                        "duration_s": round(dur_s, 2),
                        "eos_client_ms": round(eos_client_ms, 2),
                        "ref": r["reference"],
                        "hyp": hyp,
                    }
                )

        # Hold-tone silence traps over real WebSocket!
        trap_halluc = 0
        for si in range(add_silence_clips):
            rng = np.random.default_rng(9000 + si)
            n = 6 * SAMPLE_RATE
            t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
            wav_sil = (
                0.018 * np.sin(2.0 * np.pi * 440.0 * t) * ((t % 2.0) < 0.6).astype(np.float32)
                + 0.004 * rng.standard_normal(n).astype(np.float32)
            ).astype(np.float32)
            await ws.send(json.dumps({"event": "reset"}))
            _ = json.loads(await ws.recv())
            step_samp = int(SAMPLE_RATE * frame_ms / 1000)
            for ci, pos in enumerate(range(0, len(wav_sil), step_samp)):
                seg = wav_sil[pos : pos + step_samp]
                payload = _encode_ulaw_8k(seg) if encoding == "ulaw_8k" else np.clip(np.round(seg * 32767.0), -32768, 32767).astype("<i2").tobytes()
                await ws.send(payload)
                if ci >= 1 and seg.size == step_samp:
                    await asyncio.wait_for(ws.recv(), timeout=5.0)
            await ws.send(json.dumps({"event": "eos"}))
            while True:
                ev = json.loads(await ws.recv())
                if ev.get("type") == "final":
                    if str(ev.get("text") or "").strip():
                        trap_halluc += 1
                    break

    wer = float(jiwer.wer(refs, hyps)) if refs else None
    arr_cc = np.array(chunk_lats_client or [0.0])
    arr_cs = np.array(chunk_lats_server or [0.0])
    arr_ec = np.array(eos_lats_client or [0.0])
    arr_es = np.array(eos_lats_server or [0.0])

    return {
        "encoding": encoding,
        "frame_ms": frame_ms,
        "num_clips": len(rows),
        "total_audio_s": round(total_audio_s, 2),
        "wer": round(wer, 4) if wer is not None else None,
        "wer_pct": f"{wer*100:.2f}%" if wer is not None else "n/a",
        "chunk_client_p50_ms": round(float(np.percentile(arr_cc, 50)), 2),
        "chunk_client_p95_ms": round(float(np.percentile(arr_cc, 95)), 2),
        "chunk_server_p50_ms": round(float(np.percentile(arr_cs, 50)), 2),
        "eos_client_p50_ms": round(float(np.percentile(arr_ec, 50)), 2),
        "eos_client_p95_ms": round(float(np.percentile(arr_ec, 95)), 2),
        "eos_server_p50_ms": round(float(np.percentile(arr_es, 50)), 2),
        "silence_traps": add_silence_clips,
        "silence_hallucinations": trap_halluc,
        "samples": samples,
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Live WebSocket (<200ms) Streaming ASR Benchmark")
    ap.add_argument("--manifest", required=True, help="CSV manifest (id,audio_path,reference,language)")
    ap.add_argument("--model-path", required=True, help="Local ChunkFormer-RNNT directory")
    ap.add_argument("--encoding", default="pcm16_16k", choices=["pcm16_16k", "ulaw_8k"])
    ap.add_argument("--chunk-size", type=int, default=4, help="Encoder frames per step (4 = 320ms, 8 = 640ms)")
    ap.add_argument("--left-context", type=int, default=64)
    ap.add_argument("--max-clips", type=int, default=200)
    ap.add_argument("--add-silence-clips", type=int, default=3)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--out-json", default="stream_report.json")
    args = ap.parse_args()

    manifest = Path(args.manifest)
    with open(manifest, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.max_clips > 0:
        rows = rows[: args.max_clips]

    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "ASR_BOX_STREAM_ONLY": "1",
            "ASR_BOX_STREAM_MODEL_PATH": str(args.model_path),
            "ASR_BOX_DEVICE": args.device,
            "ASR_BOX_THREADS": str(args.threads),
        }
    )
    log_path = Path(args.out_json).with_suffix(".server.log")
    log_fh = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "asr_box.server:app", "--host", "127.0.0.1", "--port", str(args.port), "--log-level", "warning"],
        env=env,
        stdout=log_fh,
        stderr=log_fh,
    )
    try:
        ready = False
        for _ in range(90):
            time.sleep(1.0)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=30) as r:
                    h = json.loads(r.read().decode("utf-8"))
                    if h.get("streaming_ready"):
                        ready = True
                        break
            except Exception:
                if proc.poll() is not None:
                    log_fh.close()
                    err_txt = log_path.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"uvicorn exited early: {err_txt}")
        if not ready:
            log_fh.close()
            err_txt = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"Streaming server did not become ready. Log:\n{err_txt}")

        frame_ms = args.chunk_size * 80  # 80ms per ChunkFormer encoder frame (subsampling=8)
        ws_url = f"ws://127.0.0.1:{args.port}/v1/audio/stream?encoding={args.encoding}&chunk_size={args.chunk_size}&left_context={args.left_context}"
        try:
            rep = asyncio.run(
                _run_ws_benchmark(
                    ws_url=ws_url,
                    rows=rows,
                    base_dir=manifest.parent,
                    encoding=args.encoding,
                    frame_ms=frame_ms,
                    add_silence_clips=args.add_silence_clips,
                )
            )
        except Exception:
            log_fh.flush()
            try:
                err_txt = log_path.read_text(encoding="utf-8", errors="replace")
                if err_txt.strip():
                    print("=== SERVER LOG ===\n" + err_txt, file=sys.stderr, flush=True)
            except Exception:
                pass
            raise
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()
        try:
            log_fh.close()
        except Exception:
            pass
        try:
            log_path.unlink(missing_ok=True)
        except Exception:
            pass

    Path(args.out_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 78)
    print(f"ASR-BOX LIVE WEBSOCKET STREAMING BENCHMARK ({args.encoding}, chunk={args.chunk_size}x80ms={frame_ms}ms)")
    print(f"  Clips           : {rep['num_clips']} speech ({rep['total_audio_s']:.1f}s) + {rep['silence_traps']} hold-tone traps")
    print(f"  8 kHz Stream WER: {rep['wer_pct']}")
    print(f"  Chunk Latency   : p50={rep['chunk_client_p50_ms']:.1f} ms | p95={rep['chunk_client_p95_ms']:.1f} ms (end-to-end TCP)")
    print(f"  EOS -> Final    : p50={rep['eos_client_p50_ms']:.1f} ms | p95={rep['eos_client_p95_ms']:.1f} ms (end-to-end TCP)")
    print(f"  Silence Traps   : {rep['silence_hallucinations']}/{rep['silence_traps']} hallucinated")
    print(f"  Saved           : {args.out_json}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
