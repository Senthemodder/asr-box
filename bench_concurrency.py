#!/usr/bin/env python3
"""Multi-Call Live WebSocket Concurrency Stress Test (`WS /v1/audio/stream`).

Opens N simultaneous WebSocket connections against one offline `asr-box` server process,
streams real-time paced (`320 ms` / `640 ms`) ITU-T G.711 `ulaw_8k` RTP frames concurrently
with realistic call-arrival stagger, and reports exact p50/p95/p99 Chunk & EOS latencies
plus error/drop count and peak GPU VRAM under load.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import websockets

from asr_box.audio import SAMPLE_RATE, load_audio_16k
from bench_stream import _encode_ulaw_8k


def _query_gpu_vram_mb() -> Tuple[float, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        mem, util = [float(x.strip()) for x in out.split(",")[:2]]
        return mem, util
    except Exception:
        return 0.0, 0.0


async def _single_call_worker(
    worker_id: int,
    ws_url: str,
    frames: List[bytes],
    frame_s: float,
    stagger_s: float,
) -> Dict[str, Any]:
    if stagger_s > 0:
        await asyncio.sleep(stagger_s)
    chunk_lats: List[float] = []
    eos_ms = 0.0
    text = ""
    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024, open_timeout=20) as ws:
        await ws.send(json.dumps({"event": "reset"}))
        _ = json.loads(await asyncio.wait_for(ws.recv(), timeout=15.0))

        for ci, payload in enumerate(frames):
            t_frame_start = time.perf_counter()
            await ws.send(payload)
            if ci >= 1 and len(payload) == len(frames[0]):
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                ev = json.loads(raw)
                if ev.get("type") == "partial":
                    chunk_lats.append((time.perf_counter() - t_frame_start) * 1000.0)
            # Real-time pacing: wait remainder of the 320ms / 640ms RTP frame interval
            elapsed = time.perf_counter() - t_frame_start
            rem = frame_s - elapsed
            if rem > 0:
                await asyncio.sleep(rem)

        t_eos = time.perf_counter()
        await ws.send(json.dumps({"event": "eos"}))
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=15.0))
            if ev.get("type") == "final":
                eos_ms = (time.perf_counter() - t_eos) * 1000.0
                text = str(ev.get("text") or "")
                break

    return {"worker_id": worker_id, "chunk_lats": chunk_lats, "eos_ms": eos_ms, "text": text}


async def _run_tier(
    n_concurrent: int,
    ws_url: str,
    clip_frames: List[List[bytes]],
    frame_s: float,
) -> Dict[str, Any]:
    rng = random.Random(1000 + n_concurrent)
    peak_vram = 0.0
    peak_util = 0.0
    stop_poll = False

    async def _poll_gpu():
        nonlocal peak_vram, peak_util
        while not stop_poll:
            m, u = _query_gpu_vram_mb()
            if m > peak_vram:
                peak_vram = m
            if u > peak_util:
                peak_util = u
            await asyncio.sleep(0.4)

    poll_task = asyncio.create_task(_poll_gpu())
    t0 = time.perf_counter()
    try:
        tasks = [
            _single_call_worker(
                worker_id=i,
                ws_url=ws_url,
                frames=clip_frames[i % len(clip_frames)],
                frame_s=frame_s,
                stagger_s=rng.uniform(0.0, frame_s),
            )
            for i in range(n_concurrent)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        stop_poll = True
        poll_task.cancel()
        try:
            await poll_task
        except BaseException:
            pass
    wall_s = time.perf_counter() - t0

    ok = 0
    errors: List[str] = []
    all_chunk_lats: List[float] = []
    all_eos_lats: List[float] = []
    non_empty = 0
    for r in results:
        if isinstance(r, Exception):
            errors.append(f"{type(r).__name__}: {r}")
        else:
            ok += 1
            all_chunk_lats.extend(r["chunk_lats"])
            all_eos_lats.append(r["eos_ms"])
            if r["text"].strip():
                non_empty += 1

    ac = np.array(all_chunk_lats or [0.0])
    ae = np.array(all_eos_lats or [0.0])
    return {
        "concurrent_calls": n_concurrent,
        "completed_calls": ok,
        "errors": len(errors),
        "error_samples": errors[:3],
        "non_empty_transcripts": non_empty,
        "wall_s": round(wall_s, 2),
        "chunk_p50_ms": round(float(np.percentile(ac, 50)), 2),
        "chunk_p95_ms": round(float(np.percentile(ac, 95)), 2),
        "chunk_p99_ms": round(float(np.percentile(ac, 99)), 2),
        "eos_p50_ms": round(float(np.percentile(ae, 50)), 2),
        "eos_p95_ms": round(float(np.percentile(ae, 95)), 2),
        "eos_p99_ms": round(float(np.percentile(ae, 99)), 2),
        "peak_vram_mb": round(peak_vram, 1),
        "peak_gpu_util_pct": round(peak_util, 1),
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Multi-Call Simultaneous WebSocket Stress Test")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--encoding", default="ulaw_8k", choices=["pcm16_16k", "ulaw_8k"])
    ap.add_argument("--chunk-size", type=int, default=4)
    ap.add_argument("--left-context", type=int, default=64)
    ap.add_argument("--levels", default="10,25,40", help="Comma-separated simultaneous call counts")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--out-json", default="concurrency_report.json")
    args = ap.parse_args()

    manifest = Path(args.manifest)
    rows = list(csv.DictReader(open(manifest, encoding="utf-8-sig")))[:40]
    frame_ms = args.chunk_size * 80
    frame_s = frame_ms / 1000.0
    step_samp = int(SAMPLE_RATE * frame_ms / 1000)

    # Pre-encode wire frames so client CPU encoding never distorts server concurrency measurements
    clip_frames: List[List[bytes]] = []
    for r in rows:
        p = Path(r["audio_path"])
        if not p.is_absolute():
            p = manifest.parent / p
        if not p.is_file():
            continue
        wav, _ = load_audio_16k(p)
        frames: List[bytes] = []
        for pos in range(0, len(wav), step_samp):
            seg = wav[pos : pos + step_samp]
            if seg.size == 0:
                continue
            if args.encoding == "ulaw_8k":
                frames.append(_encode_ulaw_8k(seg))
            else:
                frames.append(np.clip(np.round(seg * 32767.0), -32768, 32767).astype("<i2").tobytes())
        clip_frames.append(frames)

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
    tiers: List[Dict[str, Any]] = []
    try:
        ready = False
        for _ in range(90):
            time.sleep(1.0)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=30) as r:
                    if json.loads(r.read().decode("utf-8")).get("streaming_ready"):
                        ready = True
                        break
            except Exception:
                if proc.poll() is not None:
                    log_fh.close()
                    raise RuntimeError(f"uvicorn exited early:\n{log_path.read_text(encoding='utf-8', errors='replace')}")
        if not ready:
            raise RuntimeError("Server did not become ready")

        ws_url = f"ws://127.0.0.1:{args.port}/v1/audio/stream?encoding={args.encoding}&chunk_size={args.chunk_size}&left_context={args.left_context}"
        levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
        for n_conc in levels:
            rep = asyncio.run(_run_tier(n_conc, ws_url, clip_frames, frame_s))
            tiers.append(rep)
            print(
                f"[CONCURRENCY N={n_conc:02d} | {args.encoding} {frame_ms}ms] "
                f"ok={rep['completed_calls']}/{n_conc} (err={rep['errors']}) | "
                f"chunk p50/p95={rep['chunk_p50_ms']:.1f}/{rep['chunk_p95_ms']:.1f}ms | "
                f"EOS p50/p95/p99={rep['eos_p50_ms']:.1f}/{rep['eos_p95_ms']:.1f}/{rep['eos_p99_ms']:.1f}ms | "
                f"VRAM={rep['peak_vram_mb']:.0f}MB GPU={rep['peak_gpu_util_pct']:.0f}%",
                flush=True,
            )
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
        except OSError:
            pass

    out_blob = {"encoding": args.encoding, "frame_ms": frame_ms, "tiers": tiers}
    Path(args.out_json).write_text(json.dumps(out_blob, indent=2), encoding="utf-8")
    print(f"Saved concurrency report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
