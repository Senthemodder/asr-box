#!/usr/bin/env python3
"""asr-box Command-Line Transcriber (zero-egress CPU/GPU offline inference)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from asr_box.audio import load_audio_16k, simulate_pstn_8khz
from asr_box.engines import ASREngine
from asr_box.postproc import DomainLexicon


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="asr-box offline telephony ASR CLI")
    ap.add_argument("audio", nargs="+", help="Input audio file(s) (.wav, .mp3, .flac, .ogg)")
    ap.add_argument("--backend", default="parakeet", choices=["parakeet", "chunkformer-onnx", "whisper-turbo", "custom-ct2", "stock-whisper"])
    ap.add_argument("--model-path", default=None, help="Local ONNX or CTranslate2 model directory")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--language", default=None, help="ISO language code (e.g. en, vi)")
    ap.add_argument("--lexicon", default=None, help="Path to JSON domain lexicon (hotwords/replacements)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--beam-size", type=int, default=1, help="Beam width for Whisper / custom-ct2 decoding (e.g. 5)")
    ap.add_argument("--pstn-8khz", action="store_true", help="Degrade input through 8 kHz G.711 mu-law PSTN codec")
    ap.add_argument("--json", action="store_true", help="Output structured JSON")
    args = ap.parse_args()

    lex = DomainLexicon.from_json(args.lexicon) if args.lexicon else None
    eng = ASREngine(
        backend=args.backend,
        device=args.device,
        model_path=args.model_path,
        cpu_threads=args.threads,
        use_vad=(args.backend != "stock-whisper"),
    )

    out_rows = []
    for a in args.audio:
        p = Path(a)
        wav, _ = load_audio_16k(p)
        if args.pstn_8khz:
            wav = simulate_pstn_8khz(wav, snr_db=14.0, add_silence_hold=True)
        res = eng.transcribe(wav, language=args.language, lexicon=lex, beam_size=args.beam_size)
        rec = {
            "audio": str(p),
            "engine": res.engine,
            "language": res.language,
            "duration_s": res.duration_s,
            "elapsed_s": res.elapsed_s,
            "rtf": res.rtf,
            "speech_ratio": res.speech_ratio,
            "text": res.text,
            "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in res.segments],
        }
        out_rows.append(rec)
        if not args.json:
            print(f"[{p.name} | {res.engine} ({eng.device}) | {res.duration_s:.2f}s | RTF={res.rtf:.3f} | speech={res.speech_ratio*100:.0f}%]")
            print(f"  {res.text}")

    if args.json:
        print(json.dumps(out_rows if len(out_rows) > 1 else out_rows[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
