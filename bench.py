#!/usr/bin/env python3
"""asr-box Side-by-Side Benchmark & Self-Verifiable Showcase Generator (`report.html` + `report.json`).

Compares Stock Whisper (raw, no VAD) vs `asr-box` (Silero VAD + Parakeet-TDT-0.6B-v3 / Whisper-Turbo INT8)
on real or 8 kHz G.711 PSTN-degraded audio clips and computes exact Hetzner GEX44 vs cloud API ROI.

Examples:
    python bench.py --manifest data/manifest.csv --backend parakeet --pstn-8khz
    python bench.py --audio-dir ./my_calls --backend whisper-turbo --language vi
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import jiwer
import numpy as np

from asr_box.audio import SAMPLE_RATE, load_audio_16k, simulate_pstn_8khz
from asr_box.engines import ASREngine
from asr_box.postproc import DomainLexicon, is_known_hallucination

CLOUD_RATES_PER_MIN = {
    "OpenAI Whisper API": 0.0060,
    "AssemblyAI Universal": 0.0062,
    "Deepgram Nova Streaming": 0.0077,
    "Speechmatics": 0.0133,
    "Google Chirp 2": 0.0160,
}
HETZNER_GEX44_MONTHLY_USD = 199.0  # EUR 184/mo (RTX 4000 SFF Ada 20 GB)


def _norm_for_wer(text: str) -> str:
    t = (text or "").lower().strip()
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _load_items(manifest: Optional[Path], audio_dir: Optional[Path], max_clips: int) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    if manifest is not None:
        base = manifest.parent
        with open(manifest, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                p = Path(row["audio_path"])
                if not p.is_absolute():
                    p = base / p
                items.append(
                    {
                        "id": str(row.get("id") or p.stem),
                        "audio_path": str(p),
                        "reference": str(row.get("reference") or row.get("text") or ""),
                        "language": str(row.get("language") or ""),
                    }
                )
    elif audio_dir is not None:
        for p in sorted(audio_dir.iterdir()):
            if p.suffix.lower() in (".wav", ".flac", ".ogg", ".mp3"):
                items.append({"id": p.stem, "audio_path": str(p), "reference": "", "language": ""})
    else:
        raise ValueError("Provide --manifest <csv> or --audio-dir <folder>")
    return items[:max_clips] if max_clips > 0 else items


def _build_cost_table(rtfx: float) -> List[Dict[str, Any]]:
    # Effective single-GPU capacity at 50% duty factor for burst headroom
    max_mins_per_month_per_gpu = max(1.0, rtfx * 43200.0 * 0.50)
    rows = []
    for vol_k in (250, 500, 1000, 2000):
        vol = vol_k * 1000
        gpus_needed = max(1, int(np.ceil(vol / max_mins_per_month_per_gpu)))
        gpu_cost = gpus_needed * HETZNER_GEX44_MONTHLY_USD
        entry: Dict[str, Any] = {
            "monthly_minutes": vol,
            "gex44_nodes": gpus_needed,
            "asr_box_infra_usd": round(gpu_cost, 2),
            "asr_box_per_min_usd": round(gpu_cost / vol, 5),
            "savings_vs_cloud_usd": {},
        }
        for name, rate in CLOUD_RATES_PER_MIN.items():
            cloud_bill = vol * rate
            entry["savings_vs_cloud_usd"][name] = round(cloud_bill - gpu_cost, 2)
        rows.append(entry)
    return rows


def _render_html(report: Dict[str, Any]) -> str:
    s = report["summary"]
    rows_html = []
    for r in report["clips"][:30]:
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(r['id'])}</code><br><small>{r['duration_s']:.1f}s</small></td>"
            f"<td>{html.escape(r['reference'])}</td>"
            f"<td>{html.escape(r['stock_text'])}<br><small>WER: {r.get('stock_wer_str', 'n/a')} | RTF: {r['stock_rtf']:.3f}</small></td>"
            f"<td><b>{html.escape(r['box_text'])}</b><br><small>WER: {r.get('box_wer_str', 'n/a')} | RTF: {r['box_rtf']:.3f}</small></td>"
            "</tr>"
        )
    cost_rows = []
    for c in report["cost_comparison"]:
        sv = c["savings_vs_cloud_usd"]
        cost_rows.append(
            "<tr>"
            f"<td>{c['monthly_minutes']:,} min/mo</td>"
            f"<td>{c['gex44_nodes']}x GEX44 (${c['asr_box_infra_usd']:,.0f}/mo)</td>"
            f"<td>${c['asr_box_per_min_usd']:.5f}/min</td>"
            f"<td>+${sv['OpenAI Whisper API']:,.0f}/mo</td>"
            f"<td>+${sv['Deepgram Nova Streaming']:,.0f}/mo</td>"
            f"<td>+${sv['Google Chirp 2']:,.0f}/mo</td>"
            "</tr>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>asr-box Benchmark Report</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1180px;margin:28px auto;padding:0 18px;color:#111;background:#fafafa}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px}}
.card .k{{font-size:12px;color:#666;text-transform:uppercase}}.card .v{{font-size:24px;font-weight:700;margin-top:4px}}
table{{width:100%;border-collapse:collapse;background:#fff;margin:16px 0;font-size:13px}}
th,td{{border:1px solid #e2e2e2;padding:8px 10px;text-align:left;vertical-align:top}}
th{{background:#f2f4f7}}
</style></head><body>
<h1>asr-box Offline Benchmark Report</h1>
<p>Backend: <code>{html.escape(s['box_backend'])}</code> ({html.escape(s['device'])}) vs Stock Whisper (no VAD) | PSTN 8 kHz simulation: <code>{s['simulate_pstn']}</code> | Clips: <code>{s['num_clips']}</code> ({s['total_audio_s']:.1f}s)</p>
<div class="grid">
  <div class="card"><div class="k">Stock Whisper WER</div><div class="v">{s['stock_wer_pct']}</div></div>
  <div class="card"><div class="k">asr-box WER</div><div class="v">{s['box_wer_pct']}</div></div>
  <div class="card"><div class="k">asr-box Speed</div><div class="v">{s['box_rtfx']:.1f}x RT</div></div>
  <div class="card"><div class="k">Silence Hallucinations</div><div class="v">{s['stock_hallucinations']} &rarr; {s['box_hallucinations']}</div></div>
</div>
<h2>Monthly Infrastructure Cost vs Cloud APIs (Hetzner GEX44 €184/mo)</h2>
<table><tr><th>Volume</th><th>asr-box Hardware</th><th>Effective $/min</th><th>Savings vs OpenAI</th><th>Savings vs Deepgram</th><th>Savings vs Google Chirp 2</th></tr>
{"".join(cost_rows)}</table>
<h2>Clip-by-Clip Side-by-Side</h2>
<table><tr><th>Clip</th><th>Reference</th><th>Stock Whisper (Raw)</th><th>asr-box ({html.escape(s['box_backend'])})</th></tr>
{"".join(rows_html)}</table>
</body></html>"""


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="asr-box side-by-side offline telephony benchmark")
    ap.add_argument("--manifest", default=None, help="CSV with columns: id,audio_path,reference[,language]")
    ap.add_argument("--audio-dir", default=None, help="Folder of .wav/.mp3/.flac files")
    ap.add_argument("--backend", default="parakeet", choices=["parakeet", "whisper-turbo", "custom-ct2"])
    ap.add_argument("--model-path", default=None, help="Optional local ONNX or fine-tuned CTranslate2 directory")
    ap.add_argument("--stock-model", default=None, help="Optional local CTranslate2 baseline model path")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--language", default=None, help="Force ISO language code (e.g. en, vi)")
    ap.add_argument("--lexicon", default=None, help="Optional JSON domain hotwords/replacements file")
    ap.add_argument("--pstn-8khz", action="store_true", help="Degrade input to 8 kHz G.711 mu-law + noise + hold tone")
    ap.add_argument("--snr-db", type=float, default=14.0)
    ap.add_argument("--add-silence-clips", type=int, default=3, help="Append synthetic pure-silence/hold-tone clips to test hallucination resistance")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--beam-size", type=int, default=1, help="Beam width for Whisper / custom-ct2 decoding (5 = highest accuracy)")
    ap.add_argument("--compute-type", default="int8", choices=["int8", "float16"], help="CTranslate2 compute precision (int8 = int8_float16 on CUDA)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", default="report.json")
    ap.add_argument("--out-html", default="report.html")
    args = ap.parse_args()

    items = _load_items(
        Path(args.manifest) if args.manifest else None,
        Path(args.audio_dir) if args.audio_dir else None,
        args.max_clips,
    )
    lexicon = DomainLexicon.from_json(args.lexicon) if args.lexicon else None

    stock_eng = ASREngine(backend="stock-whisper", device=args.device, model_path=args.stock_model, cpu_threads=args.threads, use_vad=False)
    box_eng = ASREngine(backend=args.backend, device=args.device, compute_type=args.compute_type, model_path=args.model_path, cpu_threads=args.threads, use_vad=True)

    clip_rows: List[Dict[str, Any]] = []
    refs_all, stock_all, box_all = [], [], []
    tot_audio, tot_stock_s, tot_box_s = 0.0, 0.0, 0.0
    stock_halluc, box_halluc = 0, 0

    for idx, it in enumerate(items):
        wav, _ = load_audio_16k(it["audio_path"])
        if args.pstn_8khz:
            wav = simulate_pstn_8khz(wav, snr_db=args.snr_db, add_silence_hold=True, seed=100 + idx)
        lang = args.language or (it["language"] or None)
        r_stock = stock_eng.transcribe(wav, language=lang, beam_size=args.beam_size)
        r_box = box_eng.transcribe(wav, language=lang, lexicon=lexicon, beam_size=args.beam_size)

        tot_audio += r_box.duration_s
        tot_stock_s += r_stock.elapsed_s
        tot_box_s += r_box.elapsed_s

        ref_n = _norm_for_wer(it["reference"])
        st_n = _norm_for_wer(r_stock.text)
        bx_n = _norm_for_wer(r_box.text)
        row: Dict[str, Any] = {
            "id": it["id"],
            "duration_s": r_box.duration_s,
            "reference": it["reference"],
            "stock_text": r_stock.text,
            "box_text": r_box.text,
            "stock_rtf": r_stock.rtf,
            "box_rtf": r_box.rtf,
            "speech_ratio": r_box.speech_ratio,
        }
        if ref_n:
            refs_all.append(ref_n)
            stock_all.append(st_n)
            box_all.append(bx_n)
            sw = float(jiwer.wer(ref_n, st_n))
            bw = float(jiwer.wer(ref_n, bx_n))
            row["stock_wer"] = round(sw, 4)
            row["box_wer"] = round(bw, 4)
            row["stock_wer_str"] = f"{sw*100:.1f}%"
            row["box_wer_str"] = f"{bw*100:.1f}%"
        clip_rows.append(row)

    # Pure silence + PSTN hold-tone hallucination traps (empty ground truth!)
    for si in range(args.add_silence_clips):
        rng = np.random.default_rng(9000 + si)
        n_samp = int(6.0 * SAMPLE_RATE)
        t = np.arange(n_samp, dtype=np.float32) / float(SAMPLE_RATE)
        wav_sil = (
            0.018 * np.sin(2.0 * np.pi * 440.0 * t) * ((t % 2.0) < 0.6).astype(np.float32)
            + 0.004 * rng.standard_normal(n_samp).astype(np.float32)
        ).astype(np.float32)
        r_stock = stock_eng.transcribe(wav_sil, language=args.language)
        r_box = box_eng.transcribe(wav_sil, language=args.language, lexicon=lexicon)
        if len(r_stock.text.strip()) > 0 or is_known_hallucination(r_stock.text):
            stock_halluc += 1
        if len(r_box.text.strip()) > 0:
            box_halluc += 1
        clip_rows.append(
            {
                "id": f"silence_hold_trap_{si+1}",
                "duration_s": 6.0,
                "reference": "[SILENCE / HOLD TONE]",
                "stock_text": r_stock.text or "(clean empty)",
                "box_text": r_box.text or "(clean empty)",
                "stock_rtf": r_stock.rtf,
                "box_rtf": r_box.rtf,
                "speech_ratio": r_box.speech_ratio,
                "stock_wer_str": "HALLUCINATED" if r_stock.text.strip() else "CLEAN",
                "box_wer_str": "HALLUCINATED" if r_box.text.strip() else "CLEAN",
            }
        )

    stock_wer = float(jiwer.wer(refs_all, stock_all)) if refs_all else None
    box_wer = float(jiwer.wer(refs_all, box_all)) if refs_all else None
    box_rtfx = tot_audio / max(tot_box_s, 1e-6)
    stock_rtfx = tot_audio / max(tot_stock_s, 1e-6)

    summary = {
        "box_backend": args.backend,
        "device": box_eng.device,
        "simulate_pstn": bool(args.pstn_8khz),
        "snr_db": args.snr_db if args.pstn_8khz else None,
        "num_clips": len(items),
        "silence_traps": args.add_silence_clips,
        "total_audio_s": round(tot_audio, 2),
        "stock_wer": round(stock_wer, 4) if stock_wer is not None else None,
        "box_wer": round(box_wer, 4) if box_wer is not None else None,
        "stock_wer_pct": f"{stock_wer*100:.2f}%" if stock_wer is not None else "n/a",
        "box_wer_pct": f"{box_wer*100:.2f}%" if box_wer is not None else "n/a",
        "wer_delta_bps": round((box_wer - stock_wer) * 10000.0, 1) if (stock_wer is not None and box_wer is not None) else None,
        "stock_rtfx": round(stock_rtfx, 2),
        "box_rtfx": round(box_rtfx, 2),
        "stock_hallucinations": stock_halluc,
        "box_hallucinations": box_halluc,
    }
    report = {
        "summary": summary,
        "cost_comparison": _build_cost_table(box_rtfx),
        "clips": clip_rows,
    }
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.out_html).write_text(_render_html(report), encoding="utf-8")

    print("=" * 78)
    print(f"ASR-BOX BENCHMARK | {args.backend} ({box_eng.device}) vs Stock Whisper | PSTN8k={args.pstn_8khz}")
    print(f"  Clips : {len(items)} speech ({tot_audio:.1f}s) + {args.add_silence_clips} silence/hold traps")
    print(f"  WER   : Stock={summary['stock_wer_pct']}  ->  asr-box={summary['box_wer_pct']}  (delta={summary['wer_delta_bps']} bps)")
    print(f"  Speed : Stock={stock_rtfx:.1f}x RT  |  asr-box={box_rtfx:.1f}x RT")
    print(f"  Traps : Silence hallucinations {stock_halluc}/{args.add_silence_clips} -> {box_halluc}/{args.add_silence_clips}")
    c500 = report["cost_comparison"][1]
    print(f"  ROI   : 500k min/mo -> ${c500['asr_box_infra_usd']:.0f}/mo GEX44 (${c500['asr_box_per_min_usd']:.5f}/min) vs OpenAI +${c500['savings_vs_cloud_usd']['OpenAI Whisper API']:,.0f}/mo saved")
    print(f"  Saved : {args.out_json} & {args.out_html}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
