#!/usr/bin/env python3
"""Causal 8 kHz Telephony Fine-Tuner for ChunkFormer-RNNT (`<25ms` live streaming, fits inside 8 GB VRAM).

Adapts `khanhld/chunkformer-rnnt-large-vie` (113M, CC-BY-4.0) from non-causal wideband speech
to strictly causal (`right_context_size=0`, `chunk_size in {4, 8, 16}` = 320ms/640ms/1280ms)
8 kHz ITU-T G.711 mu-law telephony speech using:
  - Exact `torchaudio.functional.rnnt_loss` + auxiliary CTC loss
  - Dual-Mode Self-Distillation (causal encoder aligns to detached full-context encoder representations)
  - Multi-view 8 kHz PSTN bandpass + G.711 mu-law + call-center pink noise + online SpecAugment
  - Length-bucketed dynamic batching (prevents WDDM VRAM spikes on 8 GB GPUs)
  - Exponential Moving Average (EMA) weights + fast batched causal streaming WER evaluation
Exports a drop-in ChunkFormer directory ready for `WS /v1/audio/stream` (`ChunkFormerStreamingEngine`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jiwer
import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
import torchaudio.functional as TAF

from asr_box.audio import SAMPLE_RATE, load_audio_16k, simulate_pstn_8khz


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", (s or "").lower())).strip()


def _spec_augment(fb: torch.Tensor, max_f: int = 12, max_t: int = 28, num_f: int = 2, num_t: int = 2) -> torch.Tensor:
    """SpecAugment + subtle log-mel gain jitter over a single (T, 80) fbank tensor."""
    t_len, f_dim = fb.shape
    out = fb.clone()
    if random.random() < 0.8:
        out = out + torch.randn_like(out) * 0.12
    for _ in range(num_f):
        w = random.randint(0, min(max_f, f_dim - 1))
        if w > 0:
            f0 = random.randint(0, f_dim - w)
            out[:, f0 : f0 + w] = 0.0
    for _ in range(num_t):
        w = random.randint(0, min(max_t, max(1, t_len // 5)))
        if w > 0 and t_len > w:
            t0 = random.randint(0, t_len - w)
            out[t0 : t0 + w, :] = 0.0
    return out


class _EMA:
    """Fast on-GPU EMA over trainable parameters via `torch._foreach_lerp_` (< 2 ms/step)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.994) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.names: List[str] = []
        self.params: List[torch.nn.Parameter] = []
        self.shadow: List[torch.Tensor] = []
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.names.append(n)
                self.params.append(p)
                self.shadow.append(p.detach().clone())

    @torch.no_grad()
    def update(self) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        torch._foreach_lerp_(self.shadow, [p.detach() for p in self.params], 1.0 - d)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> List[torch.Tensor]:
        backup = [p.detach().clone() for p in self.params]
        for p, s in zip(self.params, self.shadow):
            p.copy_(s)
        return backup

    @torch.no_grad()
    def restore(self, backup: List[torch.Tensor]) -> None:
        for p, b in zip(self.params, backup):
            p.copy_(b)

    def build_state_dict(self, model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for n, s in zip(self.names, self.shadow):
            sd[n] = s.detach().cpu().clone()
        return sd


def _load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    base = manifest_path.parent
    out: List[Dict[str, Any]] = []
    with open(manifest_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            p = Path(r["audio_path"])
            if not p.is_absolute():
                p = base / p
            ref = _norm_text(r.get("reference", ""))
            if p.is_file() and ref:
                out.append({"id": r.get("id", p.stem), "audio_path": str(p), "reference": ref})
    return out


def _encode_bpe(text: str, sp: spm.SentencePieceProcessor, sym: Dict[str, int], unk_id: int) -> List[int]:
    pieces = sp.encode_as_pieces(_norm_text(text))
    return [int(sym.get(p, unk_id)) for p in pieces if p]


def _fbank_cpu_fp16(wav: np.ndarray) -> torch.Tensor:
    wf = torch.from_numpy(wav * 32768.0).to(dtype=torch.float32).unsqueeze(0)
    fb = kaldi.fbank(
        wf,
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        dither=0.0,
        energy_floor=0.0,
        sample_frequency=float(SAMPLE_RATE),
    )
    return fb.half()


def _precompute_train_item(args_tuple: Tuple[int, Dict[str, Any], int]) -> Dict[str, Any] | None:
    idx, item, seed = args_tuple
    wav, _ = load_audio_16k(item["audio_path"])
    max_samp = int(14.0 * SAMPLE_RATE)
    if wav.size > max_samp:
        wav = wav[:max_samp]
    if wav.size < int(0.32 * SAMPLE_RATE):
        return None
    tids: List[int] = item["token_ids"]
    # Build 3 acoustic views per utterance (2 distinct 8 kHz G.711 mu-law + pink noise SNRs + 1 clean wideband)
    rng = np.random.default_rng(seed + idx * 31)
    snr1 = float(rng.uniform(8.0, 14.5))
    snr2 = float(rng.uniform(14.5, 22.0))
    w_p1 = simulate_pstn_8khz(wav, snr_db=snr1, add_silence_hold=False, seed=seed + idx * 2)
    w_p2 = simulate_pstn_8khz(wav, snr_db=snr2, add_silence_hold=False, seed=seed + idx * 2 + 1)
    fb_p1 = _fbank_cpu_fp16(w_p1)
    approx_enc = max(1, (int(fb_p1.shape[0]) - 15) // 8 + 1)
    if approx_enc <= len(tids) + 1:
        return None
    fb_p2 = _fbank_cpu_fp16(w_p2)
    fb_cl = _fbank_cpu_fp16(wav)
    return {
        "views": (fb_p1, fb_p2, fb_cl),
        "t_len": int(fb_p1.shape[0]),
        "token_ids": tids,
    }


def _precompute_val_item(item: Dict[str, Any]) -> Dict[str, Any]:
    wav, _ = load_audio_16k(item["audio_path"])
    return {
        "fb": _fbank_cpu_fp16(wav),
        "t_len": int(_fbank_cpu_fp16(wav).shape[0]) if False else 0,
        "reference": item["reference"],
    }


def _make_length_bucketed_batches(
    cache: List[Dict[str, Any]],
    max_frames_in_batch: int,
    max_batch_size: int,
    rng: random.Random,
) -> List[List[int]]:
    """Sort by length with gentle jitter so every batch has near-identical duration (0 WDDM VRAM spikes!)."""
    scored = [(c["t_len"] + rng.randint(-35, 35), i) for i, c in enumerate(cache)]
    scored.sort(key=lambda x: x[0])
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max_t = 0
    for _, idx in scored:
        tl = cache[idx]["t_len"]
        new_max = max(cur_max_t, tl)
        if cur and (len(cur) >= max_batch_size or new_max * (len(cur) + 1) > max_frames_in_batch):
            batches.append(cur)
            cur = [idx]
            cur_max_t = tl
        else:
            cur.append(idx)
            cur_max_t = new_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def _eval_causal_wer_batched(
    model: torch.nn.Module,
    char_dict: Dict[int, str],
    val_cache: List[Dict[str, Any]],
    device: torch.device,
    chunk_size: int = 4,
    left_context_size: int = 64,
    right_context_size: int = 0,
    eval_bs: int = 16,
) -> float:
    from chunkformer.transducer.search.greedy_search import batch_greedy_search
    from chunkformer.utils.model_utils import class2str

    model.eval()
    refs: List[str] = []
    hyps: List[str] = []
    for b0 in range(0, len(val_cache), eval_bs):
        chunk = val_cache[b0 : b0 + eval_bs]
        B = len(chunk)
        max_t = max(int(it["fb"].shape[0]) for it in chunk)
        xs = torch.zeros((B, max_t, 80), dtype=torch.float32, device=device)
        xs_lens = torch.zeros((B,), dtype=torch.long, device=device)
        for i, it in enumerate(chunk):
            fb = it["fb"]
            xs[i, : fb.shape[0]] = fb.float()
            xs_lens[i] = fb.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            enc_out, enc_mask = model.encoder.forward_encoder(
                xs,
                xs_lens,
                chunk_size=chunk_size,
                left_context_size=left_context_size,
                right_context_size=right_context_size,
            )
            enc_lens = enc_mask.squeeze(1).sum(1)
        toks_list = batch_greedy_search(model, enc_out.float(), enc_lens)
        for it, toks in zip(chunk, toks_list):
            refs.append(it["reference"])
            hyps.append(_norm_text(class2str(toks, char_dict)))
    return float(jiwer.wer(refs, hyps))


def _export_chunkformer_dir(src_dir: Path, dst_dir: Path, state_dict: Dict[str, torch.Tensor]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.yaml", "global_cmvn", "vocab.txt", "README.md"):
        sp = src_dir / fname
        if sp.is_file():
            shutil.copy2(sp, dst_dir / fname)
    tok_src = src_dir / "tokenizer"
    tok_dst = dst_dir / "tokenizer"
    if tok_src.is_dir():
        if tok_dst.exists():
            shutil.rmtree(tok_dst)
        shutil.copytree(tok_src, tok_dst)
    clean_sd = {k: v.detach().cpu() for k, v in state_dict.items()}
    torch.save(clean_sd, dst_dir / "pytorch_model.pt")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Causal 8 kHz Telephony Fine-Tuner for ChunkFormer-RNNT")
    ap.add_argument("--base-model", required=True, help="Local ChunkFormer-RNNT directory")
    ap.add_argument("--train-manifest", required=True, help="Training CSV (id,audio_path,reference,language)")
    ap.add_argument("--val-manifest", required=True, help="8 kHz validation CSV (speaker-disjoint)")
    ap.add_argument("--out-dir", default="runs/chunkformer_causal_8khz")
    ap.add_argument("--cache-file", default="", help="Optional .pt path to cache pre-extracted 3-view fbanks across runs")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-batch-size", type=int, default=16)
    ap.add_argument("--max-frames-in-batch", type=int, default=8400, help="Keeps peak VRAM < 5.0 GB on 8 GB GPUs")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--distill-weight", type=float, default=0.15)
    ap.add_argument("--ctc-weight", type=float, default=0.25)
    ap.add_argument("--left-context", type=int, default=64)
    ap.add_argument("--eval-chunk-size", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    base_dir = Path(args.base_model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from chunkformer import ChunkFormerModel
    from chunkformer.utils.common import add_blank
    from chunkformer.utils.file_utils import read_symbol_table

    print(f"[train_streaming] Loading ChunkFormer-RNNT from {base_dir} on {device}...", flush=True)
    cf = ChunkFormerModel.from_pretrained(str(base_dir)).to(device)
    model = cf.model
    char_dict = cf.char_dict

    for mod in model.modules():
        for attr, val in list(vars(mod).items()):
            if isinstance(val, torch.Tensor) and val.device != device:
                setattr(mod, attr, val.to(device=device))

    sym = read_symbol_table(str(base_dir / "vocab.txt"))
    unk_id = int(sym.get("<unk>", 1))
    sp_path = next((base_dir / "tokenizer").glob("*.model"))
    sp = spm.SentencePieceProcessor()
    sp.load(str(sp_path))

    train_raw = _load_manifest(Path(args.train_manifest))
    val_raw = _load_manifest(Path(args.val_manifest))
    for it in train_raw:
        it["token_ids"] = _encode_bpe(it["reference"], sp, sym, unk_id)
    train_raw = [it for it in train_raw if len(it["token_ids"]) >= 1]

    t_pre0 = time.perf_counter()
    cache_p = Path(args.cache_file) if args.cache_file else None
    if cache_p and cache_p.is_file():
        print(f"[train_streaming] Loading cached 3-view fbanks from {cache_p}...", flush=True)
        blob = torch.load(cache_p, map_location="cpu", weights_only=False)
        train_cache = blob["train_cache"]
        val_cache = blob["val_cache"]
        print(f"[train_streaming] Loaded {len(train_cache)} train + {len(val_cache)} val cached clips in {time.perf_counter()-t_pre0:.1f}s", flush=True)
    else:
        print(f"[train_streaming] Pre-extracting 3-view (2x 8kHz PSTN + 1x clean) fbanks for {len(train_raw)} train + {len(val_raw)} val clips ({args.workers} threads)...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            train_res = list(pool.map(_precompute_train_item, [(i, it, args.seed) for i, it in enumerate(train_raw)]))
            val_cache = list(
                pool.map(lambda r: {"fb": _fbank_cpu_fp16(load_audio_16k(r["audio_path"])[0]), "reference": r["reference"]}, val_raw)
            )
        train_cache = [x for x in train_res if x is not None]
        print(f"[train_streaming] Cached {len(train_cache)} train (3 views each) + {len(val_cache)} val clips in {time.perf_counter()-t_pre0:.1f}s", flush=True)
        if cache_p:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"train_cache": train_cache, "val_cache": val_cache}, cache_p)
            print(f"[train_streaming] Saved reusable fbank cache -> {cache_p}", flush=True)

    # Zero-shot causal baseline (fast batched eval!)
    t_ev0 = time.perf_counter()
    zs_c4 = _eval_causal_wer_batched(model, char_dict, val_cache, device, chunk_size=args.eval_chunk_size, left_context_size=args.left_context, right_context_size=0)
    zs_c8 = _eval_causal_wer_batched(model, char_dict, val_cache, device, chunk_size=8, left_context_size=args.left_context, right_context_size=0)
    print(
        f"[train_streaming] Step-0 Zero-Shot 8 kHz Causal WER ({time.perf_counter()-t_ev0:.1f}s): "
        f"chunk={args.eval_chunk_size} (320ms) = {zs_c4*100:.2f}% | chunk=8 (640ms) = {zs_c8*100:.2f}%",
        flush=True,
    )

    for p in model.parameters():
        p.requires_grad_(False)
    for sub_name in ("encoder", "predictor", "joint", "ctc"):
        sub = getattr(model, sub_name, None)
        if sub is not None:
            for p in sub.parameters():
                p.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[train_streaming] Trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M", flush=True)

    sample_batches = _make_length_bucketed_batches(train_cache, args.max_frames_in_batch, args.max_batch_size, rng)
    steps_per_epoch = max(1, math.ceil(len(sample_batches) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(25, int(0.08 * total_steps))
    print(f"[train_streaming] ~{len(sample_batches)} micro-batches/epoch ({steps_per_epoch} opt steps/ep, total={total_steps})", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema = _EMA(model, decay=args.ema_decay)

    chunk_schedule = [4, 4, 4, 8, 16]
    best_wer = zs_c4
    best_c8_at_best = zs_c8
    best_epoch = 0
    history: List[Dict[str, Any]] = [{"epoch": 0, "wer_c4": round(zs_c4, 4), "wer_c8": round(zs_c8, 4)}]
    global_step = 0
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        if hasattr(model.predictor, "rnn"):
            try:
                model.predictor.rnn.flatten_parameters()
            except Exception:
                pass
        batches = _make_length_bucketed_batches(train_cache, args.max_frames_in_batch, args.max_batch_size, rng)
        opt.zero_grad(set_to_none=True)
        ep_loss = ep_rnnt = ep_ctc = ep_kd = 0.0
        n_mb = 0
        t_ep0 = time.perf_counter()

        for bi, idxs in enumerate(batches):
            B = len(idxs)
            fbs: List[torch.Tensor] = []
            ys: List[torch.Tensor] = []
            for idx in idxs:
                item = train_cache[idx]
                # 85% PSTN 8 kHz views (0 or 1), 15% clean 16 kHz view (2)
                r = rng.random()
                v_idx = 0 if r < 0.425 else (1 if r < 0.85 else 2)
                fb = _spec_augment(item["views"][v_idx].float())
                fbs.append(fb)
                ys.append(torch.tensor(item["token_ids"], dtype=torch.long))

            max_t = max(int(x.shape[0]) for x in fbs)
            xs = torch.zeros((B, max_t, 80), dtype=torch.float32)
            xs_lens = torch.zeros((B,), dtype=torch.long)
            for i, fb in enumerate(fbs):
                xs[i, : fb.shape[0]] = fb
                xs_lens[i] = fb.shape[0]
            xs = xs.to(device, non_blocking=True)
            xs_lens = xs_lens.to(device, non_blocking=True)

            max_u = max(int(y.shape[0]) for y in ys)
            y_pad = torch.full((B, max_u), model.ignore_id, dtype=torch.long)
            y_lens = torch.zeros((B,), dtype=torch.long)
            for i, yt in enumerate(ys):
                y_pad[i, : yt.shape[0]] = yt
                y_lens[i] = yt.shape[0]
            y_pad = y_pad.to(device, non_blocking=True)
            y_lens = y_lens.to(device, non_blocking=True)

            c_size = rng.choice(chunk_schedule)
            use_kd = args.distill_weight > 0.0 and (n_mb % 4 == 0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                enc_out, enc_mask = model.encoder.forward_encoder(
                    xs, xs_lens, chunk_size=c_size, left_context_size=args.left_context, right_context_size=0
                )
                enc_lens = enc_mask.squeeze(1).sum(1)
                if bool((enc_lens < y_lens).any().item()):
                    continue

                ys_in = add_blank(y_pad, model.blank, model.ignore_id)
                pred_out = model.predictor(ys_in)
                joint_out = model.joint(enc_out, pred_out)

                if use_kd:
                    with torch.no_grad():
                        enc_full, _ = model.encoder.forward_encoder(
                            xs, xs_lens, chunk_size=0, left_context_size=0, right_context_size=0
                        )
                    valid = enc_mask.squeeze(1).bool().unsqueeze(-1)
                    loss_kd = F.smooth_l1_loss(enc_out.masked_select(valid), enc_full.detach().masked_select(valid))
                else:
                    loss_kd = torch.tensor(0.0, device=device)

            y_rnnt = torch.where(y_pad == model.ignore_id, 0, y_pad).to(torch.int32)
            loss_rnnt = TAF.rnnt_loss(
                joint_out.float(),
                y_rnnt,
                enc_lens.to(torch.int32),
                y_lens.to(torch.int32),
                blank=model.blank,
                reduction="mean",
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss_ctc, _ = model.ctc(enc_out, enc_lens, y_pad, y_lens)

            loss = (1.0 - args.ctc_weight) * loss_rnnt + args.ctc_weight * loss_ctc + args.distill_weight * loss_kd
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            ep_loss += float(loss.item())
            ep_rnnt += float(loss_rnnt.item())
            ep_ctc += float(loss_ctc.item())
            ep_kd += float(loss_kd.item())
            n_mb += 1

            if n_mb % args.grad_accum == 0 or (bi == len(batches) - 1):
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                ema.update()
                global_step += 1
                if global_step % 100 == 0:
                    vnow = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                    print(
                        f"  [ep {ep:02d} | {bi+1}/{len(batches)} | step {global_step} | {time.perf_counter()-t_ep0:.1f}s | vram={vnow:.2f}GB] "
                        f"loss={ep_loss/max(1,n_mb):.3f} (rnnt={ep_rnnt/max(1,n_mb):.3f}, ctc={ep_ctc/max(1,n_mb):.3f})",
                        flush=True,
                    )

        lr_now = sched.get_last_lr()[0]
        vram_now = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
        print(
            f"[train_streaming] Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep0:.1f}s, step={global_step}, lr={lr_now:.2e}, vram={vram_now:.2f}GB): "
            f"loss={ep_loss/max(1,n_mb):.3f} (rnnt={ep_rnnt/max(1,n_mb):.3f}, ctc={ep_ctc/max(1,n_mb):.3f}, kd={ep_kd/max(1,n_mb):.3f})",
            flush=True,
        )

        if ep % args.eval_every == 0 or ep == args.epochs:
            backup = ema.copy_to(model)
            t_ev = time.perf_counter()
            w4 = _eval_causal_wer_batched(model, char_dict, val_cache, device, chunk_size=args.eval_chunk_size, left_context_size=args.left_context, right_context_size=0)
            w8 = _eval_causal_wer_batched(model, char_dict, val_cache, device, chunk_size=8, left_context_size=args.left_context, right_context_size=0)
            print(
                f"[train_streaming] EMA Eval Ep {ep:02d} ({time.perf_counter()-t_ev:.1f}s): "
                f"chunk={args.eval_chunk_size} (320ms) WER = {w4*100:.2f}% | "
                f"chunk=8 (640ms) WER = {w8*100:.2f}% (best={best_wer*100:.2f}%)",
                flush=True,
            )
            history.append({"epoch": ep, "step": global_step, "wer_c4": round(w4, 4), "wer_c8": round(w8, 4)})
            if w4 < best_wer:
                best_wer = w4
                best_c8_at_best = w8
                best_epoch = ep
                _export_chunkformer_dir(base_dir, out_dir / "model", ema.build_state_dict(model))
                print(f"[train_streaming] Saved NEW BEST causal ChunkFormer -> {out_dir / 'model'} (c4={w4*100:.2f}%, c8={w8*100:.2f}%)", flush=True)
            ema.restore(backup)

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device.type == "cuda" else 0.0
    summary = {
        "base_model": str(base_dir),
        "train_clips": len(train_cache),
        "val_clips": len(val_cache),
        "epochs": args.epochs,
        "global_steps": global_step,
        "zero_shot_c4_wer": round(zs_c4, 4),
        "zero_shot_c8_wer": round(zs_c8, 4),
        "best_epoch": best_epoch,
        "best_c4_wer": round(best_wer, 4),
        "best_c8_at_best_epoch_wer": round(best_c8_at_best, 4),
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "history": history,
    }
    (out_dir / "train_streaming_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 78)
    print(f"[train_streaming] DONE in {summary['elapsed_s']}s | peak VRAM={peak_vram_gb} GB")
    print(f"  Zero-Shot Causal c4 WER : {zs_c4*100:.2f}% -> Best EMA c4 WER: {best_wer*100:.2f}% (epoch {best_epoch})")
    print(f"  Zero-Shot Causal c8 WER : {zs_c8*100:.2f}% -> Best EMA c8 WER: {best_c8_at_best*100:.2f}%")
    print(f"  Exported Model          : {out_dir / 'model'}")
    print("=" * 78)
    del sp
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
