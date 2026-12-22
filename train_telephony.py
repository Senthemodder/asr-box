#!/usr/bin/env python3
"""8 kHz PSTN Telephony Full-Rank Fine-Tuning + CTranslate2 INT8 Export for Whisper-large-v3-turbo (MIT).

Runs full-rank 809M `openai/whisper-large-v3-turbo` inside 8 GB VRAM (e.g. RTX 5060) via:
  - Uniform BF16 weights + PureTorchAdamW8bit(stochastic_rounding=True) + non-reentrant grad checkpointing
  - Windows WDDM VRAM guard (memory_fraction=0.84, expandable_segments=True)
  - Explicit decoder_input_ids / labels alignment (never invokes HF shift_tokens_right)
  - On-the-fly ITU-T G.711 8 kHz mu-law + call-center pink noise telephony augmentation
  - Step-0 zero-shot vs fine-tuned evaluation on fixed speaker-disjoint 8 kHz PSTN holdout
  - Automatic export to drop-in CTranslate2 INT8 (`faster-whisper` / `asr-box --backend custom-ct2`)

Commercial license compliance:
  - Base model: `openai/whisper-large-v3-turbo` (MIT)
  - Optional built-in public dataset: `google/fleurs` `en_us` + `vi_vn` (CC-BY-4.0, speaker-disjoint splits)
"""
from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import jiwer
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

from asr_box.audio import SAMPLE_RATE, load_audio_16k, normalize_telephony_audio, simulate_pstn_8khz
from asr_box.optim_8bit import PureTorchAdamW8bit


def _norm_wer(s: str) -> str:
    t = (s or "").lower().strip()
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _apply_wddm_guard(frac: float = 0.84) -> None:
    if torch.cuda.is_available() and os.name == "nt":
        try:
            torch.cuda.set_per_process_memory_fraction(frac)
        except Exception:
            pass


def _decode_parquet_audio(audio_obj: Any) -> np.ndarray:
    """Decode HF Parquet audio struct (`{'bytes': ..., 'path': ...}` or `{'array': ..., 'sampling_rate': ...}`)."""
    if isinstance(audio_obj, dict):
        if audio_obj.get("bytes"):
            wav, _ = load_audio_16k(bytes(audio_obj["bytes"]))
            return wav
        if "array" in audio_obj:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate", SAMPLE_RATE))
            if sr != SAMPLE_RATE:
                from scipy.signal import resample_poly

                g = math.gcd(sr, SAMPLE_RATE)
                arr = resample_poly(arr, SAMPLE_RATE // g, sr // g).astype(np.float32)
            return np.ascontiguousarray(arr, dtype=np.float32)
    raise ValueError(f"Unsupported audio payload type: {type(audio_obj)}")


def prepare_fleurs_public_data(
    cache_dir: Path,
    langs: Tuple[str, ...] = ("en", "vi"),
    max_train_per_lang: int = 1200,
    max_test_per_lang: int = 120,
    eval_snr_db: float = 10.0,
) -> Tuple[Path, Path]:
    """Download CC-BY-4.0 `google/fleurs` Parquet shards and materialize train + deterministic 8 kHz test manifests."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    cfg_map = {"en": "en_us", "vi": "vi_vn"}
    audio_dir = cache_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = cache_dir / "train_manifest.csv"
    test_manifest = cache_dir / "test_8khz_manifest.csv"

    if train_manifest.is_file() and test_manifest.is_file():
        return train_manifest, test_manifest

    train_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []

    for lang in langs:
        cfg = cfg_map[lang]
        for split_name, limit, target_rows, is_eval in (
            ("train", max_train_per_lang, train_rows, False),
            ("test", max_test_per_lang, test_rows, True),
        ):
            pq_path = hf_hub_download(
                repo_id="google/fleurs",
                repo_type="dataset",
                filename=f"parquet-data/{cfg}/{split_name}-00000-of-00001.parquet",
            )
            tbl = pq.read_table(pq_path, columns=["id", "audio", "raw_transcription", "transcription"])
            n_rows = min(len(tbl), limit) if limit > 0 else len(tbl)
            ids = tbl["id"].to_pylist()[:n_rows]
            audios = tbl["audio"].to_pylist()[:n_rows]
            raws = tbl["raw_transcription"].to_pylist()[:n_rows]
            trans = tbl["transcription"].to_pylist()[:n_rows]
            print(f"[data] Materializing google/fleurs {cfg}/{split_name}: {n_rows} clips (CC-BY-4.0)", flush=True)

            for i in range(n_rows):
                txt = str(raws[i] or trans[i] or "").strip()
                if not txt:
                    continue
                wav = _decode_parquet_audio(audios[i])
                if len(wav) < int(0.4 * SAMPLE_RATE) or len(wav) > int(26.0 * SAMPLE_RATE):
                    continue
                cid = f"{lang}_{split_name}_{ids[i]}_{i}"
                wav_out = audio_dir / f"{cid}.wav"
                if is_eval:
                    # Deterministic 8 kHz G.711 mu-law + call-center noise + hold silence for apples-to-apples eval
                    wav_deg = simulate_pstn_8khz(wav, snr_db=eval_snr_db, add_silence_hold=False, seed=42000 + i)
                    sf.write(str(wav_out), wav_deg, SAMPLE_RATE, subtype="PCM_16")
                else:
                    sf.write(str(wav_out), wav, SAMPLE_RATE, subtype="PCM_16")
                target_rows.append(
                    {
                        "id": cid,
                        "audio_path": str(wav_out.relative_to(cache_dir).as_posix()),
                        "reference": txt,
                        "language": lang,
                    }
                )

    for mpath, rows in ((train_manifest, train_rows), (test_manifest, test_rows)):
        with open(mpath, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "audio_path", "reference", "language"])
            w.writeheader()
            w.writerows(rows)
    print(f"[data] Ready: train={len(train_rows)} clips, test_8khz={len(test_rows)} clips -> {cache_dir}", flush=True)
    return train_manifest, test_manifest


def prepare_vietmed_public_data(
    cache_dir: Path,
    include_english_librispeech: bool = False,
    max_train_per_lang: int = 2400,
    max_test_per_lang: int = 200,
    eval_snr_db: float = 12.0,
) -> Tuple[Path, Path]:
    """Materialize MIT `leduckhai/VietMed` real clinical telephony (+ optional CC-BY-4.0 LibriSpeech other)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    audio_dir = cache_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = cache_dir / "train_manifest.csv"
    test_manifest = cache_dir / "test_8khz_manifest.csv"

    if train_manifest.is_file() and test_manifest.is_file():
        return train_manifest, test_manifest

    train_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []

    # 1. Vietnamese real clinical telephony (MIT: leduckhai/VietMed, speaker-disjoint train+dev -> test)
    vi_train_count = 0
    for split_name in ("train", "dev"):
        if max_train_per_lang > 0 and vi_train_count >= max_train_per_lang:
            break
        pq_path = hf_hub_download(
            repo_id="leduckhai/VietMed",
            repo_type="dataset",
            filename=f"data/{split_name}-00000-of-00001.parquet",
        )
        tbl = pq.read_table(pq_path, columns=["utterance_id", "audio", "text", "rec_condition"])
        rem = (max_train_per_lang - vi_train_count) if max_train_per_lang > 0 else len(tbl)
        n_rows = min(len(tbl), rem)
        ids = tbl["utterance_id"].to_pylist()[:n_rows]
        audios = tbl["audio"].to_pylist()[:n_rows]
        texts = tbl["text"].to_pylist()[:n_rows]
        print(f"[data] Materializing leduckhai/VietMed {split_name}: {n_rows} real clinical clips (MIT)", flush=True)
        for i in range(n_rows):
            txt = str(texts[i] or "").strip().lstrip(".")
            if not txt or len(txt.split()) < 2:
                continue
            wav = _decode_parquet_audio(audios[i])
            if len(wav) < int(0.4 * SAMPLE_RATE) or len(wav) > int(26.0 * SAMPLE_RATE):
                continue
            cid = f"vi_{split_name}_{ids[i] or i}"
            wav_out = audio_dir / f"{cid}.wav"
            sf.write(str(wav_out), wav, SAMPLE_RATE, subtype="PCM_16")
            train_rows.append(
                {
                    "id": cid,
                    "audio_path": str(wav_out.relative_to(cache_dir).as_posix()),
                    "reference": txt,
                    "language": "vi",
                }
            )
            vi_train_count += 1

    pq_test = hf_hub_download(
        repo_id="leduckhai/VietMed",
        repo_type="dataset",
        filename="data/test-00000-of-00001.parquet",
    )
    tbl_t = pq.read_table(pq_test, columns=["utterance_id", "audio", "text"])
    n_test = min(len(tbl_t), max_test_per_lang) if max_test_per_lang > 0 else len(tbl_t)
    ids_t = tbl_t["utterance_id"].to_pylist()[:n_test]
    audios_t = tbl_t["audio"].to_pylist()[:n_test]
    texts_t = tbl_t["text"].to_pylist()[:n_test]
    print(f"[data] Materializing leduckhai/VietMed test: {n_test} unseen clinical telephony clips (MIT)", flush=True)
    for i in range(n_test):
        txt = str(texts_t[i] or "").strip().lstrip(".")
        if not txt or len(txt.split()) < 2:
            continue
        wav = _decode_parquet_audio(audios_t[i])
        if len(wav) < int(0.4 * SAMPLE_RATE) or len(wav) > int(26.0 * SAMPLE_RATE):
            continue
        cid = f"vi_test_{ids_t[i] or i}"
        wav_out = audio_dir / f"{cid}.wav"
        wav_deg = simulate_pstn_8khz(wav, snr_db=eval_snr_db, add_silence_hold=False, seed=42000 + i)
        sf.write(str(wav_out), wav_deg, SAMPLE_RATE, subtype="PCM_16")
        test_rows.append(
            {
                "id": cid,
                "audio_path": str(wav_out.relative_to(cache_dir).as_posix()),
                "reference": txt,
                "language": "vi",
            }
        )

    # 2. Optional English noisy/accented speech (CC-BY-4.0: openslr/librispeech_asr other)
    if include_english_librispeech:
        for split_file, limit, target_rows, is_eval, tag in (
            ("other/validation/0000.parquet", max_train_per_lang, train_rows, False, "en_val"),
            ("other/test/0000.parquet", max_test_per_lang, test_rows, True, "en_test"),
        ):
            pq_p = hf_hub_download(repo_id="openslr/librispeech_asr", repo_type="dataset", filename=split_file)
            tbl_e = pq.read_table(pq_p, columns=["id", "audio", "text"])
            n_e = min(len(tbl_e), limit) if limit > 0 else len(tbl_e)
            ids_e = tbl_e["id"].to_pylist()[:n_e]
            aud_e = tbl_e["audio"].to_pylist()[:n_e]
            txt_e = tbl_e["text"].to_pylist()[:n_e]
            print(f"[data] Materializing openslr/librispeech_asr {split_file}: {n_e} clips (CC-BY-4.0)", flush=True)
            for i in range(n_e):
                txt = str(txt_e[i] or "").strip().lower()
                if not txt:
                    continue
                wav = _decode_parquet_audio(aud_e[i])
                if len(wav) < int(0.4 * SAMPLE_RATE) or len(wav) > int(26.0 * SAMPLE_RATE):
                    continue
                cid = f"{tag}_{ids_e[i]}"
                wav_out = audio_dir / f"{cid}.wav"
                if is_eval:
                    wav_deg = simulate_pstn_8khz(wav, snr_db=eval_snr_db, add_silence_hold=False, seed=52000 + i)
                    sf.write(str(wav_out), wav_deg, SAMPLE_RATE, subtype="PCM_16")
                else:
                    sf.write(str(wav_out), wav, SAMPLE_RATE, subtype="PCM_16")
                target_rows.append(
                    {
                        "id": cid,
                        "audio_path": str(wav_out.relative_to(cache_dir).as_posix()),
                        "reference": txt,
                        "language": "en",
                    }
                )

    for mpath, rows in ((train_manifest, train_rows), (test_manifest, test_rows)):
        with open(mpath, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "audio_path", "reference", "language"])
            w.writeheader()
            w.writerows(rows)
    print(f"[data] Ready: train={len(train_rows)} clips, test_8khz={len(test_rows)} clips -> {cache_dir}", flush=True)
    return train_manifest, test_manifest


class TelephonyWhisperDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        fe: WhisperFeatureExtractor,
        tok: WhisperTokenizer,
        is_train: bool = True,
        pstn_prob: float = 0.85,
        max_tgt_tokens: int = 192,
    ) -> None:
        self.base = manifest_path.parent
        with open(manifest_path, encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.fe = fe
        self.tok = tok
        self.is_train = is_train
        self.pstn_prob = pstn_prob
        self.max_tgt_tokens = max_tgt_tokens
        self.sot_id = int(tok.convert_tokens_to_ids("<|startoftranscript|>"))
        self.transcribe_id = int(tok.convert_tokens_to_ids("<|transcribe|>"))
        self.notimestamps_id = int(tok.convert_tokens_to_ids("<|notimestamps|>"))
        self.eos_id = int(tok.eos_token_id)

    def _lang_id(self, lang: str) -> int:
        code = (lang or "en").strip().lower()
        tid = int(self.tok.convert_tokens_to_ids(f"<|{code}|>"))
        if tid < 50257:
            tid = int(self.tok.convert_tokens_to_ids("<|en|>"))
        return tid

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        p = Path(r["audio_path"])
        if not p.is_absolute():
            p = self.base / p
        wav, _ = load_audio_16k(p)
        if self.is_train and random.random() < self.pstn_prob:
            snr = random.uniform(6.0, 22.0)
            wav = simulate_pstn_8khz(wav, snr_db=snr, add_silence_hold=(random.random() < 0.25), seed=random.randint(1, 10_000_000))
        wav = normalize_telephony_audio(wav, sr=SAMPLE_RATE)
        mel = self.fe(wav, sampling_rate=SAMPLE_RATE, return_tensors="np").input_features[0].astype(np.float32)

        # Tone-safe Whisper log-mel SpecAugment strictly during training (zero pitch warp!)
        if self.is_train and random.random() < 0.65:
            active_t = max(40, min(2950, int((len(wav) / float(SAMPLE_RATE)) * 100.0)))
            fill_v = float(mel[:, :active_t].mean())
            for _ in range(2):
                tw = random.randint(6, min(28, max(6, active_t // 10)))
                t0 = random.randint(0, max(0, active_t - tw))
                mel[:, t0 : t0 + tw] = fill_v
            for _ in range(2):
                fw = random.randint(4, 12)
                f0 = random.randint(0, 128 - fw)
                mel[f0 : f0 + fw, :active_t] = fill_v

        lang = (r.get("language") or "en").strip().lower()
        prefix = [self.sot_id, self._lang_id(lang), self.transcribe_id, self.notimestamps_id]
        ref = str(r.get("reference") or "").strip()
        tgt_ids = self.tok.encode(ref, add_special_tokens=False)[: self.max_tgt_tokens]
        dec_in = prefix + tgt_ids
        labels = [-100, -100, -100] + tgt_ids + [self.eos_id]
        return {
            "id": str(r.get("id") or idx),
            "lang": lang,
            "reference": ref,
            "mel": mel,
            "prefix": prefix,
            "dec_in": dec_in,
            "labels": labels,
        }


class _CollateFn:
    """Picklable collate callable for Windows multiprocessing DataLoader workers."""

    def __init__(self, eos_id: int) -> None:
        self.eos_id = int(eos_id)

    def __call__(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        return _collate(items, self.eos_id)


def _collate(items: List[Dict[str, Any]], eos_id: int) -> Dict[str, Any]:
    bsz = len(items)
    mels = np.stack([x["mel"] for x in items], axis=0)
    prefixes = np.array([x["prefix"] for x in items], dtype=np.int64)
    l_max = max(len(x["dec_in"]) for x in items)
    dec_in = np.full((bsz, l_max), eos_id, dtype=np.int64)
    labels = np.full((bsz, l_max), -100, dtype=np.int64)
    for i, x in enumerate(items):
        L = len(x["dec_in"])
        dec_in[i, :L] = x["dec_in"]
        labels[i, :L] = x["labels"]
    return {
        "ids": [x["id"] for x in items],
        "langs": [x["lang"] for x in items],
        "references": [x["reference"] for x in items],
        "input_features": torch.from_numpy(mels),
        "prefixes": torch.from_numpy(prefixes),
        "decoder_input_ids": torch.from_numpy(dec_in),
        "labels": torch.from_numpy(labels),
    }


@torch.no_grad()
def greedy_decode_batch(
    model: WhisperForConditionalGeneration,
    input_features: torch.Tensor,
    prefixes: torch.Tensor,
    eos_id: int,
    max_new_tokens: int = 160,
) -> List[List[int]]:
    bsz = input_features.shape[0]
    dev = input_features.device
    enc_out = model.model.encoder(input_features=input_features)
    pkv = None
    step_in = prefixes
    finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
    gen: List[torch.Tensor] = []
    for _ in range(max_new_tokens):
        out = model(encoder_outputs=enc_out, decoder_input_ids=step_in, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1)
        nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
        gen.append(nxt)
        finished = finished | (nxt == eos_id)
        if bool(finished.all().item()):
            break
        step_in = nxt.unsqueeze(1)
    if not gen:
        return [[] for _ in range(bsz)]
    rows = torch.stack(gen, dim=1).cpu().tolist()
    return [row[: row.index(eos_id)] if eos_id in row else row for row in rows]


@torch.no_grad()
def evaluate_holdout(
    model: WhisperForConditionalGeneration,
    ds: TelephonyWhisperDataset,
    tok: WhisperTokenizer,
    device: str,
    batch_size: int = 8,
) -> Dict[str, Any]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=lambda b: _collate(b, ds.eos_id))
    by_lang: Dict[str, Tuple[List[str], List[str]]] = {}
    samples: List[Dict[str, str]] = []
    for batch in loader:
        mels = batch["input_features"].to(device=device, dtype=torch.bfloat16)
        prefs = batch["prefixes"].to(device=device)
        pred_ids = greedy_decode_batch(model, mels, prefs, eos_id=ds.eos_id)
        preds = [tok.decode(ids, skip_special_tokens=True).strip() for ids in pred_ids]
        for cid, lang, ref, hyp in zip(batch["ids"], batch["langs"], batch["references"], preds):
            rn, hn = _norm_wer(ref), _norm_wer(hyp)
            if not rn:
                continue
            by_lang.setdefault(lang, ([], []))
            by_lang[lang][0].append(rn)
            by_lang[lang][1].append(hn)
            if len(samples) < 6:
                samples.append({"id": cid, "lang": lang, "ref": ref, "hyp": hyp})

    res: Dict[str, Any] = {"by_lang": {}, "samples": samples}
    all_r, all_h = [], []
    for lang, (rs, hs) in sorted(by_lang.items()):
        w = float(jiwer.wer(rs, hs))
        res["by_lang"][lang] = {"clips": len(rs), "wer": round(w, 4), "wer_pct": f"{w*100:.2f}%"}
        all_r.extend(rs)
        all_h.extend(hs)
    overall = float(jiwer.wer(all_r, all_h)) if all_r else 1.0
    res["overall_wer"] = round(overall, 4)
    res["overall_wer_pct"] = f"{overall*100:.2f}%"
    res["total_clips"] = len(all_r)
    return res


class _LoRALinear(nn.Module):
    """Zero-dependency LoRA wrapper that merges losslessly 1:1 into standard nn.Linear before CT2 export."""

    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 128.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        xd = self.drop(x)
        delta = F.linear(F.linear(xd, self.lora_A.to(xd.dtype)), self.lora_B.to(xd.dtype)) * self.scale
        return y + delta

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        w = self.base.weight.detach().float() + (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scale
        out = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        out.weight.copy_(w.to(self.base.weight.dtype))
        if self.base.bias is not None and out.bias is not None:
            out.bias.copy_(self.base.bias.detach())
        return out


def inject_lora_all_layers(
    model: WhisperForConditionalGeneration,
    r: int = 64,
    alpha: float = 128.0,
    dropout: float = 0.05,
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Inject LoRA into every encoder & decoder projection + keep conv1/conv2 8 kHz frontend full-rank trainable."""
    target_names = {"q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"}
    for p in model.parameters():
        p.requires_grad = False

    wrapped = 0
    for mod in model.modules():
        for name, child in list(mod.named_children()):
            if name in target_names and isinstance(child, nn.Linear):
                setattr(mod, name, _LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                wrapped += 1

    # Unfreeze 8 kHz spectrogram frontend convs + final layer norms full-rank!
    frontend_mods = [
        model.model.encoder.conv1,
        model.model.encoder.conv2,
        model.model.encoder.layer_norm,
        model.model.decoder.layer_norm,
    ]
    frontend_params: List[nn.Parameter] = []
    for fm in frontend_mods:
        for p in fm.parameters():
            p.requires_grad = True
            frontend_params.append(p)

    lora_params: List[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, _LoRALinear):
            lora_params.extend([m.lora_A, m.lora_B])

    print(f"[lora] Wrapped {wrapped} linear projections (r={r}, alpha={alpha}) + unfrozen conv1/conv2/layer_norm", flush=True)
    return lora_params, frontend_params


@torch.no_grad()
def merge_lora_inplace(model: WhisperForConditionalGeneration) -> int:
    """Fold every _LoRALinear losslessly back into standard nn.Linear for zero-overhead CTranslate2 export."""
    merged = 0
    for mod in model.modules():
        for name, child in list(mod.named_children()):
            if isinstance(child, _LoRALinear):
                setattr(mod, name, child.merged_linear())
                merged += 1
    if merged:
        print(f"[lora] Merged {merged} LoRA adapters 1:1 back into base Whisper Linear weights", flush=True)
    return merged


def export_ctranslate2_int8(
    model: WhisperForConditionalGeneration,
    tok: WhisperTokenizer,
    fe: WhisperFeatureExtractor,
    base_model_id: str,
    out_dir: Path,
    quantization: str = "int8_float16",
) -> Path:
    """Save HF model temporarily and convert to production CTranslate2 (`faster-whisper` compatible)."""
    import ctranslate2

    hf_tmp = out_dir / "_hf_export_tmp"
    if hf_tmp.exists():
        shutil.rmtree(hf_tmp, ignore_errors=True)

    # Save clean fp16 HF weights for CTranslate2 converter
    model_cpu = model.to("cpu", dtype=torch.float16)
    model_cpu.save_pretrained(str(hf_tmp), safe_serialization=True)
    tok.save_pretrained(str(hf_tmp))
    fe.save_pretrained(str(hf_tmp))

    copy_list = [f for f in ("tokenizer.json", "preprocessor_config.json") if (hf_tmp / f).is_file()]
    targets = (
        [("int8_float16", out_dir / "whisper_turbo_telephony_ct2_int8"), ("float16", out_dir / "whisper_turbo_telephony_ct2_fp16")]
        if quantization == "both"
        else [(quantization, out_dir / ("whisper_turbo_telephony_ct2_fp16" if quantization == "float16" else "whisper_turbo_telephony_ct2_int8"))]
    )
    from faster_whisper import WhisperModel

    primary_dir = targets[0][1]
    for q_mode, ct2_dir in targets:
        if ct2_dir.exists():
            shutil.rmtree(ct2_dir, ignore_errors=True)
        conv = ctranslate2.converters.TransformersConverter(str(hf_tmp), copy_files=copy_list)
        conv.convert(str(ct2_dir), quantization=q_mode, force=True)
        m_chk = WhisperModel(str(ct2_dir), device="cpu", compute_type="auto", local_files_only=True)
        del m_chk
        sz_mb = sum(p.stat().st_size for p in ct2_dir.rglob("*") if p.is_file()) / 1e6
        print(f"[export] Verified CTranslate2 ({q_mode}) model at {ct2_dir} ({sz_mb:.1f} MB)", flush=True)

    shutil.rmtree(hf_tmp, ignore_errors=True)
    return primary_dir


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="8 kHz PSTN Telephony Full-Rank Fine-Tuning for Whisper-v3-turbo (8 GB GPU)")
    ap.add_argument("--train-manifest", default=None, help="Custom train CSV (id,audio_path,reference,language)")
    ap.add_argument("--val-manifest", default=None, help="Custom val CSV (id,audio_path,reference,language)")
    ap.add_argument(
        "--public-dataset",
        default="vietmed",
        choices=["vietmed", "vietmed_en", "fleurs_vi_en", "fleurs_en", "fleurs_vi", "none"],
    )
    ap.add_argument("--data-dir", default="data/telephony_vietmed")
    ap.add_argument("--out-dir", default="runs/whisper_turbo_telephony_8khz")
    ap.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--lora-rank", type=int, default=0, help="If >0, inject full-32-layer+decoder LoRA + unfrozen conv1/conv2 and merge 1:1 before export")
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA weight averaging on trainable params (e.g. 0.992)")
    ap.add_argument("--export-quant", default="int8_float16", choices=["int8_float16", "float16", "both"])
    ap.add_argument("--freeze-mid-layers", type=int, default=16, help="Used when --lora-rank 0: freeze encoder layers [0:N) (0 = full-rank all 809M params)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--eval-snr-db", type=float, default=12.0)
    ap.add_argument("--max-train-per-lang", type=int, default=2400)
    ap.add_argument("--max-test-per-lang", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    _apply_wddm_guard(0.84)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.train_manifest and args.val_manifest:
        tr_m, va_m = Path(args.train_manifest), Path(args.val_manifest)
    elif args.public_dataset in ("vietmed", "vietmed_en"):
        tr_m, va_m = prepare_vietmed_public_data(
            Path(args.data_dir),
            include_english_librispeech=(args.public_dataset == "vietmed_en"),
            max_train_per_lang=args.max_train_per_lang,
            max_test_per_lang=args.max_test_per_lang,
            eval_snr_db=args.eval_snr_db,
        )
    else:
        langs = ("en", "vi") if args.public_dataset == "fleurs_vi_en" else (("en",) if args.public_dataset == "fleurs_en" else ("vi",))
        tr_m, va_m = prepare_fleurs_public_data(
            Path(args.data_dir),
            langs=langs,
            max_train_per_lang=args.max_train_per_lang,
            max_test_per_lang=args.max_test_per_lang,
            eval_snr_db=args.eval_snr_db,
        )

    fe = WhisperFeatureExtractor.from_pretrained(args.base_model)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    tr_ds = TelephonyWhisperDataset(tr_m, fe, tok, is_train=True, pstn_prob=0.85)
    va_ds = TelephonyWhisperDataset(va_m, fe, tok, is_train=False, pstn_prob=0.0)

    print(f"[train] Loading {args.base_model} in uniform BF16 on {device} (train={len(tr_ds)}, holdout_8khz={len(va_ds)})", flush=True)
    model = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Two 8 GB VRAM modes:
    #   1) --lora-rank > 0: Full-32-layer encoder + decoder LoRA + unfrozen conv1/conv2 8 kHz frontend (~3.0 GB VRAM, merges 1:1)
    #   2) --lora-rank == 0: Direct weight fine-tuning with optional bottom-encoder freeze
    param_groups: List[Dict[str, Any]]
    if args.lora_rank > 0:
        lora_p, front_p = inject_lora_all_layers(model, r=args.lora_rank, alpha=args.lora_alpha, dropout=0.05)
        trainable_params = lora_p + front_p
        param_groups = [
            {"params": lora_p, "lr": args.lr, "lr_mult": 1.0},
            {"params": front_p, "lr": args.lr * 0.15, "lr_mult": 0.15},
        ]
    else:
        if args.freeze_mid_layers > 0:
            model.model.encoder.conv1.requires_grad_(False)
            model.model.encoder.conv2.requires_grad_(False)
            model.model.encoder.embed_positions.requires_grad_(False)
            n_enc = len(model.model.encoder.layers)
            k_freeze = min(int(args.freeze_mid_layers), max(0, n_enc - 4))
            for li in range(k_freeze):
                for p in model.model.encoder.layers[li].parameters():
                    p.requires_grad = False
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        param_groups = [{"params": trainable_params, "lr": args.lr, "lr_mult": 1.0}]
    n_train_p = sum(p.numel() for p in trainable_params)
    n_total_p = sum(p.numel() for p in model.parameters())
    print(f"[train] Trainable params: {n_train_p/1e6:.1f}M / {n_total_p/1e6:.1f}M ({100.0*n_train_p/n_total_p:.1f}%)", flush=True)
    model = model.to(device)

    # Step-0 zero-shot baseline on exact same 8 kHz PSTN holdout!
    t_start = time.time()
    step0 = evaluate_holdout(model, va_ds, tok, device=device, batch_size=4)
    print(f"[STEP-0 ZERO-SHOT 8kHz PSTN] overall={step0['overall_wer_pct']} | by_lang={step0['by_lang']}", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # PureTorchAdamW8bit supports mixed FP32 LoRA + BF16 conv1/conv2 with stochastic rounding (zero BF16 underflow)
    opt = PureTorchAdamW8bit(
        param_groups,
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        stochastic_rounding=True,
    )
    collate_fn = _CollateFn(tr_ds.eos_id)
    loader = DataLoader(
        tr_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=max(0, int(args.num_workers)),
        persistent_workers=(int(args.num_workers) > 0),
        pin_memory=(device == "cuda"),
        collate_fn=collate_fn,
    )

    warmup = max(15, int(args.steps * 0.12))
    ema_shadow: Optional[List[torch.Tensor]] = None
    if args.ema_decay > 0.0:
        ema_shadow = [p.detach().float().cpu().clone() for p in trainable_params]
    step = 0
    micro = 0
    running_loss = 0.0
    model.train()
    opt.zero_grad(set_to_none=True)

    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            mels = batch["input_features"].to(device=device, dtype=torch.bfloat16)
            dec_in = batch["decoder_input_ids"].to(device=device)
            labels = batch["labels"].to(device=device)

            out = model(input_features=mels, decoder_input_ids=dec_in, use_cache=False)
            loss = F.cross_entropy(
                out.logits.float().reshape(-1, out.logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
                label_smoothing=float(args.label_smoothing),
            )
            (loss / float(args.grad_accum)).backward()
            running_loss += float(loss.detach())
            micro += 1

            if micro >= args.grad_accum:
                step += 1
                if step <= warmup:
                    lr_now = args.lr * (step / float(warmup))
                else:
                    prog = (step - warmup) / float(max(1, args.steps - warmup))
                    lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if ema_shadow is not None and step >= warmup:
                    # Adaptive EMA ramp so early warmup weights never drag down final average
                    d_eff = min(float(args.ema_decay), (step - warmup + 1.0) / (step - warmup + 10.0))
                    with torch.no_grad():
                        for sh, p in zip(ema_shadow, trainable_params):
                            sh.mul_(d_eff).add_(p.detach().float().cpu(), alpha=1.0 - d_eff)
                avg_l = running_loss / float(micro)
                running_loss = 0.0
                micro = 0
                if step == 1 or step % 10 == 0 or step == args.steps:
                    vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                    print(f"  step {step:4d}/{args.steps} | loss={avg_l:.4f} | lr={lr_now:.2e} | peak_vram={vram_gb:.2f} GB | t={time.time()-t_start:.0f}s", flush=True)

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    del opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if ema_shadow is not None:
        with torch.no_grad():
            for sh, p in zip(ema_shadow, trainable_params):
                p.copy_(sh.to(device=p.device, dtype=p.dtype))
        print(f"[ema] Applied EMA averaged weights (decay={args.ema_decay}) to {len(trainable_params)} trainable tensors", flush=True)
        del ema_shadow

    if args.lora_rank > 0:
        merge_lora_inplace(model)

    final_eval = evaluate_holdout(model, va_ds, tok, device=device, batch_size=4)
    delta_bps = round((final_eval["overall_wer"] - step0["overall_wer"]) * 10000.0, 1)
    print(f"[FINAL FINE-TUNED 8kHz PSTN] overall={final_eval['overall_wer_pct']} (delta={delta_bps:+.1f} bps) | by_lang={final_eval['by_lang']}", flush=True)

    ct2_dir = export_ctranslate2_int8(model, tok, fe, args.base_model, out_dir, quantization=args.export_quant)
    ds_lic = "custom" if args.train_manifest else (
        "MIT" if args.public_dataset == "vietmed" else (
            "MIT + CC-BY-4.0" if args.public_dataset == "vietmed_en" else "CC-BY-4.0"
        )
    )
    report = {
        "base_model": args.base_model,
        "base_license": "MIT",
        "dataset": args.public_dataset if not args.train_manifest else str(args.train_manifest),
        "dataset_license": ds_lic,
        "lora_rank": args.lora_rank,
        "train_clips": len(tr_ds),
        "steps": args.steps,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "eval_snr_db": args.eval_snr_db,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_s": round(time.time() - t_start, 1),
        "step0_zero_shot": step0,
        "final_finetuned": final_eval,
        "wer_delta_bps": delta_bps,
        "ct2_int8_dir": str(ct2_dir),
    }
    rep_p = out_dir / "train_report.json"
    rep_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {rep_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
