"""Deterministic post-processing: hallucination guard, hotword/entity biasing, and postcode normalization."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_KNOWN_HALLUCINATIONS = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "amara.org",
    "mbc",
    "hãy subscribe cho kênh",
    "cảm ơn các bạn đã theo dõi",
    "đăng ký kênh",
    "ghiền mì gõ",
    "lalaschool",
    "la la school",
)

_HALLUCINATION_CLAUSE_RES = (
    re.compile(
        r"(?:hãy\s+subscribe|đăng\s+ký)\s+cho\s+kênh[^.!?\n]*(?:video\s+hấp\s+dẫn|nhé|nha)?[.!]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"cảm\s+ơn\s+các\s+bạn\s+đã\s+(?:theo\s+dõi|xem)[^.!?\n]*(?:video\s+hấp\s+dẫn|hẹn\s+gặp\s+lại|nhé)?[.!]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:thank\s+you\s+for\s+watching|thanks\s+for\s+watching|please\s+like\s+and\s+subscribe|subtitles\s+by\s+amara\.org)[.!]?",
        re.IGNORECASE,
    ),
)

_UK_POSTCODE_SPACED = re.compile(
    r"\b([A-Za-z]{1,2})\s*(\d[A-Za-z\d]?)\s*(\d)\s*([A-Za-z])\s*([A-Za-z])\b"
)


@dataclass
class DomainLexicon:
    """Per-client deterministic lexicon for entity/brand/postcode accuracy."""

    hotwords: List[str] = field(default_factory=list)
    replacements: Dict[str, str] = field(default_factory=dict)
    normalize_uk_postcodes: bool = False
    max_fuzzy_ratio: float = 0.84

    @classmethod
    def from_json(cls, path: str | Path) -> "DomainLexicon":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            hotwords=list(raw.get("hotwords") or []),
            replacements=dict(raw.get("replacements") or {}),
            normalize_uk_postcodes=bool(raw.get("normalize_uk_postcodes", False)),
            max_fuzzy_ratio=float(raw.get("max_fuzzy_ratio", 0.84)),
        )

    def as_initial_prompt(self) -> Optional[str]:
        if not self.hotwords:
            return None
        return "Domain terms: " + ", ".join(self.hotwords[:80]) + "."


def is_known_hallucination(text: str) -> bool:
    low = re.sub(r"[^\w\s]", "", (text or "").lower()).strip()
    if not low:
        return False
    return any(h in low for h in _KNOWN_HALLUCINATIONS)


def apply_domain_postproc(
    text: str,
    lexicon: Optional[DomainLexicon] = None,
    speech_ratio: float = 1.0,
) -> str:
    """Clean repetition loops, suppress silence hallucinations, and apply deterministic lexicon fixes."""
    out = re.sub(r"\s+", " ", (text or "").strip())
    if not out:
        return ""

    # Suppress classic Whisper YouTube/subtitle hallucinations both on silent spans and injected clauses
    if speech_ratio < 0.04 and is_known_hallucination(out):
        return ""
    for pat in _HALLUCINATION_CLAUSE_RES:
        out = pat.sub(" ", out)
    out = re.sub(r"\s+", " ", out).strip()
    if not out:
        return ""

    # Collapse pathological 4+ consecutive identical word/phrase repetition loops
    out = re.sub(r"\b(\w+(?:\s+\w+){0,3})(?:\s+\1){3,}\b", r"\1", out, flags=re.IGNORECASE)

    if lexicon is None:
        return out

    # 1. Exact deterministic replacements (case-insensitive word boundary)
    for src, dst in lexicon.replacements.items():
        if src:
            out = re.sub(r"\b" + re.escape(src) + r"\b", dst, out, flags=re.IGNORECASE)

    # 2. Careful single-token fuzzy correction strictly against registered domain hotwords (len >= 5)
    single_hw = [hw for hw in lexicon.hotwords if " " not in hw and len(hw) >= 5]
    if single_hw:
        hw_low = [(hw, hw.lower()) for hw in single_hw]
        tokens = out.split(" ")
        repaired: List[str] = []
        for tok in tokens:
            m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9'-]+)([^A-Za-z0-9]*)$", tok)
            if not m or len(m.group(2)) < 5:
                repaired.append(tok)
                continue
            pre, core, post = m.groups()
            cl = core.lower()
            best_hw, best_r = None, 0.0
            for hw, hwl in hw_low:
                if abs(len(cl) - len(hwl)) > 2 or cl[0] != hwl[0]:
                    continue
                r = SequenceMatcher(None, cl, hwl).ratio()
                if r > best_r:
                    best_r, best_hw = r, hw
            if best_hw is not None and best_r >= lexicon.max_fuzzy_ratio:
                repaired.append(f"{pre}{best_hw}{post}")
            else:
                repaired.append(tok)
        out = " ".join(repaired)

    # 3. Optional UK postcode formatting ('s w 1 a 1 a a' -> 'SW1A 1AA')
    if lexicon.normalize_uk_postcodes:
        out = _UK_POSTCODE_SPACED.sub(lambda m: f"{m.group(1).upper()}{m.group(2).upper()} {m.group(3)}{m.group(4).upper()}{m.group(5).upper()}", out)

    return out.strip()
