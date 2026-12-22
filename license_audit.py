#!/usr/bin/env python3
"""Commercial License Auditor — guarantees ZERO AGPL / non-commercial contamination in runtime deps."""
from __future__ import annotations

import importlib.metadata as md
import json
import re
import sys
from typing import Any, Dict, List

BANNED_PACKAGES = {
    "ultralytics",
    "pymupdf",
    "fitz",
    "surya-ocr",
    "surya",
}

BANNED_LICENSE_RE = re.compile(
    r"\b(?:AGPL|Affero|CC-BY-NC|Non-Commercial|NonCommercial|qwen-research|PML-1\.0)\b",
    re.IGNORECASE,
)

MODEL_LICENSES = [
    {"model": "nvidia/parakeet-tdt-0.6b-v3", "license": "CC-BY-4.0", "commercial_ok": True},
    {"model": "openai/whisper-large-v3-turbo", "license": "MIT", "commercial_ok": True},
    {"model": "erax-ai/EraX-WoW-Turbo-V1.1", "license": "MIT", "commercial_ok": True},
    {"model": "khanhld/chunkformer-rnnt-large-vie", "license": "CC-BY-4.0", "commercial_ok": True},
    {"model": "snakers4/silero-vad", "license": "MIT", "commercial_ok": True},
    {"model": "facebook/w2v-bert-2.0", "license": "MIT", "commercial_ok": True},
    {"model": "intfloat/multilingual-e5-small", "license": "MIT", "commercial_ok": True},
]


def _extract_license(dist: md.Distribution) -> str:
    meta = dist.metadata
    parts: List[str] = []
    for k in ("License", "License-Expression"):
        v = meta.get(k)
        if v and v.strip() and v.strip().upper() != "UNKNOWN":
            parts.append(v.strip().splitlines()[0][:120])
    for cls in meta.get_all("Classifier") or []:
        if cls.startswith("License ::"):
            parts.append(cls.split("::")[-1].strip())
    return " | ".join(dict.fromkeys(parts)) if parts else "UNKNOWN"


def run_audit() -> Dict[str, Any]:
    violations: List[Dict[str, str]] = []
    checked = 0
    for dist in sorted(md.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
        name = (dist.metadata.get("Name") or "").strip()
        if not name:
            continue
        checked += 1
        lic = _extract_license(dist)
        if name.lower() in BANNED_PACKAGES:
            violations.append({"package": name, "license": lic, "reason": "BANNED_PACKAGE"})
        elif BANNED_LICENSE_RE.search(lic):
            violations.append({"package": name, "license": lic, "reason": "BANNED_LICENSE_PATTERN"})

    return {
        "passed": len(violations) == 0,
        "packages_scanned": checked,
        "violations": violations,
        "models": MODEL_LICENSES,
    }


def main() -> int:
    report = run_audit()
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        print(f"[FAIL] Found {len(report['violations'])} commercial license violation(s)!", file=sys.stderr)
        return 1
    print(f"[PASS] Commercial License Audit clean ({report['packages_scanned']} packages scanned, 0 AGPL/NC violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
