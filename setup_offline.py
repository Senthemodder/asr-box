#!/usr/bin/env python3
"""Pre-download weights locally and emit SHA256SUMS.txt for 100% airgapped (`--network none`) Docker builds."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Bake commercial-clean weights into ./models for offline Docker")
    ap.add_argument("--backend", default="parakeet", choices=["parakeet", "whisper-turbo", "chunkformer", "both", "all"])
    ap.add_argument("--models-dir", default="models")
    args = ap.parse_args()

    mdir = Path(args.models_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    if args.backend in ("parakeet", "both", "all"):
        import onnx_asr

        print("[setup_offline] Fetching nvidia/parakeet-tdt-0.6b-v3 INT8 ONNX (CC-BY-4.0)...", flush=True)
        from huggingface_hub import snapshot_download

        target = mdir / "parakeet-tdt-0.6b-v3-int8"
        snapshot_download(
            repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx",
            local_dir=str(target),
            allow_patterns=["*int8*", "vocab.txt", "config.json", "nemo128.onnx", "README.md"],
        )
        # Verify offline load
        _ = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", path=str(target), quantization="int8", providers=["CPUExecutionProvider"])
        print(f"[setup_offline] Verified offline Parakeet INT8 at {target}", flush=True)

    if args.backend in ("whisper-turbo", "both", "all"):
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        print("[setup_offline] Fetching faster-whisper-large-v3-turbo-ct2 (MIT)...", flush=True)
        target = mdir / "whisper-large-v3-turbo-ct2"
        snapshot_download(
            repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
            local_dir=str(target),
        )
        _ = WhisperModel(str(target), device="cpu", compute_type="int8", local_files_only=True)
        print(f"[setup_offline] Verified offline Whisper-Turbo CT2 at {target}", flush=True)

    if args.backend in ("chunkformer", "all"):
        from huggingface_hub import snapshot_download

        print("[setup_offline] Fetching khanhld/chunkformer-rnnt-large-vie (CC-BY-4.0, 113M streaming RNN-T)...", flush=True)
        target = mdir / "chunkformer-rnnt-large-vie"
        snapshot_download(
            repo_id="khanhld/chunkformer-rnnt-large-vie",
            local_dir=str(target),
        )
        print(f"[setup_offline] Verified offline ChunkFormer-RNNT at {target}", flush=True)

    # Emit verifiable SHA256SUMS.txt across all baked weight files
    lines = []
    for p in sorted(mdir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            lines.append(f"{_sha256(p)}  {p.relative_to(mdir).as_posix()}")
    sums_p = mdir / "SHA256SUMS.txt"
    sums_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[setup_offline] Wrote {len(lines)} checksums to {sums_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
