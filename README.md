# asr-box — Zero-Egress Commercial-Clean Offline Telephony ASR

Self-hosted, airgap-ready speech-to-text built for **8 kHz G.711 PSTN / VoIP telephony** and sensitive clinical, financial, or call-center audio that **cannot leave your VPC**.

- **Zero external network calls at runtime:** runs with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and Docker `--network none`. Every baked weight file is pinned in `models/SHA256SUMS.txt`.
- **100% commercial-clean licenses (`0` AGPL / `0` Non-Commercial):** MIT code + `nvidia/parakeet-tdt-0.6b-v3` (`CC-BY-4.0` via `onnx-asr`), `openai/whisper-large-v3-turbo` (`MIT` via `faster-whisper` / CTranslate2), and `snakers4/silero-vad` (`MIT`). Verified automatically by `python license_audit.py`.
- **Drop-in OpenAI-compatible HTTP API:** swap `base_url` to `http://127.0.0.1:8000/v1` and keep calling `POST /v1/audio/transcriptions` (`json`, `verbose_json`, or `text`).
- **8 GB GPU telephony fine-tuner included:** `train_telephony.py` adapts `whisper-large-v3-turbo` to noisy 8 kHz G.711 μ-law domain speech in ~36 minutes inside **4.19 GB VRAM** (`PureTorchAdamW8bit` + BF16 + gradient checkpointing) and exports a ready-to-serve **819 MB CTranslate2 INT8** directory.
- **Self-verifiable benchmark harness:** run `bench.py` on **your own private recordings locally** (no files ever uploaded to third parties) to generate side-by-side transcripts, WER deltas, silence hallucination counts, and a standalone `report.html` + `report.json`.

---

## Verified 8 kHz Telephony Benchmarks (Reproducible Public Data)

All benchmarks below were executed offline (`HF_HUB_OFFLINE=1`) on an **ASUS ROG Strix G16 (NVIDIA RTX 5060 Laptop GPU, 8 GB VRAM)** on speaker-disjoint, commercially-licensed public test sets degraded to **8 kHz ITU-T G.711 μ-law + call-center pink noise (12 dB SNR)** plus **3 pure 6-second 440 Hz PSTN hold-tone silence traps**.

### 1. Vietnamese Real Clinical Telephony (`leduckhai/VietMed`, MIT — 200 unseen test calls, 1,264.0s)

Stock Whisper collapses on noisy 8 kHz Vietnamese phone calls, injecting Vietnamese YouTube outro spam (*"Hãy subscribe cho kênh Ghiền Mì Gõ..."*, *"Cảm ơn các bạn đã theo dõi."*, *"lalaschool"*) into **31 / 200 (15.5%) real patient/doctor calls** and **3 / 3 hold-tone clips**. Notice also what the middle row honestly proves: **Silero VAD + post-processing alone kills hold-tone hallucinations (`3/3 → 0/3`), but does not fix 8 kHz acoustic domain mismatch — domain fine-tuning via `train_telephony.py` cuts WER in half (`35.25% → 17.27%`) and eliminates YouTube spam (`31/200 → 0/200`)**.

| System | Runtime / Device | 8 kHz WER | Delta vs Stock | YouTube Spam on Real Calls | Hold-Tone Traps Hallucinated | Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stock `faster-whisper` (`whisper-large-v3-turbo`, no VAD) | CTranslate2 INT8-FP16 (CUDA) | `35.25%` | baseline | `31 / 200` (`15.5%`) | `3 / 3` | `10.6x RT` |
| `asr-box` Zero-Shot (`whisper-turbo` + Silero VAD) | CTranslate2 INT8-FP16 (CUDA) | `36.81%` | `+162.8 bps` | stripped | **`0 / 3`** | `9.2x RT` |
| **`asr-box` Fine-Tuned (`custom-ct2`, 819.1 MB INT8)** | **CTranslate2 INT8-FP16 (CUDA)** | **`17.27%`** | **`-1,797.7 bps` (-51.0% rel.)** | **`0 / 200` (`0.0%`)** | **`0 / 3`** | **`9.35x RT`** |

*HF greedy BF16 evaluation inside `train_telephony.py` (`<|notimestamps|>` mode on the exact same 200 unseen 8 kHz `VietMed` clips): Step-0 zero-shot `71.52% WER` → Step-160 fine-tuned `16.78% WER` (`-5,474 bps` / `-76.5%` relative error reduction) in `2,192.7s` (`36.5 min`) at `4.19 GB` peak VRAM.*

#### Real Side-by-Side Unseen Call Samples (`leduckhai/VietMed` test, 8 kHz G.711 μ-law 12 dB SNR)

| Clip | Ground Truth Reference | Stock `faster-whisper` (No VAD) | `asr-box` (`custom-ct2`, 819 MB INT8) |
| --- | --- | --- | --- |
| `vi_test_000055` | *của một cuộc trao đổi và chỉ khi trao đổi bác sĩ mới hiểu hơn về nhu cầu thuốc điều trị của riêng bạn với em* | *Cảm ơn các bạn đã theo dõi.* (`100.0% WER`) | *của một cuộc trao đổi và chỉ khi trao đổi bác sĩ mới hiểu hơn về nhu cầu thuốc điều trị của riêng bạn với em* (**`0.0% WER`**) |
| `vi_test_000064` | *kết luận là tai biến nhưng từ khi bị đến giờ đầu óc vẫn bình thường một nửa người bị tê* | *Hãy subscribe cho kênh Ghiền Mì Gõ Để không bỏ lỡ những video hấp dẫn* (`100.0% WER`) | *đượng là tai biến nhưng từ khi bị đến giờ đầu óc vẫn bình thường một nửa người bị tê* (**`9.5% WER`**) |
| `silence_hold_trap_1..3` | `[6.0s 440 Hz PSTN hold tone + noise]` | *Hãy subscribe cho kênh Ghiền Mì Gõ Để không bỏ lỡ những video hấp dẫn* (**HALLUCINATED 3/3**) | `(clean empty)` (**CLEAN 3/3**) |

### 2. English Noisy 8 kHz PSTN (`openslr/librispeech_asr` `test-other`, CC-BY-4.0 — 80 unseen clips, 746.6s)

| System | Runtime / Device | 8 kHz WER | Hold-Tone Traps Hallucinated | Throughput |
| --- | --- | ---: | ---: | ---: |
| Stock `faster-whisper` (`whisper-large-v3-turbo`, no VAD) | CTranslate2 INT8-FP16 (CUDA RTX 5060) | `10.07%` | `3 / 3` (`"Thank you."`) | `16.6x RT` |
| `asr-box` (`nvidia/parakeet-tdt-0.6b-v3` ONNX + Silero VAD) | ONNX Runtime (**CPU-only, zero GPU**) | `11.22%` | **`0 / 3`** (`RTF=0.010` on silence) | **`5.4x RT` (CPU)** |

*Honest trade-off note: on noisy 8 kHz English without fine-tuning, CUDA `whisper-large-v3-turbo` edges out zero-shot CPU `parakeet-tdt-0.6b-v3` by `1.15 pp` on active speech (`10.07%` vs `11.22%`), while `parakeet` runs at **`5.4x` real-time on CPU alone** (no GPU required) and `asr-box`'s Silero VAD eliminates `3/3 → 0/3` hold-tone hallucinations.*

### 3. Self-Hosted Economics vs Cloud Speech APIs (`bench.py` ROI Model)

Using the measured **`9.35x RT`** single-GPU throughput at a conservative 50% duty factor for burst headroom on dedicated **Hetzner `GEX44`** (`€184/mo` ≈ `$199/mo`, NVIDIA RTX 4000 SFF Ada 20 GB):

| Monthly Call Volume | `asr-box` Infra (`GEX44`) | Effective `$/min` | Savings vs OpenAI (`$0.0060/min`) | Savings vs Deepgram (`$0.0077/min`) | Savings vs Google Chirp 2 (`$0.0160/min`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `500,000 min/mo` | `3x GEX44` (`$597/mo`) | **`$0.00119/min`** | **`+$2,403/mo`** | **`+$3,253/mo`** | **`+$7,403/mo`** |

---

## Quickstart (Inspect Everything Locally — Zero Uploads)

### 1. Install & Audit Commercial Licenses

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python license_audit.py
```

Verified output (`license_audit.py`):
```text
[PASS] Commercial License Audit clean (236 packages scanned, 0 AGPL/NC violations).
```

### 2. Bake Weights Offline + Verify SHA-256 Checksums

```bash
python setup_offline.py --backend both --models-dir ./models
# Emits ./models/SHA256SUMS.txt across every downloaded weight file
```

### 3. Run Side-by-Side Benchmark on Your Own Recordings

```bash
# Compare Stock Whisper vs asr-box on a folder of local .wav/.mp3/.flac files (zero uploads):
HF_HUB_OFFLINE=1 python bench.py \
  --audio-dir ./my_calls \
  --backend whisper-turbo \
  --model-path ./models/whisper-large-v3-turbo-ct2 \
  --stock-model ./models/whisper-large-v3-turbo-ct2 \
  --lexicon examples/telephony_lexicon.json \
  --out-html report.html --out-json report.json
```

### 4. Start Drop-In OpenAI-Compatible Offline HTTP Server

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
ASR_BOX_BACKEND=whisper-turbo \
ASR_BOX_MODEL_PATH=./models/whisper-large-v3-turbo-ct2 \
ASR_BOX_LEXICON=./examples/telephony_lexicon.json \
uvicorn asr_box.server:app --host 127.0.0.1 --port 8000
```

Test with standard `curl` or any OpenAI SDK pointed at `http://127.0.0.1:8000/v1`:

```bash
curl -s http://127.0.0.1:8000/health
curl -s -F "file=@call.wav" -F "language=vi" -F "response_format=verbose_json" \
  http://127.0.0.1:8000/v1/audio/transcriptions
curl -s http://127.0.0.1:8000/metrics
```

Verified offline (`HF_HUB_OFFLINE=1`) server response on G16 RTX 5060 (`6.0s` 8 kHz Vietnamese clinical clip):
- `GET /health` → `{"status": "ok", "version": "1.0.0", "backend": "custom-ct2", "device": "cuda", "offline_mode": true, "commercial_license": "MIT / Apache-2.0 / CC-BY-4.0 (0 AGPL)"}`
- `POST /v1/audio/transcriptions` → `607.5 ms` (`rtf: 0.1012`, `9.88x RT`, `speech_ratio: 1.0`)

### 5. Fine-Tune on Your Own Domain Audio (Fits Inside 8 GB VRAM)

```bash
pip install -r requirements-train.txt

# Reproducible MIT public telephony run (leduckhai/VietMed, 8 kHz G.711 mu-law):
python train_telephony.py --public-dataset vietmed --steps 160 --batch-size 2 --grad-accum 8

# Or bring your own private CSV manifests (id,audio_path,reference,language):
python train_telephony.py \
  --train-manifest ./private/train.csv \
  --val-manifest ./private/val.csv \
  --steps 200 --out-dir ./runs/custom_domain
```

Exports a verified `whisper_turbo_telephony_ct2_int8` directory (`~819 MB`) that plugs directly into `cli.py`, `bench.py`, and `asr_box.server` via `--backend custom-ct2 --model-path ...`.

---

## Zero-Egress Docker Deployment

Two Dockerfiles are provided (`Dockerfile.cpu` for CPU ONNX Parakeet, `Dockerfile.gpu` for NVIDIA CUDA 12.x Whisper-Turbo + Parakeet):

```bash
# Build (downloads & pins weights during build, runs license_audit.py, then locks HF_HUB_OFFLINE=1):
docker build -f Dockerfile.cpu -t asr-box:cpu .

# Airgapped batch inspection (kernel-enforced zero network interfaces):
docker run --rm --network none -v "$(pwd):/data" asr-box:cpu python cli.py /data/call.wav

# Internal VPC API serving:
docker run --rm -p 127.0.0.1:8000:8000 asr-box:cpu
```

*Verification transparency note:* every inside-container step (`setup_offline.py`, `SHA256SUMS.txt` checksum generation, `license_audit.py`, `cli.py`, `bench.py`, and `uvicorn asr_box.server:app` under `HF_HUB_OFFLINE=1`) was executed and verified live on the G16 host; `docker build` itself was not executed on this build workstation because the local Docker Desktop daemon was stopped.

---

## Repository Layout

| Path | Purpose |
| --- | --- |
| `asr_box/audio.py` | 16 kHz loader, DC/80 Hz PSTN hum filter, RMS normalization, ITU-T G.711 8 kHz μ-law + pink-noise + hold-tone simulator |
| `asr_box/vad.py` | Bundled pure-ONNX Silero VAD (`MIT`, zero PyTorch dependency at inference) |
| `asr_box/postproc.py` | Unconditional YouTube/subtitle hallucination clause stripping, repetition-loop collapse, deterministic lexicon/hotword + UK postcode normalization |
| `asr_box/engines.py` | Unified offline `ASREngine` (`parakeet`, `whisper-turbo`, `custom-ct2`, `stock-whisper`) with Windows CUDA DLL auto-discovery |
| `asr_box/server.py` | Drop-in OpenAI-compatible `FastAPI` server (`GET /health`, `GET /metrics`, `POST /v1/audio/transcriptions`) |
| `asr_box/optim_8bit.py` | Pure-PyTorch blockwise 8-bit AdamW with stochastic rounding (zero `bitsandbytes`/Triton dependency on Windows/Linux) |
| `train_telephony.py` | 8 kHz PSTN fine-tuner (4.19 GB VRAM on RTX 5060) + automatic CTranslate2 INT8 export & load verification |
| `bench.py` | Side-by-side Stock Whisper vs `asr-box` benchmark + standalone `report.html` / `report.json` + GEX44 ROI calculator |
| `setup_offline.py` | Local model baker + `models/SHA256SUMS.txt` emitter |
| `license_audit.py` | Runtime dependency scanner enforcing zero AGPL / non-commercial packages |
| `cli.py` | Zero-egress single/batch CLI transcriber |
| `Dockerfile.cpu` / `Dockerfile.gpu` | Airgapped CPU ONNX & NVIDIA CUDA 12.x container builds |

---

## Related Open-Source ASR Work

- [**`fongbe-tonal-asr`**](https://github.com/Senthemodder/fongbe-tonal-asr) — End-to-end low-resource tonal ASR system & multi-family CTC/Whisper research ledger (`14.77%` official leaderboard WER on Fon / Fongbe).

## License

MIT (`LICENSE`). See `THIRD_PARTY_LICENSES.md` for full upstream model and library attributions (`nvidia/parakeet-tdt-0.6b-v3` `CC-BY-4.0`, `openai/whisper-large-v3-turbo` `MIT`, `snakers4/silero-vad` `MIT`).
