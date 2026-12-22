# asr-box — Zero-Egress Commercial-Clean Offline Telephony ASR

Self-hosted, airgap-ready speech-to-text built for **8 kHz G.711 PSTN / VoIP telephony** and sensitive clinical, financial, or call-center audio that **cannot leave your VPC**.

- **Zero external network calls at runtime:** runs with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and Docker `--network none`. Every baked weight file is pinned in `models/SHA256SUMS.txt`.
- **100% commercial-clean licenses (`0` AGPL / `0` Non-Commercial):** MIT code + `nvidia/parakeet-tdt-0.6b-v3` (`CC-BY-4.0` via `onnx-asr`), `openai/whisper-large-v3-turbo` (`MIT` via `faster-whisper` / CTranslate2), and `snakers4/silero-vad` (`MIT`). Verified automatically by `python license_audit.py`.
- **Drop-in OpenAI-compatible HTTP API:** swap `base_url` to `http://127.0.0.1:8000/v1` and keep calling `POST /v1/audio/transcriptions` (`json`, `verbose_json`, or `text`).
- **8 GB GPU telephony fine-tuner included:** `train_telephony.py` adapts `whisper-large-v3-turbo` or `erax-ai/EraX-WoW-Turbo-V1.1` (`MIT`) to noisy 8 kHz G.711 μ-law domain speech inside **3.32 GB VRAM** (zero-dependency full-32-layer + decoder LoRA `r=64` + unfrozen `conv1/conv2` 8 kHz frontend + EMA weight averaging, losslessly merged 1:1 back into standard Whisper weights) and exports ready-to-serve **819 MB INT8** and **1.62 GB FP16** CTranslate2 directories.
- **Self-verifiable benchmark harness:** run `bench.py` on **your own private recordings locally** (no files ever uploaded to third parties) to generate side-by-side transcripts, WER deltas, silence hallucination counts, and a standalone `report.html` + `report.json`.

---

## Verified 8 kHz Telephony Benchmarks (Reproducible Public Data)

All benchmarks below were executed offline (`HF_HUB_OFFLINE=1`) on an **ASUS ROG Strix G16 (NVIDIA RTX 5060 Laptop GPU, 8 GB VRAM)** on speaker-disjoint, commercially-licensed public test sets degraded to **8 kHz ITU-T G.711 μ-law + call-center pink noise (12 dB SNR)** plus **3 pure 6-second 440 Hz PSTN hold-tone silence traps**.

### 1. Vietnamese Real Clinical Telephony (`leduckhai/VietMed`, MIT — 200 unseen test calls, 1,264.0s)

Stock Whisper collapses on noisy 8 kHz Vietnamese phone calls, injecting Vietnamese YouTube outro spam (*"Hãy subscribe cho kênh Ghiền Mì Gõ..."*, *"Cảm ơn các bạn đã theo dõi."*, *"lalaschool"*) into **31 / 200 (15.5%) calls at `beam=1`** and **63 / 200 (31.5%) calls at `beam=5`**, plus **3 / 3 hold-tone clips**. Notice the full 3-round progression below: **Silero VAD alone kills hold-tone traps (`3/3 → 0/3`) but cannot fix 8 kHz acoustic mismatch; full-32-layer + `conv1/conv2` LoRA (`r=64`) + EMA (`0.992`) on `erax-ai/EraX-WoW-Turbo-V1.1` (`MIT`) across all `5,685` `VietMed` `train+dev` calls (`34` speakers, zero overlap with `test`) crushes WER down to `6.11%` (`FP16`, `9.0x RT`) / `6.19%` (`819 MB INT8`, `9.1x RT`) — an `-87.1%` relative error cut vs Stock `beam=5` (`47.38%`) with `0 / 200` YouTube spam**.

| System (`bench.py`, CUDA RTX 5060) | Precision / Beam | 8 kHz WER | Delta vs Stock | YouTube Spam in Real Calls | Hold-Tone Traps | Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stock `faster-whisper` (`whisper-large-v3-turbo`, no VAD) | `int8` / `beam=1` | `35.25%` | baseline (`beam=1`) | `31 / 200` (`15.5%`) | `3 / 3` | `10.6x RT` |
| Stock `faster-whisper` (`whisper-large-v3-turbo`, no VAD) | `int8` / `beam=5` | `47.38%` | baseline (`beam=5`) | `63 / 200` (`31.5%`) | `3 / 3` | `9.5x RT` |
| `asr-box` Zero-Shot (`whisper-turbo` + Silero VAD) | `int8` / `beam=1` | `36.81%` | `+162.8 bps` | stripped | **`0 / 3`** | `9.2x RT` |
| `asr-box` R1 (`whisper-turbo`, 2,400 clips / 13 spk, bottom-16 frozen) | `int8` / `beam=1` | `17.27%` | `-1,797.7 bps` | **`0 / 200` (`0.0%`)** | **`0 / 3`** | `9.35x RT` |
| `asr-box` R2 (`whisper-turbo` + LoRA `r=64`, 5,685 clips / 34 spk) | `int8` / `beam=5` | `11.27%` | `-3,610.5 bps` | **`0 / 200` (`0.0%`)** | **`0 / 3`** | `8.3x RT` |
| **`asr-box` R3 (`EraX-WoW-Turbo-V1.1` + LoRA `r=64` + EMA, 5,685 clips)** | **`int8` (819 MB) / `beam=1`** | **`6.19%`** | **`-2,905.5 bps` (-82.4% rel.)** | **`0 / 200` (`0.0%`)** | **`0 / 3`** | **`9.1x RT`** |
| **`asr-box` R3 (`EraX-WoW-Turbo-V1.1` + LoRA `r=64` + EMA, 5,685 clips)** | **`fp16` (1.62 GB) / `beam=5`** | **`6.11%`** | **`-4,126.8 bps` (-87.1% rel.)** | **`0 / 200` (`0.0%`)** | **`0 / 3`** | **`9.0x RT`** |

*HF greedy `<|notimestamps|>` evaluation inside `train_telephony.py` on the exact same 200 unseen 8 kHz `VietMed` calls: Stock `whisper-large-v3-turbo` `71.52%` → R1 `16.78%` → R2 `11.40%` → `EraX-WoW-Turbo-V1.1` Step-0 `9.79%` → **R3 `6.02% WER` (`-6,550 bps` / `-91.6%` relative cut vs Stock, `3.32 GB` peak VRAM, `540` steps)**. On `FP16 beam=5`, **`160 / 200` (`80.0%`)** unseen 8 kHz calls achieve `<= 10%` WER, **`119 / 200` (`59.5%`)** achieve `<= 5%` WER, and **`67 / 200` (`33.5%`)** are exact `0.0%` WER verbatim transcripts.*

#### Real Side-by-Side Unseen Call Samples (`leduckhai/VietMed` test, 8 kHz G.711 μ-law 12 dB SNR)

| Clip | Ground Truth Reference | Stock `faster-whisper` (`beam=5`, No VAD) | `asr-box` R3 (`custom-ct2`, 819 MB INT8) |
| --- | --- | --- | --- |
| `vi_test_000055` | *của một cuộc trao đổi và chỉ khi trao đổi bác sĩ mới hiểu hơn về nhu cầu thuốc điều trị của riêng bạn với em* | *Hãy subscribe cho kênh Ghiền Mì Gõ Để không bỏ lỡ những video hấp dẫn* (`100.0% WER`) | *của một cuộc trao đổi và chỉ khi trao đổi bác sĩ mới hiểu hơn về nhu cầu thuốc điều trị của riêng bạn với em* (**`0.0% WER`**) |
| `vi_test_000004` | *tôi hỏi tôi làm công việc văn phòng hay ngồi nhiều thì có cách nào phòng tránh bệnh thuyên tắc huyết khối* | *Nếu tôi hỏi tôi làm công việc văn phòng hay ngồi nhiều thì có cách nào phòng tránh bệnh thuyên tắc?* (`13.6% WER`, drops *"huyết khối"*) | *tôi hỏi tôi làm công việc văn phòng hay ngồi nhiều thì có cách nào phòng tránh bệnh thuyên tắc huyết khối* (**`0.0% WER`**) |
| `vi_test_000142` | *phụ khoa ví dụ như u nang buồng trứng u xơ tử cung hoặc là ra máu bất thường đường sinh dục còn với* | *phụ khoa ví dụ như ung thư tử cung...* (`29.2% WER`, misses *"u nang buồng trứng"*) | *phụ khoa ví dụ như u nang buồng trứng u xơ tử cung hoặc là ra máu bất thường đường sinh dục đấy còn* (**`8.3% WER`**) |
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

Verified offline (`HF_HUB_OFFLINE=1`) server response on G16 RTX 5060 (`5.0s` 8 kHz Vietnamese clinical clip `vi_test_000004`, R3 `819 MB` INT8):
- `GET /health` → `{"status": "ok", "version": "1.0.0", "backend": "custom-ct2", "device": "cuda", "offline_mode": true, "commercial_license": "MIT / Apache-2.0 / CC-BY-4.0 (0 AGPL)"}`
- `POST /v1/audio/transcriptions` → **`556.5 ms`** (`rtf: 0.1113`, **`8.98x RT`**, `speech_ratio: 1.0`, **`0.0% WER`** verbatim clinical transcript)

### 5. Fine-Tune on Your Own Domain Audio (Fits Inside 8 GB VRAM)

```bash
pip install -r requirements-train.txt

# Reproducible MIT single-digit run (EraX-WoW-Turbo-V1.1 + LoRA r=64 + EMA 0.992 on all 5,685 VietMed clips -> 6.11% WER):
python train_telephony.py \
  --base-model erax-ai/EraX-WoW-Turbo-V1.1 \
  --public-dataset vietmed \
  --lora-rank 64 --lora-alpha 128 --ema-decay 0.992 --export-quant both \
  --steps 540 --batch-size 4 --grad-accum 4 --lr 2.0e-4 --max-train-per-lang 0

# Or bring your own private CSV manifests (id,audio_path,reference,language):
python train_telephony.py \
  --train-manifest ./private/train.csv \
  --val-manifest ./private/val.csv \
  --lora-rank 64 --ema-decay 0.992 --steps 540 --out-dir ./runs/custom_domain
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
