# asr-box — Zero-Egress Commercial-Clean Offline Telephony ASR

Self-hosted, airgap-ready **two-tier** speech-to-text built for **8 kHz G.711 PSTN / VoIP telephony** and sensitive clinical, financial, or call-center audio that **cannot leave your VPC**:

1. **Tier 1 — Live Streaming Voicebot / Agent-Assist (`WS /v1/audio/stream`, `35–59 ms` GPU / `53–68 ms` PURE CPU):** True stateful causal chunk-streaming `khanhld/chunkformer-rnnt-large-vie` (`CC-BY-4.0`, `113M` params) running EITHER on **GPU (`2.09 ms` static CUDA Graph encoder replay, `35.3 ms` EOS TCP, `20` simultaneous calls at `127 ms` p99)** OR on **PURE CPU with ZERO GPU and ZERO PyTorch (`121 MB` INT8 ONNX via `export_streaming_onnx.py` + pure-NumPy Kaldi fbank — `53.0 ms` p50 / `81.4 ms` p95 EOS TCP, `16.4x` real-time, and `32` simultaneous live `ulaw_8k` phone calls at `66.8 ms` p50 / `167.0 ms` p99 EOS on a 4-core Intel Tiger Lake AVX-512 VNNI laptop CPU!)**. Supports raw `pcm16_16k`, `pcm16_8k`, and native Asterisk/Twilio ITU-T G.711 `ulaw_8k` RTP frames + incremental narrowband hold-tone & Silero VAD guard + `< 0.3 ms` **Vietnamese Telephony ITN** (`?itn=true`).
2. **Tier 2 — Post-Call / Clinical QA & Stereo SIP Diarization (`POST /v1/audio/transcriptions`, `6.11%` GPU / `13.20%` CPU):** Drop-in OpenAI-compatible HTTP API supporting GPU `erax-ai/EraX-WoW-Turbo-V1.1` (`MIT`, `6.11%` 8 kHz WER, `9.0x RT`), **zero-PyTorch CPU-only `chunkformer-onnx`** (`13.20%` 8 kHz VN WER, `10.9x–16.4x RT` on 4 CPU cores), and CPU-only `nvidia/parakeet-tdt-0.6b-v3` (`CC-BY-4.0`, `5.4x RT` EN/EU), with native **2-channel Stereo SIP Agent/Caller diarization** (`diarize=true`, Channel 0 = `agent`, Channel 1 = `caller`, plus mono turn-attribution fallback) and **Telephony ITN** (`itn=true`).
3. **Symbolic Decision AI & Deterministic CPU Policy Interpreter (`POST /v1/decide`, `WS /v1/audio/stream?decide=true`, `6.77 ms` CPU / `46.6 ms` TCP Voice→Action):** Zero-PyTorch **`62.96 MB` INT8 ONNX** dual-head neural router (`intfloat/multilingual-e5-small`, `MIT`, lossless Latin/Vietnamese vocab pruning `250k → 111.8k`, `0` tokenization mismatches) that emits compact 6–12 token symbolic action protocols (`DOM | ACT | INT | RISK | TONE | SLOTS`) instead of free-form generative prose, executed in **`0.245 ms`** by a hot-reloadable deterministic YAML CPU interpreter (`rules/clinic.yaml`, `rules/banking.yaml`) with **zero hallucination**, required-slot follow-up guards, and compliance-locked escalation/tool payloads.
4. **Airgapped Live Browser Demo Console (`GET /demo`, `0` external CDN requests):** Open `http://127.0.0.1:8000/demo` — even directly on a **4-core laptop with zero GPU and zero internet** — for live microphone / local `.wav` WebSocket Voice→Decision→Action streaming, Stereo SIP transcription, and interactive Clinic/Banking policy testing with DevTools proving **zero external egress**.

- **Zero external network calls at runtime:** runs with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and Docker `--network none`. Every baked weight file is pinned in `models/SHA256SUMS.txt`.
- **100% commercial-clean licenses (`0` AGPL / `0` Non-Commercial):** MIT code + `khanhld/chunkformer-rnnt-large-vie` (`CC-BY-4.0`), `erax-ai/EraX-WoW-Turbo-V1.1` (`MIT`), `nvidia/parakeet-tdt-0.6b-v3` (`CC-BY-4.0`), `openai/whisper-large-v3-turbo` (`MIT`), and `snakers4/silero-vad` (`MIT`). Verified automatically by `python license_audit.py` (`238` packages scanned, `0` violations).
- **8 GB GPU fine-tuners included for BOTH tiers:**
  - `train_streaming.py`: adapts `ChunkFormer-RNNT` (`113M`, `3.77 GB` peak VRAM) to strictly causal (`right_context=0`) 8 kHz G.711 μ-law telephony with `torchaudio.functional.rnnt_loss` + CTC + dual-mode self-distillation + on-GPU EMA (`42.19% → 15.19%` on `320ms` chunks; `24.90% → 12.81%` on `640ms` chunks).
  - `train_telephony.py`: adapts `whisper-large-v3-turbo` / `EraX-WoW-Turbo-V1.1` inside `3.32 GB` VRAM (full-32-layer + decoder LoRA `r=64` + unfrozen `conv1/conv2` + EMA) and exports `819 MB` INT8 and `1.62 GB` FP16 CTranslate2 directories (`6.11%` WER).
- **Self-verifiable benchmark harnesses:** run `bench_stream.py` (live localhost TCP WebSocket latency + WER), `bench_concurrency.py` (simultaneous multi-call stress test), and `bench.py` (side-by-side post-call Stock Whisper vs `asr-box` `report.html` + `report.json`) locally on **your own private recordings** (zero uploads).

---

## Verified 8 kHz Telephony Benchmarks (Reproducible Public Data)

All benchmarks below were executed offline (`HF_HUB_OFFLINE=1`) on an **ASUS ROG Strix G16 (NVIDIA RTX 5060 Laptop GPU, 8 GB VRAM)** on speaker-disjoint, commercially-licensed public test sets degraded to **8 kHz ITU-T G.711 μ-law + call-center pink noise (12 dB SNR)** plus **3 pure 6-second 440 Hz PSTN hold-tone silence traps**.

### 1. Tier 1 — Live WebSocket Streaming (`WS /v1/audio/stream`, `leduckhai/VietMed`, MIT — 200 unseen 8 kHz calls, 1,264.0s)

Measured end-to-end over **real localhost TCP WebSockets** (`bench_stream.py`, `HF_HUB_OFFLINE=1`), streaming live binary audio frames (`pcm16_16k` and native ITU-T G.711 `ulaw_8k` RTP) + `{"event": "eos"}` flush. Static-shape CUDA Graph capture (`_EncoderChunkGraph` in `asr_box/streaming.py`) cuts the 12-layer Conformer step from `93.1 ms` eager down to **`2.09 ms`** (`44.5x` speedup, `0.000000` max abs diff vs reference).

| Streaming System (`bench_stream.py`, CUDA RTX 5060, `right_context=0`) | Wire Codec / Cadence | 8 kHz Stream WER | Chunk TCP `p50 / p95` | **EOS → Final TCP `p50 / p95`** | Hold-Tone Traps |
| --- | --- | ---: | ---: | ---: | ---: |
| Zero-Shot `ChunkFormer-RNNT-Large-Vie` (`CC-BY-4.0`, no causal FT) | `pcm16_16k` / `320ms` (`c=4`) | `42.19%` | `13.0 / 24.4 ms` | `21.7 / 34.0 ms` | `2 / 3` (pre-tone-guard) |
| Zero-Shot `ChunkFormer-RNNT-Large-Vie` (`CC-BY-4.0`, no causal FT) | `ulaw_8k` / `320ms` (`c=4`) | `40.71%` | `13.6 / 26.4 ms` | `22.7 / 36.5 ms` | `2 / 3` (pre-tone-guard) |
| **`asr-box` Causal R1 (`train_streaming.py`, 5,685 VietMed calls)** | **`pcm16_16k` / `320ms` (`c=4`)** | **`15.19%`** (`-2,700 bps`) | **`20.5 / 42.0 ms`** | **`35.2 / 55.2 ms`** | **`0 / 3`** |
| **`asr-box` Causal R1 (`train_streaming.py`, 5,685 VietMed calls)** | **`ulaw_8k` (G.711 RTP) / `320ms` (`c=4`)** | **`15.90%`** (`-2,481 bps`) | **`21.3 / 43.0 ms`** | **`35.3 / 59.5 ms`** | **`0 / 3`** |
| **`asr-box` Causal R1 (`train_streaming.py`, 5,685 VietMed calls)** | **`pcm16_16k` / `640ms` (`c=8`)** | **`12.81%`** (`-1,209 bps`) | **`32.5 / 62.6 ms`** | **`55.2 / 83.4 ms`** | **`0 / 3`** |
| **`asr-box` Causal R1 (`train_streaming.py`, 5,685 VietMed calls)** | **`ulaw_8k` (G.711 RTP) / `640ms` (`c=8`)** | **`13.03%`** | **`37.7 / 71.5 ms`** | **`58.7 / 92.4 ms`** | **`0 / 3`** |
| **`asr-box` Causal R1 INT8 ONNX (PURE CPU, 4-core laptop, 0 GPU, 0 PyTorch)** | **`ulaw_8k` (G.711 RTP) / `320ms` (`c=4`)** | **`16.16%`** (`+0.26 pp` vs GPU) | **`29.3 / 43.9 ms`** (`10.9x RT`) | **`53.0 / 81.4 ms`** | **`0 / 3`** |
| **`asr-box` Causal R1 INT8 ONNX (PURE CPU, 4-core laptop, 0 GPU, 0 PyTorch)** | **`ulaw_8k` (G.711 RTP) / `640ms` (`c=8`)** | **`13.20%`** (`+0.17 pp` vs GPU) | **`39.0 / 58.1 ms`** (`16.4x RT`) | **`67.8 / 89.0 ms`** | **`0 / 3`** |

*Real live `ulaw_8k` WebSocket sample (`vi_test_utt_id_test_000001`, `37.3 ms` GPU / `53.0 ms` CPU EOS TCP, `0.0%` WER verbatim on both GPU BF16 and 4-core CPU INT8 ONNX):*
> REF: *tiêu hóa cũng là một trong những trường hợp lưu ý để nhận biết nguy cơ sớm tránh biến chứng nguy hiểm*
> HYP: *tiêu hóa cũng là một trong những trường hợp lưu ý để nhận biết nguy cơ sớm tránh biến chứng nguy hiểm*

*Honest latency & hardware note: `35.2–67.8 ms` is compute + TCP EOS latency once End-of-Speech fires; interim partials stream every `320 ms` (`c=4`) or `640 ms` (`c=8`) with `0 ms` right-context lookahead. INT8 ONNX (`121 MB` single-profile, `0.99927` FP32-vs-INT8 cosine parity, pure-NumPy Kaldi fbank `mean_diff = 3e-6` vs `torchaudio`) requires **zero PyTorch, zero CUDA, and zero GPU** — verified with `41` lightweight runtime packages (`0` AGPL/NC). By contrast, `809M` Whisper-v3-turbo (`EraX R3` CT2 INT8) pads every clip to `30s` and measures **`0.30x RT` on 8 CPU threads (`6.77%` WER)** — `54x` slower on CPU — so CPU-only deployments should use `chunkformer-onnx` (`10.9x–16.4x RT` on 4 cores) for both live streaming and Stereo SIP POST transcription, reserving `EraX R3` for GPU post-call QA or overnight CPU batch.*

### 2. Multi-Call Live WebSocket Concurrency Stress Test (`bench_concurrency.py` — GPU vs Zero-GPU CPU)

Simultaneous real-time paced (`320 ms` frame interval) `ulaw_8k` G.711 RTP WebSocket streams against ONE single offline `uvicorn` worker (`HF_HUB_OFFLINE=1`):

| Hardware / Runtime (1 Worker Process) | Simultaneous Live Calls (`ulaw_8k`, `320ms`) | Completed / Errors | **EOS `p50 / p95 / p99` TCP** | Peak VRAM / GPU |
| --- | ---: | ---: | ---: | ---: |
| **4-core Intel Tiger Lake CPU (Dell Latitude 7320, AVX-512 VNNI, 0 GPU, 0 PyTorch)** | **`8` concurrent calls** (`--threads 2`) | **`8 / 8` (`0` err)** | **`46.4 / 57.4 / 58.4 ms`** | **`0 MB` / `0%`** |
| **4-core Intel Tiger Lake CPU (Dell Latitude 7320, AVX-512 VNNI, 0 GPU, 0 PyTorch)** | **`16` concurrent calls** (`--threads 2`) | **`16 / 16` (`0` err)** | **`51.8 / 67.0 / 70.0 ms`** | **`0 MB` / `0%`** |
| **4-core Intel Tiger Lake CPU (Dell Latitude 7320, AVX-512 VNNI, 0 GPU, 0 PyTorch)** | **`32` concurrent calls** (`--threads 2`) | **`32 / 32` (`0` err)** | **`66.8 / 157.3 / 167.0 ms`** | **`0 MB` / `0%`** |
| 16-core Intel `i7-14650HX` CPU (AVX2-only, no AVX-512, 0 GPU) | `8` concurrent calls (`--threads 1`, no-spin) | `8 / 8` (`0` err) | `101.0 / 138.5 / 145.9 ms` | `0 MB` / `0%` |
| 16-core Intel `i7-14650HX` CPU (AVX2-only, no AVX-512, 0 GPU) | `16` concurrent calls (`--threads 1`, no-spin) | `16 / 16` (`0` err) | `145.2 / 268.8 / 272.6 ms` | `0 MB` / `0%` |
| NVIDIA RTX 5060 8 GB GPU (`CUDA Graph`, PyTorch BF16) | `10` concurrent calls | `10 / 10` (`0` err) | `61.7 / 117.6 / 140.7 ms` | `1,673 MB` / `23%` |
| NVIDIA RTX 5060 8 GB GPU (`CUDA Graph`, PyTorch BF16) | **`20` concurrent calls** | **`20 / 20` (`0` err)** | **`48.3 / 114.3 / 127.0 ms`** | **`1,919 MB` / `34%`** |
| NVIDIA RTX 5060 8 GB GPU (`CUDA Graph`, PyTorch BF16) | `30` concurrent calls | `30 / 30` (`0` err) | `86.2 / 359.4 / 523.6 ms` | `2,062 MB` / `33%` |

*Hardware architecture insight: INT8 ONNX Runtime releases the Python GIL completely and executes lock-free AVX-512 VNNI (`VPDPBUSD`) kernels across cores — so modern AVX-512 VNNI server CPUs (Intel Xeon Ice Lake/Sapphire Rapids, AMD EPYC Genoa/Turin, or even a 4-core Tiger Lake laptop) sustain **`16–32` simultaneous `< 170 ms` p99 live `ulaw_8k` phone calls per 4 cores with ZERO GPU**. Non-AVX-512 CPUs still achieve `< 150 ms` p99 at `8` simultaneous calls (`--threads 1`, `allow_spinning=0`).*

### 2b. Symbolic Decision AI & End-to-End Voice-to-Action on Pure CPU (`bench_decision.py`, 4-Core Laptop, 0 GPU, 0 PyTorch)

Instead of waiting `1,500–3,000 ms` for a generative LLM to stream polite prose (and risk hallucinating medical/financial advice), `asr-box` routes finalized transcripts through a **`62.96 MB` INT8 ONNX** dual-head Intent + Risk + BIO-Slot Router (`intfloat/multilingual-e5-small`, `MIT`) that emits compact symbolic protocol tokens (`DOM | ACT | INT | RISK | TONE | SLOTS`), which `asr_box/rules.py` executes deterministically in **`0.245 ms`** against hot-reloadable YAML rulebooks (`rules/clinic.yaml`, `rules/banking.yaml`):

| Metric (`HF_HUB_OFFLINE=1`, Dell Latitude 7320 4-core CPU, `--threads 2`, 0 GPU) | Measured Result |
| --- | --- |
| Held-Out Disjoint Validation (`800` utterances, zero template/entity overlap, 16 intents / 8 BIO slots) | **`94.75%`** Intent Acc \| **`95.88%`** Risk Acc \| **`70.85%`** unseen-entity BIO Slot F1 |
| Unseen Real `VietMed` `8 kHz` Telephony Transcripts (zero train exposure) | **`6 / 6` (`100.0%`)** Intent Acc |
| Standalone Decision Latency (`95` INT8 ONNX CPU passes + YAML Interpreter) | ONNX **`6.48 ms` p50 / `8.20 ms` p95 / `9.16 ms` p99** \| CPU Interp **`0.245 ms`** \| Total **`6.77 ms` p50 / `8.54 ms` p95** |
| **Live End-to-End WebSocket Voice → Symbolic Decision → Action** (`ulaw_8k c=4`, 4 unseen `VietMed` calls) | ASR EOS **`19.4 ms`** + Decision **`10.8 ms`** ⇒ **`46.6 ms` p50 / `55.3 ms` max TCP wall** (`4/4` intents correct) |
| Stereo SIP `POST /v1/audio/transcriptions` (`diarize=true`, `itn=true`, `decide=true`, 4-core CPU) | **`525.4 ms` (`13.83x RT`)** total (caller-channel decision in **`11.30 ms`**) |

*Real live zero-GPU CPU trace (`POST /v1/decide`, `8.72 ms` total):*
```text
IN:   "cứu tôi với tôi vừa lỡ đọc mã OTP thẻ Visa bị trừ mười lăm triệu năm trăm nghìn đồng"
CODE: DOM:BANKING | ACT:FREEZE_IMMEDIATE | INT:FRAUD_SCAM_ALERT | RISK:CRITICAL | TONE:URGENT | SLOTS:{channel_bank="thẻ Visa", amount="15.500.000đ"}
TOOL: {"tool": "fraud.lock_all_channels", "ready": true, "priority": "P0", "sla_seconds": 5, "args": {"channel_bank": "thẻ Visa", "amount": "15.500.000đ"}}
```

### 3. Out-of-Domain General Vietnamese 8 kHz Retention (`doof-ferb/LSVSC`, CC-BY-4.0 — 119 unseen non-medical calls)

To verify our `VietMed`-adapted weights do **not** suffer catastrophic forgetting outside clinical speech, we evaluated the exact same weights **zero-shot** on `119` unseen general-domain Vietnamese clips (`news`, `stories`, `traffic`; Northern/Central/Highland dialects) degraded to **8 kHz G.711 μ-law + 12 dB SNR** (zero `LSVSC` training clips seen):

| System (`HF_HUB_OFFLINE=1`, RTX 5060) | Trained On | **Unseen Non-Medical `LSVSC` 8 kHz WER** | Delta vs Stock / Zero-Shot | YouTube Spam |
| --- | --- | ---: | ---: | ---: |
| Stock `faster-whisper` (`beam=5`, no VAD) | General | `16.80%` | baseline | `3 / 119` |
| **`asr-box` Tier 2 `EraX R3` (`819 MB INT8`, `beam=1`)** | `VietMed` only | **`11.42%`** | **`-538 bps` (-32.0% rel.)** | **`0 / 119`** |
| **`asr-box` Tier 2 `EraX R3` (`1.62 GB FP16`, `beam=5`)** | `VietMed` only | **`11.07%`** | **`-573 bps` (-34.1% rel.)** | **`0 / 119`** |
| Zero-Shot `ChunkFormer-RNNT` (`c=4`, `320ms`) | General | `39.76%` | baseline (causal) | — |
| **`asr-box` Tier 1 Causal R1 (`c=4`, `320ms`)** | `VietMed` only | **`19.26%`** | **`-2,050 bps` (-51.6% rel.)** | — |
| **`asr-box` Tier 1 Causal R1 (`c=8`, `640ms`)** | `VietMed` only | **`16.05%`** | **beats Stock Whisper (`16.80%`) live** | — |

---

### 4. Tier 2 — Post-Call / Clinical QA (`POST /v1/audio/transcriptions`, `leduckhai/VietMed`, MIT — 200 unseen 8 kHz calls, 1,264.0s)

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

### 5. English Noisy 8 kHz PSTN (`openslr/librispeech_asr` `test-other`, CC-BY-4.0 — 80 unseen clips, 746.6s)

| System | Runtime / Device | 8 kHz WER | Hold-Tone Traps Hallucinated | Throughput |
| --- | --- | ---: | ---: | ---: |
| Stock `faster-whisper` (`whisper-large-v3-turbo`, no VAD) | CTranslate2 INT8-FP16 (CUDA RTX 5060) | `10.07%` | `3 / 3` (`"Thank you."`) | `16.6x RT` |
| `asr-box` (`nvidia/parakeet-tdt-0.6b-v3` ONNX + Silero VAD) | ONNX Runtime (**CPU-only, zero GPU**) | `11.22%` | **`0 / 3`** (`RTF=0.010` on silence) | **`5.4x RT` (CPU)** |

*Honest trade-off note: on noisy 8 kHz English without fine-tuning, CUDA `whisper-large-v3-turbo` edges out zero-shot CPU `parakeet-tdt-0.6b-v3` by `1.15 pp` on active speech (`10.07%` vs `11.22%`), while `parakeet` runs at **`5.4x` real-time on CPU alone** (no GPU required) and `asr-box`'s Silero VAD eliminates `3/3 → 0/3` hold-tone hallucinations.*

### 6. Self-Hosted Economics vs Cloud Speech APIs (`bench.py` ROI Model)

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
# Optional: enable <60ms live WebSocket streaming tier
pip install -r requirements-stream.txt
pip install --no-deps chunkformer>=1.2.2
python license_audit.py
```

Verified output (`license_audit.py`):
```text
[PASS] Commercial License Audit clean (238 packages scanned, 0 AGPL/NC violations).
```

### 2. Bake Weights Offline + Verify SHA-256 Checksums

```bash
python setup_offline.py --backend all --models-dir ./models
# Emits ./models/SHA256SUMS.txt across every downloaded weight file
```

### 3. Run Side-by-Side, Live WebSocket & Concurrency Benchmarks on Your Own Recordings

```bash
# Post-call Stock Whisper vs asr-box on local .wav/.mp3/.flac files (zero uploads):
HF_HUB_OFFLINE=1 python bench.py \
  --audio-dir ./my_calls \
  --backend whisper-turbo \
  --model-path ./models/whisper-large-v3-turbo-ct2 \
  --stock-model ./models/whisper-large-v3-turbo-ct2 \
  --lexicon examples/telephony_lexicon.json \
  --out-html report.html --out-json report.json

# Live TCP WebSocket streaming latency + WER over native G.711 ulaw_8k RTP frames:
HF_HUB_OFFLINE=1 python bench_stream.py \
  --manifest ./my_calls_manifest.csv \
  --model-path ./models/chunkformer-rnnt-large-vie \
  --encoding ulaw_8k --chunk-size 4 --left-context 64 \
  --out-json stream_report.json

# Simultaneous multi-call live WebSocket concurrency stress test (10 / 20 / 30 / 40 calls):
HF_HUB_OFFLINE=1 python bench_concurrency.py \
  --manifest ./my_calls_manifest.csv \
  --model-path ./models/chunkformer-rnnt-large-vie \
  --encoding ulaw_8k --chunk-size 4 --levels 10,20,30,40
```

### 4. Start Dual-Tier Offline Server & Live Browser Pitch Console (`GET /demo`)

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
ASR_BOX_BACKEND=custom-ct2 \
ASR_BOX_MODEL_PATH=./models/whisper-large-v3-turbo-ct2 \
ASR_BOX_STREAM_MODEL_PATH=./models/chunkformer-rnnt-large-vie \
ASR_BOX_LEXICON=./examples/telephony_lexicon.json \
uvicorn asr_box.server:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000/demo`** for the zero-CDN live mic / file pitch console, or call the APIs directly:

```bash
curl -s http://127.0.0.1:8000/health
curl -s -F "file=@stereo_sip_call.wav" -F "language=vi" -F "diarize=true" -F "itn=true" \
  -F "response_format=verbose_json" http://127.0.0.1:8000/v1/audio/transcriptions
curl -s http://127.0.0.1:8000/metrics
```

Verified live dual-tier offline (`HF_HUB_OFFLINE=1`) server responses on ONE single 8 GB RTX 5060 process:
- `GET /demo` → `HTTP 200` (`16,796` bytes, **`0` external URLs**)
- `GET /health` → `{"status": "ok", "version": "1.0.0", "backend": "custom-ct2", "device": "cuda", "streaming_ready": true, "offline_mode": true, "commercial_license": "MIT / Apache-2.0 / CC-BY-4.0 (0 AGPL)"}`
- `WS /v1/audio/stream?encoding=ulaw_8k&chunk_size=8&itn=true` → live `ulaw_8k` streaming converting *"năm mươi lăm tuổi"* → **`"55 tuổi"`** at `39–81 ms` EOS TCP
- `POST /v1/audio/transcriptions` (`diarize=true`, `itn=true`, 2-channel stereo SIP WAV) → `diarization_mode: "stereo_sip_channels"` splitting `[0.00s-5.32s] <agent>` + `[5.33s-12.49s] <caller>` with live ITN (`"55 tuổi"`)

### 5. Fine-Tune Both Tiers on Your Own Domain Audio (Fits Inside 8 GB VRAM)

```bash
pip install -r requirements-train.txt

# Tier 1: Causal 8 kHz streaming ChunkFormer-RNNT fine-tune (3.77 GB peak VRAM -> 12.81% c8 / 15.19% c4):
python train_streaming.py \
  --base-model ./models/chunkformer-rnnt-large-vie \
  --train-manifest ./private/train.csv \
  --val-manifest ./private/val_8khz.csv \
  --epochs 8 --max-batch-size 16 --max-frames-in-batch 7600 \
  --out-dir ./runs/chunkformer_causal_8khz

# Tier 2: Post-call EraX-WoW-Turbo-V1.1 LoRA r=64 + EMA (3.32 GB peak VRAM -> 6.11% WER):
python train_telephony.py \
  --base-model erax-ai/EraX-WoW-Turbo-V1.1 \
  --public-dataset vietmed \
  --lora-rank 64 --lora-alpha 128 --ema-decay 0.992 --export-quant both \
  --steps 540 --batch-size 4 --grad-accum 4 --lr 2.0e-4 --max-train-per-lang 0
```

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

*Verification transparency note:* every inside-container step (`setup_offline.py`, `SHA256SUMS.txt` checksum generation, `license_audit.py`, `cli.py`, `bench.py`, `bench_stream.py`, `bench_concurrency.py`, and dual-tier `uvicorn asr_box.server:app` + `GET /demo` under `HF_HUB_OFFLINE=1`) was executed and verified live on the G16 host; `docker build` itself was not executed on this build workstation because the local Docker Desktop daemon was stopped.

---

## Repository Layout

| Path | Purpose |
| --- | --- |
| `asr_box/audio.py` | 16 kHz mono + 2-channel stereo SIP loader, live `pcm16_16k`/`pcm16_8k`/`ulaw_8k` G.711 RTP chunk decoder, ITU-T G.711 μ-law + pink-noise + hold-tone simulator |
| `asr_box/fbank_np.py` | Zero-PyTorch pure-NumPy exact Kaldi 80-bin fbank (`mean_diff = 3e-6` vs `torchaudio.compliance.kaldi.fbank`) |
| `asr_box/itn.py` | Zero-latency (`0.28 ms`) prose-safe Vietnamese telephony Inverse Text Normalization (numbers, VND currency, mobile/1900 hotlines, dates, percentages) |
| `asr_box/rules.py` | Hot-reloadable plug-and-play YAML policy registry & deterministic `< 0.3 ms` CPU interpreter (confidence fallback, missing-slot follow-ups, safety hard-floors, tool payloads) |
| `asr_box/decision.py` | Zero-PyTorch `62.96 MB` INT8 ONNX dual-head Intent + Risk + BIO-Slot symbolic router (`6.48 ms` p50 on 4-core CPU via `onnxruntime` + Rust `tokenizers`) |
| `rules/clinic.yaml`, `rules/banking.yaml` | Plug-and-play compliance policy presets for Clinic/Healthcare Triage and Banking Fraud Defense (editable live without retraining) |
| `train_decision_router.py` | Disjoint-split dual-head router trainer (`intfloat/multilingual-e5-small`, `MIT`) + lossless script vocab pruner + per-row INT8 embedding & dynamic `QUInt8` ONNX exporter |
| `bench_decision.py` | Pure-CPU zero-PyTorch benchmark for Decision latency, held-out unseen accuracy, and live E2E WebSocket Voice→Action latency |
| `asr_box/streaming.py` | Dual-engine causal `ChunkFormer-RNNT` streamer: GPU static CUDA Graph (`2.09 ms`) + zero-PyTorch CPU INT8 ONNX Runtime (`121 MB`, `16.4x RT` on 4 cores), RNN-T cache reuse, narrowband hold-tone + Silero VAD guard |
| `export_streaming_onnx.py` | Zero-unfold static-gather ONNX + INT8 (`QUInt8`) exporter for causal `ChunkFormer-RNNT` (`0.99927` cosine parity) |
| `asr_box/vad.py` | Bundled pure-ONNX Silero VAD (`MIT`, zero PyTorch dependency at inference) |
| `asr_box/postproc.py` | Unconditional YouTube/subtitle hallucination clause stripping, repetition-loop collapse, deterministic lexicon/hotword + UK postcode normalization |
| `asr_box/engines.py` | Unified offline `ASREngine` (`parakeet`, `whisper-turbo`, `custom-ct2`, `stock-whisper`) with Stereo SIP Agent/Caller diarization, mono turn fallback, ITN, and Windows CUDA DLL auto-discovery |
| `asr_box/server.py` | Dual-tier `FastAPI` server (`GET /demo`, `GET /health`, `GET /metrics`, `POST /v1/audio/transcriptions`, `WS /v1/audio/stream`) with startup `lifespan` warmup & `asyncio.to_thread` concurrency |
| `asr_box/demo.html` | Zero-CDN airgapped browser pitch console (Live Mic/WAV WebSocket streaming + Stereo SIP / ITN file console) |
| `asr_box/optim_8bit.py` | Pure-PyTorch blockwise 8-bit AdamW with stochastic rounding (zero `bitsandbytes`/Triton dependency on Windows/Linux) |
| `train_streaming.py` | Causal 8 kHz telephony RNN-T + CTC + dual-mode self-distillation + GPU EMA fine-tuner for `ChunkFormer-RNNT` (`3.77 GB` VRAM) |
| `train_telephony.py` | Post-call 8 kHz PSTN Whisper LoRA `r=64` + EMA fine-tuner (`3.32 GB` VRAM) + automatic CTranslate2 INT8/FP16 export & verification |
| `bench_stream.py` | End-to-end live localhost TCP WebSocket streaming benchmark (`pcm16_16k`, `ulaw_8k`) measuring client/server `p50`/`p95` ms, 8 kHz WER, and hold-tone traps |
| `bench_concurrency.py` | Multi-call simultaneous live WebSocket stress test (`10 / 20 / 30 / 40` real-time `ulaw_8k` streams) |
| `bench.py` | Side-by-side post-call Stock Whisper vs `asr-box` benchmark + standalone `report.html` / `report.json` + GEX44 ROI calculator |
| `setup_offline.py` | Local model baker (`parakeet`, `whisper-turbo`, `chunkformer`, `all`) + `models/SHA256SUMS.txt` emitter |
| `license_audit.py` | Runtime dependency scanner enforcing zero AGPL / non-commercial packages |
| `cli.py` | Zero-egress single/batch CLI transcriber |
| `Dockerfile.cpu` / `Dockerfile.gpu` | Airgapped CPU ONNX & NVIDIA CUDA 12.x container builds |

---

## Related Open-Source ASR Work

- [**`fongbe-tonal-asr`**](https://github.com/Senthemodder/fongbe-tonal-asr) — End-to-end low-resource tonal ASR system & multi-family CTC/Whisper research ledger (`14.77%` official leaderboard WER on Fon / Fongbe).

## License

MIT (`LICENSE`). See `THIRD_PARTY_LICENSES.md` for full upstream model and library attributions (`khanhld/chunkformer-rnnt-large-vie` `CC-BY-4.0`, `erax-ai/EraX-WoW-Turbo-V1.1` `MIT`, `nvidia/parakeet-tdt-0.6b-v3` `CC-BY-4.0`, `openai/whisper-large-v3-turbo` `MIT`, `snakers4/silero-vad` `MIT`).
