# Third-Party Licenses & Commercial Compliance

All original code in `asr-box` is licensed under the **MIT License** (`LICENSE`).
Every runtime dependency and pretrained model weight used by `asr-box` is strictly verified for commercial deployment with **zero AGPL-3.0** and **zero non-commercial (`CC-BY-NC`)** components.

| Component | Upstream Project / Model | License | Commercial Use |
| --- | --- | --- | --- |
| EN/EU Primary ASR | [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (INT8 ONNX via `onnx-asr`) | CC-BY-4.0 | Allowed (with attribution to NVIDIA) |
| Multilingual / VN ASR | [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (CTranslate2 INT8 via `faster-whisper`) | MIT | Allowed |
| Vietnamese Dialect Base (Optional) | [`erax-ai/EraX-WoW-Turbo-V1.1`](https://huggingface.co/erax-ai/EraX-WoW-Turbo-V1.1) (Whisper-v3-turbo architecture, 8 VN regions) | MIT | Allowed |
| Live Streaming VN ASR (`< 100ms`) | [`khanhld/chunkformer-rnnt-large-vie`](https://huggingface.co/khanhld/chunkformer-rnnt-large-vie) (113M stateful chunk-streaming Conformer RNN-T) | CC-BY-4.0 | Allowed (with attribution) |
| Symbolic Decision Router (`~10ms` CPU) | [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (pruned INT8 ONNX dual-head intent/risk/BIO-slot router) | MIT | Allowed |
| Voice Activity Detection | [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad) | MIT | Allowed |
| ONNX Runtime & Tokenizer | `onnxruntime` / `onnx-asr` / `tokenizers` / `PyYAML` | MIT / Apache-2.0 | Allowed |
| CTranslate2 / Faster-Whisper | `ctranslate2` / `faster-whisper` | MIT | Allowed |
| HTTP API Server | `fastapi` / `uvicorn` | MIT / BSD-3-Clause | Allowed |
| Audio I/O & Metrics | `soundfile` / `scipy` / `numpy` / `jiwer` | BSD-3-Clause / Apache-2.0 | Allowed |

Run `python license_audit.py` at any time to verify every installed package in your runtime environment against the AGPL / non-commercial blocklist.
