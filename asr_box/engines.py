"""Dual commercial-clean offline ASR engines (Parakeet-TDT-0.6B-v3 INT8 & Faster-Whisper INT8)."""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .audio import SAMPLE_RATE, normalize_telephony_audio
from .itn import apply_telephony_itn
from .postproc import DomainLexicon, apply_domain_postproc
from .vad import detect_speech_chunks


def _register_windows_cuda_dlls() -> None:
    """Expose venv-bundled CUDA/cuBLAS/cuDNN DLLs to CTranslate2/ORT on Windows without importing torch."""
    if sys.platform != "win32":
        return
    sp = Path(sys.prefix) / "Lib" / "site-packages"
    candidates = [sp / "torch" / "lib"]
    nv = sp / "nvidia"
    if nv.is_dir():
        for sub in nv.iterdir():
            b = sub / "bin"
            if b.is_dir():
                candidates.append(b)
    cur_path = os.environ.get("PATH", "")
    added: List[str] = []
    for d in candidates:
        if d.is_dir():
            ds = str(d)
            try:
                os.add_dll_directory(ds)
            except Exception:
                pass
            if ds not in cur_path:
                added.append(ds)
    if added:
        os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + cur_path


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: Optional[str] = None


@dataclass
class TranscriptionResult:
    text: str
    segments: List[Segment]
    engine: str
    language: str
    duration_s: float
    elapsed_s: float
    rtf: float
    speech_ratio: float
    meta: Dict[str, Any] = field(default_factory=dict)


class ASREngine:
    """Unified offline telephony ASR wrapper supporting Parakeet-TDT, Whisper-Turbo, and raw baseline."""

    def __init__(
        self,
        backend: str = "parakeet",
        device: str = "auto",
        compute_type: str = "int8",
        model_path: Optional[str] = None,
        cpu_threads: int = 4,
        use_vad: bool = True,
    ) -> None:
        self.backend = backend
        self.device = self._resolve_device(device)
        self.compute_type = compute_type
        self.model_path = model_path
        self.cpu_threads = max(1, int(cpu_threads))
        self.use_vad = bool(use_vad)
        self._model: Any = None
        self._load()

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda"
        except Exception:
            pass
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def _load(self) -> None:
        if self.device == "cuda":
            _register_windows_cuda_dlls()
        if self.backend == "parakeet":
            import onnx_asr
            import onnxruntime as ort

            use_ort_cuda = self.device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_ort_cuda else ["CPUExecutionProvider"]
            self.device = "cuda" if use_ort_cuda else "cpu"
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = self.cpu_threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            quant: Optional[str] = "int8" if self.compute_type == "int8" else None
            if self.model_path and Path(self.model_path).exists():
                has_int8 = any(Path(self.model_path).glob("*int8*"))
                if not has_int8:
                    quant = None
            kwargs: Dict[str, Any] = {
                "quantization": quant,
                "providers": providers,
                "sess_options": sess_opts,
            }
            if self.model_path and Path(self.model_path).exists():
                kwargs["path"] = str(self.model_path)
            self._model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", **kwargs)

        elif self.backend == "chunkformer-onnx":
            from .streaming import ChunkFormerONNXStreamingEngine

            if not self.model_path or not Path(self.model_path).exists():
                raise ValueError("backend='chunkformer-onnx' requires --model-path / ASR_BOX_MODEL_PATH pointing to an exported INT8 ONNX directory")
            self.device = "cpu"
            self._model = ChunkFormerONNXStreamingEngine(model_path=str(self.model_path), cpu_threads=self.cpu_threads)

        elif self.backend in ("whisper-turbo", "stock-whisper", "custom-ct2"):
            from faster_whisper import WhisperModel

            ct2_dev = "cuda" if self.device == "cuda" else "cpu"
            ct2_type = (
                "int8_float16" if (ct2_dev == "cuda" and self.compute_type == "int8") else self.compute_type
            )
            model_id = self.model_path or os.environ.get("ASR_BOX_WHISPER_MODEL") or "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
            local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
            self._model = WhisperModel(
                model_id,
                device=ct2_dev,
                compute_type=ct2_type,
                cpu_threads=self.cpu_threads,
                local_files_only=local_only,
            )
        else:
            raise ValueError(f"Unsupported backend={self.backend!r}. Use: parakeet | chunkformer-onnx | whisper-turbo | stock-whisper | custom-ct2")

    def transcribe(
        self,
        wav_16k: np.ndarray,
        language: Optional[str] = None,
        lexicon: Optional[DomainLexicon] = None,
        beam_size: int = 1,
        apply_itn: bool = False,
        speaker_label: Optional[str] = None,
    ) -> TranscriptionResult:
        t0 = time.perf_counter()
        dur_s = len(wav_16k) / float(SAMPLE_RATE)
        if len(wav_16k) == 0:
            return TranscriptionResult("", [], self.backend, language or "auto", 0.0, 0.0, 0.0, 0.0)

        # Stock-whisper intentionally skips telephony normalization & VAD for honest baseline comparisons!
        if self.backend == "stock-whisper":
            raw_segs, info = self._model.transcribe(
                wav_16k,
                language=language,
                beam_size=beam_size,
                vad_filter=False,
                condition_on_previous_text=True,
            )
            segs = [Segment(round(s.start, 2), round(s.end, 2), s.text.strip()) for s in raw_segs if s.text.strip()]
            text = " ".join(s.text for s in segs).strip()
            dt = time.perf_counter() - t0
            return TranscriptionResult(
                text=text,
                segments=segs,
                engine=self.backend,
                language=getattr(info, "language", language or "auto"),
                duration_s=round(dur_s, 3),
                elapsed_s=round(dt, 4),
                rtf=round(dt / max(dur_s, 1e-6), 4),
                speech_ratio=1.0,
            )

        clean_wav = normalize_telephony_audio(wav_16k, sr=SAMPLE_RATE)
        if self.use_vad:
            chunks, speech_ratio = detect_speech_chunks(clean_wav)
        else:
            chunks, speech_ratio = [type("C", (), {"start_s": 0.0, "end_s": dur_s, "audio": clean_wav})()], 1.0

        if not chunks:
            dt = time.perf_counter() - t0
            return TranscriptionResult(
                text="",
                segments=[],
                engine=self.backend,
                language=language or "auto",
                duration_s=round(dur_s, 3),
                elapsed_s=round(dt, 4),
                rtf=round(dt / max(dur_s, 1e-6), 4),
                speech_ratio=0.0,
            )

        segs: List[Segment] = []
        det_lang = language or ("en" if self.backend == "parakeet" else "auto")

        if self.backend == "parakeet":
            for ch in chunks:
                txt = str(self._model.recognize(ch.audio, sample_rate=SAMPLE_RATE) or "").strip()
                txt = apply_domain_postproc(txt, lexicon=lexicon, speech_ratio=speech_ratio)
                if apply_itn and txt:
                    txt = apply_telephony_itn(txt)
                if txt:
                    segs.append(Segment(round(ch.start_s, 2), round(ch.end_s, 2), txt, speaker=speaker_label))
        elif self.backend == "chunkformer-onnx":
            if det_lang == "auto":
                det_lang = "vi"
            c_sz = 8 if 8 in self._model.encoders else sorted(self._model.encoders.keys())[0]
            step_samp = c_sz * self._model.subsampling_factor * 160
            for ch in chunks:
                sess = self._model.create_session(
                    chunk_size=c_sz, lexicon=lexicon, apply_itn=apply_itn
                )
                for pos in range(0, len(ch.audio), step_samp):
                    sess.push_audio(ch.audio[pos : pos + step_samp])
                fin = sess.finalize(run_vad_guard=False)
                if fin.text:
                    segs.append(Segment(round(ch.start_s, 2), round(ch.end_s, 2), fin.text, speaker=speaker_label))
        else:
            prompt = lexicon.as_initial_prompt() if lexicon else None
            hotwords_str = " ".join(lexicon.hotwords[:50]) if (lexicon and lexicon.hotwords) else None
            for ch in chunks:
                raw_segs, info = self._model.transcribe(
                    ch.audio,
                    language=language,
                    beam_size=beam_size,
                    vad_filter=False,  # VAD already sliced cleanly above
                    without_timestamps=(self.backend == "custom-ct2"),  # custom-ct2 trains with <|notimestamps|>; stock Whisper expects timestamps
                    condition_on_previous_text=False,  # eliminates Whisper repetition loops
                    initial_prompt=prompt,
                    hotwords=hotwords_str,
                    no_speech_threshold=0.65,
                    compression_ratio_threshold=2.2,
                )
                if det_lang == "auto":
                    det_lang = getattr(info, "language", "auto")
                for s in raw_segs:
                    txt = apply_domain_postproc(s.text, lexicon=lexicon, speech_ratio=speech_ratio)
                    if apply_itn and txt:
                        txt = apply_telephony_itn(txt)
                    if txt:
                        segs.append(Segment(round(ch.start_s + s.start, 2), round(ch.start_s + s.end, 2), txt, speaker=speaker_label))

        full_text = " ".join(s.text for s in segs).strip()
        dt = time.perf_counter() - t0
        return TranscriptionResult(
            text=full_text,
            segments=segs,
            engine=self.backend,
            language=det_lang,
            duration_s=round(dur_s, 3),
            elapsed_s=round(dt, 4),
            rtf=round(dt / max(dur_s, 1e-6), 4),
            speech_ratio=round(speech_ratio, 4),
        )

    def transcribe_diarized(
        self,
        channels_16k: List[np.ndarray],
        language: Optional[str] = None,
        lexicon: Optional[DomainLexicon] = None,
        beam_size: int = 1,
        apply_itn: bool = False,
        channel_labels: Tuple[str, str] = ("agent", "caller"),
    ) -> TranscriptionResult:
        """Transcribe stereo SIP (Channel 0=Agent, Channel 1=Caller) or mono call with turn attribution."""
        t0 = time.perf_counter()
        if len(channels_16k) >= 2:
            r0 = self.transcribe(
                channels_16k[0], language=language, lexicon=lexicon, beam_size=beam_size,
                apply_itn=apply_itn, speaker_label=channel_labels[0],
            )
            r1 = self.transcribe(
                channels_16k[1], language=language, lexicon=lexicon, beam_size=beam_size,
                apply_itn=apply_itn, speaker_label=channel_labels[1],
            )
            merged = sorted(r0.segments + r1.segments, key=lambda s: (s.start, s.end))
            dur_s = max(r0.duration_s, r1.duration_s)
            dt = time.perf_counter() - t0
            lines = [f"[{s.speaker}] {s.text}" for s in merged if s.text]
            return TranscriptionResult(
                text="\n".join(lines),
                segments=merged,
                engine=self.backend,
                language=r0.language if r0.language != "auto" else r1.language,
                duration_s=round(dur_s, 3),
                elapsed_s=round(dt, 4),
                rtf=round(dt / max(dur_s, 1e-6), 4),
                speech_ratio=round(max(r0.speech_ratio, r1.speech_ratio), 4),
                meta={"diarization_mode": "stereo_sip_channels"},
            )

        # Mono fallback: pause-gap + spectral centroid turn attribution (0 gated weights)
        wav = channels_16k[0]
        res = self.transcribe(wav, language=language, lexicon=lexicon, beam_size=beam_size, apply_itn=apply_itn)
        if not res.segments:
            res.meta["diarization_mode"] = "mono_pause_turns"
            return res
        cur_spk = 0
        prev_end = res.segments[0].start
        prev_cent: Optional[float] = None
        tagged: List[Segment] = []
        for seg in res.segments:
            s0 = max(0, int(seg.start * SAMPLE_RATE))
            s1 = min(len(wav), max(s0 + 256, int(seg.end * SAMPLE_RATE)))
            sl = wav[s0:s1]
            spec = np.abs(np.fft.rfft(sl)) + 1e-9
            freqs = np.fft.rfftfreq(len(sl), d=1.0 / SAMPLE_RATE)
            cent = float(np.sum(freqs * spec) / np.sum(spec))
            gap = seg.start - prev_end
            if prev_cent is not None and (gap >= 0.75 or (gap >= 0.35 and abs(cent - prev_cent) > 280.0)):
                cur_spk = 1 - cur_spk
            tagged.append(Segment(seg.start, seg.end, seg.text, speaker=f"speaker_{cur_spk}"))
            prev_end = seg.end
            prev_cent = cent
        res.segments = tagged
        res.text = "\n".join(f"[{s.speaker}] {s.text}" for s in tagged if s.text)
        res.meta["diarization_mode"] = "mono_pause_turns"
        return res
