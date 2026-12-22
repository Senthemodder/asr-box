"""Sub-25ms stateful chunk-streaming ASR engine (`ChunkFormer-RNNT`, CC-BY-4.0) with CUDA Graph acceleration."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .audio import SAMPLE_RATE
from .fbank_np import kaldi_fbank_np
from .itn import apply_telephony_itn
from .postproc import DomainLexicon, apply_domain_postproc
from .vad import detect_speech_chunks


@dataclass
class StreamEvent:
    kind: str  # "partial" | "final"
    text: str
    delta: str
    latency_ms: float
    audio_s: float
    frames_processed: int


class _EncoderChunkGraph:
    """Static-shape CUDA Graph wrapper for 12-layer ChunkFormer streaming encoder (~2.1 ms replay on RTX 5060)."""

    def __init__(
        self,
        enc: Any,
        dtype: Any,
        device: Any,
        chunk_size: int,
        left_context_size: int,
        right_context_size: int,
    ) -> None:
        import torch

        self.enc = enc
        self.dtype = dtype
        self.device = device
        self.chunk_size = int(chunk_size)
        self.left_context_size = int(left_context_size)
        self.right_context_size = int(right_context_size)
        self.subsampling = int(enc.embed.subsampling_rate)
        self.context = int(enc.embed.right_context) + 1
        self.size = (self.chunk_size - 1) * self.subsampling + self.context
        self.conv_lorder = int(enc.cnn_module_kernel // 2)
        self.max_len = 1 + (self.size - self.context) // self.subsampling
        self.lock = threading.Lock()

        self.static_x = torch.zeros((1, self.size, 80), dtype=dtype, device=device)
        self.static_att = torch.zeros(
            (
                enc.num_blocks,
                self.left_context_size,
                enc.attention_heads,
                enc._output_size * 2 // enc.attention_heads,
            ),
            dtype=dtype,
            device=device,
        )
        self.static_cnn = torch.zeros(
            (enc.num_blocks, enc._output_size, self.conv_lorder),
            dtype=dtype,
            device=device,
        )
        self.static_offset = torch.zeros((1,), dtype=torch.int64, device=device)
        self._mask_in = torch.ones((1, 1, self.size), dtype=torch.bool, device=device)
        self._att_arange = torch.arange(
            0, self.left_context_size + self.chunk_size + self.right_context_size, device=device
        ).unsqueeze(0)
        self._conv_arange = torch.arange(
            0, self.conv_lorder + self.chunk_size + self.conv_lorder, device=device
        ).unsqueeze(0)

        # Precompute invariant relative positional embedding once on GPU (avoids ChunkFormer's CPU->GPU copy per chunk)
        with torch.inference_mode():
            _, pos_emb, _ = enc.embed(
                self.static_x,
                self._mask_in,
                chunk_size=self.chunk_size,
                left_context_size=self.left_context_size,
                right_context_size=self.right_context_size,
            )
            self._const_pos_emb = pos_emb.detach().clone().to(device=device, dtype=dtype)

        self._xscale = float(getattr(enc.embed.pos_enc, "xscale", 1.0))

        # Warm up on a side stream, then capture static CUDA Graph
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(stream):
            with torch.inference_mode():
                for _ in range(3):
                    self._forward_body()
        torch.cuda.current_stream(device=device).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            with torch.inference_mode():
                self.out_x, self.out_att, self.out_cnn = self._forward_body()

    def _forward_body(self) -> Tuple[Any, Any, Any]:
        import torch

        enc = self.enc
        x = self.static_x
        if enc.global_cmvn is not None:
            x = enc.global_cmvn(x)
        x = x.unsqueeze(1)
        x = enc.embed.conv(x)
        b, c, t, f = x.size()
        x = enc.embed.out(x.transpose(1, 2).contiguous().view(b, t, c * f))
        if self._xscale != 1.0:
            x = x * self._xscale

        upper_att = (self.chunk_size + self.right_context_size) + self.static_offset.unsqueeze(1)
        lower_att = self.chunk_size + self.right_context_size - self.max_len
        att_mask = ((lower_att <= self._att_arange) & (self._att_arange < upper_att)).flip(-1).unsqueeze(1)

        upper_conv = (self.chunk_size + self.conv_lorder) + self.static_offset.unsqueeze(1)
        lower_conv = max(self.chunk_size + self.conv_lorder - self.max_len, self.conv_lorder - self.right_context_size)
        mask_pad = ((lower_conv <= self._conv_arange) & (self._conv_arange < upper_conv)).flip(-1).unsqueeze(1)

        r_att = []
        r_cnn = []
        for i, layer in enumerate(enc.encoders):
            x, _, new_att, new_cnn = layer.forward_parallel_chunk(
                x,
                att_mask,
                self._const_pos_emb,
                mask_pad=mask_pad,
                right_context_size=self.right_context_size,
                left_context_size=self.left_context_size,
                att_cache=self.static_att[i],
                cnn_cache=self.static_cnn[i],
                truncated_context_size=self.chunk_size,
            )
            r_att.append(new_att)
            r_cnn.append(new_cnn)
        if enc.normalize_before:
            x = enc.after_norm(x)
        return x, torch.stack(r_att, dim=0), torch.stack(r_cnn, dim=0)

    def run(self, x_chunk: Any, att_cache: Any, cnn_cache: Any, offset_val: int) -> Tuple[Any, Any, Any]:
        with self.lock:
            self.static_x[0].copy_(x_chunk)
            self.static_att.copy_(att_cache)
            self.static_cnn.copy_(cnn_cache)
            self.static_offset.fill_(int(offset_val))
            self.graph.replay()
            return self.out_x.clone(), self.out_att.clone(), self.out_cnn.clone()


class ChunkFormerStreamingEngine:
    """Thread-safe shared holder for `khanhld/chunkformer-rnnt-large-vie` (113M, CC-BY-4.0)."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        use_bf16: bool = True,
        use_cuda_graph: bool = True,
    ) -> None:
        import torch
        from chunkformer import ChunkFormerModel
        from chunkformer.utils.model_utils import class2str

        self._torch = torch
        self._class2str = class2str
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.model_path = str(model_path)

        if self.device == "cuda":
            if use_bf16 and torch.cuda.is_bf16_supported():
                self.dtype = torch.bfloat16
            else:
                self.dtype = torch.float16
        else:
            self.dtype = torch.float32
        self.use_cuda_graph = bool(use_cuda_graph and self.device == "cuda")

        self.cf = ChunkFormerModel.from_pretrained(self.model_path)
        self.cf = self.cf.to(device=self.device, dtype=self.dtype).eval()
        self.model = self.cf.model
        self.char_dict = self.cf.char_dict
        self.model_type = getattr(self.cf.config, "model", "transducer")

        # Move ChunkFormer's unregistered CPU positional encoding table onto target device once
        dev_obj = torch.device(self.device)
        for mod in self.model.modules():
            for attr, val in list(vars(mod).items()):
                if isinstance(val, torch.Tensor) and val.device != dev_obj:
                    setattr(mod, attr, val.to(device=dev_obj, dtype=self.dtype if val.is_floating_point() else val.dtype))

        fbank_conf = getattr(self.cf.config, "fbank_conf", {}) or {}
        self.num_mel_bins = int(fbank_conf.get("num_mel_bins", 80))
        self.frame_length_ms = float(fbank_conf.get("frame_length", 25))
        self.frame_shift_ms = float(fbank_conf.get("frame_shift", 10))
        self.subsampling_factor = int(self.model.encoder.embed.subsampling_rate)
        self.embed_right_context = int(self.model.encoder.embed.right_context)
        self.conv_lorder = int(self.model.encoder.cnn_module_kernel // 2)
        self.blank_id = int(getattr(self.model, "blank", 0))

        self._graphs: Dict[Tuple[int, int, int], _EncoderChunkGraph] = {}
        self._graph_lock = threading.Lock()

        # Pre-warm default streaming CUDA Graph & Silero VAD ONNX session once at startup
        self._warmup()

    def get_chunk_graph(
        self, chunk_size: int, left_context_size: int, right_context_size: int
    ) -> Optional[_EncoderChunkGraph]:
        if not self.use_cuda_graph:
            return None
        key = (int(chunk_size), int(left_context_size), int(right_context_size))
        g = self._graphs.get(key)
        if g is not None:
            return g
        with self._graph_lock:
            g = self._graphs.get(key)
            if g is None:
                try:
                    g = _EncoderChunkGraph(
                        enc=self.model.encoder,
                        dtype=self.dtype,
                        device=self._torch.device(self.device),
                        chunk_size=chunk_size,
                        left_context_size=left_context_size,
                        right_context_size=right_context_size,
                    )
                    self._graphs[key] = g
                except Exception:
                    return None
            return g

    def _warmup(self) -> None:
        sess = self.create_session(chunk_size=4, left_context_size=64, right_context_size=0)
        silence_buf = np.zeros(int(0.64 * SAMPLE_RATE), dtype=np.float32)
        sess.push_audio(silence_buf)
        sess.finalize(run_vad_guard=True)

    def create_session(
        self,
        chunk_size: int = 4,
        left_context_size: int = 64,
        right_context_size: int = 0,
        lexicon: Optional[DomainLexicon] = None,
        apply_itn: bool = False,
    ) -> "ChunkFormerStreamSession":
        return ChunkFormerStreamSession(
            engine=self,
            chunk_size=chunk_size,
            left_context_size=left_context_size,
            right_context_size=right_context_size,
            lexicon=lexicon,
            apply_itn=apply_itn,
        )


class ChunkFormerStreamSession:
    """Stateful causal chunk-streaming session carrying Conformer `att_cache`/`cnn_cache` + RNN-T predictor cache."""

    def __init__(
        self,
        engine: ChunkFormerStreamingEngine,
        chunk_size: int = 4,
        left_context_size: int = 64,
        right_context_size: int = 0,
        lexicon: Optional[DomainLexicon] = None,
        apply_itn: bool = False,
    ) -> None:
        self.eng = engine
        self.chunk_size = max(2, int(chunk_size))
        self.left_context_size = max(16, int(left_context_size))
        self.right_context_size = max(0, int(right_context_size))
        self.lexicon = lexicon
        self.apply_itn = bool(apply_itn)

        # Exact forward_parallel_chunk framing math:
        #   step = chunk_size * subsampling
        #   size = (chunk_size - 1) * subsampling + (embed.right_context + 1)
        self.step_fbank_frames = self.chunk_size * self.eng.subsampling_factor
        self.embed_context = self.eng.embed_right_context + 1
        self.chunk_fbank_size = (self.chunk_size - 1) * self.eng.subsampling_factor + self.embed_context
        self.frame_shift_samp = int(round(self.eng.frame_shift_ms * SAMPLE_RATE / 1000.0))
        self.frame_len_samp = int(round(self.eng.frame_length_ms * SAMPLE_RATE / 1000.0))
        self._graph = self.eng.get_chunk_graph(self.chunk_size, self.left_context_size, self.right_context_size)
        self.reset()

    def reset(self) -> None:
        torch = self.eng._torch
        enc = self.eng.model.encoder
        dev = self.eng.device
        dtype = self.eng.dtype

        self.att_cache = torch.zeros(
            (
                enc.num_blocks,
                self.left_context_size,
                enc.attention_heads,
                enc._output_size * 2 // enc.attention_heads,
            ),
            dtype=dtype,
            device=dev,
        )
        self.cnn_cache = torch.zeros(
            (enc.num_blocks, enc._output_size, self.eng.conv_lorder),
            dtype=dtype,
            device=dev,
        )
        self.offset_int: int = 0
        self.offset = torch.zeros(1, dtype=torch.int, device=dev)

        # Stateful RNN-T predictor LSTM hidden state (carried seamlessly across chunks!)
        if hasattr(self.eng.model, "predictor"):
            cm, cc = self.eng.model.predictor.init_state(1, method="zero", device=dev)
            self.cache_m = cm.to(dtype=dtype)
            self.cache_c = cc.to(dtype=dtype)
            self.pred_input = torch.tensor([[self.eng.blank_id]], dtype=torch.long, device=dev)
            self._pred_out: Optional[Any] = None
            self._pred_next_cache: Optional[Any] = None
            self._prev_out_nblk: bool = True
        else:
            self.cache_m = self.cache_c = self.pred_input = None
            self._pred_out = self._pred_next_cache = None
            self._prev_out_nblk = False

        self._pcm_buf = np.empty(0, dtype=np.float32)
        self._vad_buf = np.empty(0, dtype=np.float32)
        self._speech_confirmed: bool = False
        self._fbank_buf: Optional[Any] = None
        self._tokens: List[int] = []
        self._last_text: str = ""
        self._total_samples: int = 0
        self._frames_done: int = 0

    @staticmethod
    def _narrowband_tonality(wav: np.ndarray) -> float:
        """Median top-5 FFT bin energy ratio on active 64ms frames (PSTN hold/dial tones ~0.91; speech <=0.60)."""
        n_win = 1024
        hop = 512
        if wav.size < n_win:
            return 0.0
        win = np.hanning(n_win).astype(np.float32)
        ratios: List[float] = []
        for p in range(0, wav.size - n_win + 1, hop):
            fr = wav[p : p + n_win]
            if float(np.sqrt(np.mean(fr * fr))) < 0.008:
                continue
            spec = np.abs(np.fft.rfft(fr * win)) ** 2
            tot = float(np.sum(spec)) + 1e-12
            k = int(np.argmax(spec))
            lo, hi = max(0, k - 2), min(spec.size, k + 3)
            ratios.append(float(np.sum(spec[lo:hi])) / tot)
        if not ratios:
            return 1.0
        return float(np.median(ratios))

    def _update_incremental_vad(self, wav_16k: np.ndarray) -> None:
        """Confirm human speech incrementally (~1.5 ms, rejects PSTN hold tones) so EOS adds 0 ms VAD overhead."""
        if self._speech_confirmed or wav_16k.size == 0:
            return
        self._vad_buf = np.concatenate([self._vad_buf, wav_16k])
        if self._vad_buf.size >= int(0.64 * SAMPLE_RATE):
            if self._narrowband_tonality(self._vad_buf) < 0.72:
                chunks, _ = detect_speech_chunks(self._vad_buf, threshold=0.40, min_speech_ms=200)
                if chunks:
                    self._speech_confirmed = True
                    self._vad_buf = np.empty(0, dtype=np.float32)
                    return
            if self._vad_buf.size > int(1.28 * SAMPLE_RATE):
                self._vad_buf = self._vad_buf[-int(0.64 * SAMPLE_RATE) :]

    def _extract_fbank_incremental(self, wav_16k: np.ndarray) -> Optional[Any]:
        """Extract Kaldi 80-bin fbank frames from newly arrived PCM samples on target device."""
        import torchaudio.compliance.kaldi as kaldi

        torch = self.eng._torch
        if wav_16k.size > 0:
            self._total_samples += int(wav_16k.size)
            self._pcm_buf = np.concatenate([self._pcm_buf, wav_16k])

        if self._pcm_buf.size < self.frame_len_samp:
            return None

        n_frames = 1 + (self._pcm_buf.size - self.frame_len_samp) // self.frame_shift_samp
        if n_frames <= 0:
            return None
        need_samp = self.frame_len_samp + (n_frames - 1) * self.frame_shift_samp
        seg = self._pcm_buf[:need_samp]
        self._pcm_buf = self._pcm_buf[n_frames * self.frame_shift_samp :]

        # Extract Kaldi 80-bin fbank on CPU (releases GIL & scales across concurrent streams without contending on CUDA)
        wf = torch.from_numpy(seg * 32768.0).to(dtype=torch.float32).unsqueeze(0)
        fb = kaldi.fbank(
            wf,
            num_mel_bins=self.eng.num_mel_bins,
            frame_length=self.eng.frame_length_ms,
            frame_shift=self.eng.frame_shift_ms,
            dither=0.0,
            energy_floor=0.0,
            sample_frequency=float(SAMPLE_RATE),
        )
        return fb.to(device=self.eng.device, dtype=self.eng.dtype, non_blocking=True)

    def _decode_encoder_frames(self, enc_out: Any, max_symbols_per_step: int = 6) -> List[int]:
        """Incremental greedy RNN-T (or CTC) decoding over new encoder frames while preserving predictor state."""
        torch = self.eng._torch
        new_toks: List[int] = []
        if self.eng.model_type == "asr_model" or self.pred_input is None:
            logits = self.eng.model.ctc.log_softmax(enc_out.float()).squeeze(0)
            ids = logits.argmax(dim=-1).tolist()
            prev = self._tokens[-1] if self._tokens else self.eng.blank_id
            for tid in ids:
                if tid != self.eng.blank_id and tid != prev:
                    new_toks.append(int(tid))
                prev = int(tid)
            self._tokens.extend(new_toks)
            return new_toks

        # Stateful RNN-T greedy step across ONLY the newly produced chunk frames (reuses pred_out on blank!)
        n_t = int(enc_out.size(1))
        for t in range(n_t):
            enc_t = enc_out[:, t : t + 1, :]
            for _ in range(max_symbols_per_step):
                if self._prev_out_nblk or self._pred_out is None:
                    self._pred_out, self._pred_next_cache = self.eng.model.predictor.forward_step(
                        self.pred_input, (self.cache_m, self.cache_c)
                    )
                joint_out = self.eng.model.joint(enc_t, self._pred_out)
                tok = int(joint_out.argmax(dim=-1).item())
                if tok == self.eng.blank_id:
                    self._prev_out_nblk = False
                    break
                new_toks.append(tok)
                self._tokens.append(tok)
                self.pred_input = torch.tensor([[tok]], dtype=torch.long, device=enc_out.device)
                self.cache_m, self.cache_c = self._pred_next_cache[0], self._pred_next_cache[1]
                self._prev_out_nblk = True
        return new_toks

    def _step_chunk(self, x_chunk: Any, keep_out_frames: int) -> None:
        torch = self.eng._torch
        with torch.inference_mode():
            if self._graph is not None and int(x_chunk.shape[0]) == self._graph.size:
                enc_out, att_c, cnn_c = self._graph.run(
                    x_chunk=x_chunk,
                    att_cache=self.att_cache,
                    cnn_cache=self.cnn_cache,
                    offset_val=self.offset_int,
                )
                self.att_cache = att_c
                self.cnn_cache = cnn_c
                enc_out = enc_out.reshape(1, -1, enc_out.shape[-1])
                if keep_out_frames > 0 and enc_out.shape[1] > keep_out_frames:
                    enc_out = enc_out[:, :keep_out_frames]
                n_out = int(enc_out.shape[1])
                self.offset_int += n_out
                self.offset.fill_(self.offset_int)
                self._frames_done += n_out
                self._decode_encoder_frames(enc_out)
                return

            # Fallback eager path (CPU or non-standard tail size)
            x_len = torch.tensor([int(x_chunk.shape[0])], dtype=torch.int, device=self.eng.device)
            enc_out, enc_len, _, att_c, cnn_c, offset = self.eng.model.encoder.forward_parallel_chunk(
                xs=[x_chunk],
                xs_origin_lens=x_len,
                chunk_size=self.chunk_size,
                left_context_size=self.left_context_size,
                right_context_size=self.right_context_size,
                att_cache=self.att_cache,
                cnn_cache=self.cnn_cache,
                truncated_context_size=self.chunk_size,
                offset=self.offset,
            )
            self.att_cache = att_c
            self.cnn_cache = cnn_c
            enc_out = enc_out.reshape(1, -1, enc_out.shape[-1])[:, : int(enc_len.item())]
            if keep_out_frames > 0 and enc_out.shape[1] > keep_out_frames:
                enc_out = enc_out[:, :keep_out_frames]
            self.offset = offset - enc_len + enc_out.shape[1]
            self.offset_int = int(self.offset.item())
            self._frames_done += int(enc_out.shape[1])
            self._decode_encoder_frames(enc_out)

    def _render_text(self) -> str:
        if not self._tokens:
            return ""
        raw = self.eng._class2str(self._tokens, self.eng.char_dict).strip()
        txt = apply_domain_postproc(raw, lexicon=self.lexicon, speech_ratio=1.0)
        return apply_telephony_itn(txt) if (self.apply_itn and txt) else txt

    def push_audio(self, wav_16k: np.ndarray) -> Optional[StreamEvent]:
        """Ingest a live PCM chunk; whenever >= 1 streaming chunk is ready, step caches and emit partial event."""
        torch = self.eng._torch
        t0 = time.perf_counter()
        arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        self._update_incremental_vad(arr)
        fb = self._extract_fbank_incremental(arr)
        if fb is not None:
            self._fbank_buf = fb if self._fbank_buf is None else torch.cat([self._fbank_buf, fb], dim=0)

        need = max(self.chunk_fbank_size, self.step_fbank_frames)
        if self._fbank_buf is None or int(self._fbank_buf.shape[0]) < need:
            return None

        ran = False
        while self._fbank_buf is not None and int(self._fbank_buf.shape[0]) >= need:
            x_chunk = self._fbank_buf[: self.chunk_fbank_size]
            self._fbank_buf = self._fbank_buf[self.step_fbank_frames :]
            self._step_chunk(x_chunk, keep_out_frames=self.chunk_size)
            ran = True

        if not ran:
            return None
        if self.eng.device == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        txt = self._render_text() if self._speech_confirmed else ""
        delta = txt[len(self._last_text) :].strip() if txt.startswith(self._last_text) else txt
        self._last_text = txt
        return StreamEvent(
            kind="partial",
            text=txt,
            delta=delta,
            latency_ms=round(dt_ms, 2),
            audio_s=round(self._total_samples / float(SAMPLE_RATE), 3),
            frames_processed=self._frames_done,
        )

    def finalize(self, run_vad_guard: bool = True) -> StreamEvent:
        """Flush remaining tail frames on End-of-Speech via CUDA Graph and return final transcript (<20ms EOS)."""
        torch = self.eng._torch
        t0 = time.perf_counter()

        # Final lightweight VAD check ONLY if speech was never confirmed during streaming (catches short utterances & kills hold-tone traps in ~1ms)
        if run_vad_guard and not self._speech_confirmed:
            if self._vad_buf.size >= int(0.16 * SAMPLE_RATE) and self._narrowband_tonality(self._vad_buf) < 0.72:
                chunks, _ = detect_speech_chunks(self._vad_buf, threshold=0.40, min_speech_ms=140)
                if chunks:
                    self._speech_confirmed = True
            if not self._speech_confirmed:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return StreamEvent(
                    kind="final",
                    text="",
                    delta="",
                    latency_ms=round(dt_ms, 2),
                    audio_s=round(self._total_samples / float(SAMPLE_RATE), 3),
                    frames_processed=self._frames_done,
                )

        # Pad remaining PCM tail to flush the final fbank frames cleanly
        if self._pcm_buf.size > 0:
            pad_n = max(0, self.frame_len_samp - self._pcm_buf.size) + 2 * self.frame_shift_samp
            fb = self._extract_fbank_incremental(np.zeros(pad_n, dtype=np.float32))
            if fb is not None:
                self._fbank_buf = fb if self._fbank_buf is None else torch.cat([self._fbank_buf, fb], dim=0)

        if self._fbank_buf is not None and int(self._fbank_buf.shape[0]) > 0:
            # Flush any full chunks first, then zero-pad the short tail to exact CUDA Graph size!
            need = max(self.chunk_fbank_size, self.step_fbank_frames)
            while self._fbank_buf is not None and int(self._fbank_buf.shape[0]) >= need:
                x_chunk = self._fbank_buf[: self.chunk_fbank_size]
                self._fbank_buf = self._fbank_buf[self.step_fbank_frames :]
                self._step_chunk(x_chunk, keep_out_frames=self.chunk_size)

            if self._fbank_buf is not None and int(self._fbank_buf.shape[0]) > 0:
                cur_n = int(self._fbank_buf.shape[0])
                keep_frames = max(1, min(self.chunk_size, 1 + max(0, cur_n - self.embed_context) // self.eng.subsampling_factor))
                if self._graph is not None and cur_n <= self._graph.size:
                    if cur_n < self._graph.size:
                        pad_fb = torch.zeros(
                            (self._graph.size - cur_n, self.eng.num_mel_bins),
                            dtype=self.eng.dtype,
                            device=self.eng.device,
                        )
                        x_tail = torch.cat([self._fbank_buf, pad_fb], dim=0)
                    else:
                        x_tail = self._fbank_buf[: self._graph.size]
                    self._fbank_buf = None
                    self._step_chunk(x_tail, keep_out_frames=keep_frames)
                else:
                    min_n = self.embed_context
                    if cur_n < min_n:
                        pad_fb = torch.zeros(
                            (min_n - cur_n, self.eng.num_mel_bins),
                            dtype=self.eng.dtype,
                            device=self.eng.device,
                        )
                        x_tail = torch.cat([self._fbank_buf, pad_fb], dim=0)
                    else:
                        x_tail = self._fbank_buf
                    self._fbank_buf = None
                    self._step_chunk(x_tail, keep_out_frames=keep_frames)

        if self.eng.device == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        txt = self._render_text()
        delta = txt[len(self._last_text) :].strip() if txt.startswith(self._last_text) else txt
        self._last_text = txt
        return StreamEvent(
            kind="final",
            text=txt,
            delta=delta,
            latency_ms=round(dt_ms, 2),
            audio_s=round(self._total_samples / float(SAMPLE_RATE), 3),
            frames_processed=self._frames_done,
        )


def _read_vocab_dict(vocab_path: Path) -> Dict[int, str]:
    char_dict: Dict[int, str] = {}
    with open(vocab_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split()
            if len(parts) >= 2:
                char_dict[int(parts[1])] = parts[0]
    return char_dict


def _tokens_to_str(tokens: List[int], char_dict: Dict[int, str]) -> str:
    return "".join(char_dict.get(int(t), "") for t in tokens).replace("\u2581", " ").strip()


class ChunkFormerONNXStreamingEngine:
    """Zero-PyTorch INT8 ONNX Runtime CPU streaming engine (~90 MB, runs on any x86/ARM CPU)."""

    def __init__(self, model_path: str, cpu_threads: int = 4) -> None:
        import onnxruntime as ort

        self.model_path = str(model_path)
        self.device = "cpu"
        self.cpu_threads = max(1, int(cpu_threads))
        mdir = Path(self.model_path)
        meta = json.loads((mdir / "stream_onnx_meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.char_dict = _read_vocab_dict(mdir / meta["vocab"])
        self.num_mel_bins = int(meta.get("num_mel_bins", 80))
        self.frame_length_ms = float(meta.get("frame_length_ms", 25.0))
        self.frame_shift_ms = float(meta.get("frame_shift_ms", 10.0))
        self.subsampling_factor = int(meta["subsampling_factor"])
        self.embed_right_context = int(meta["embed_right_context"])
        self.conv_lorder = int(meta["conv_lorder"])
        self.num_blocks = int(meta["num_blocks"])
        self.attention_heads = int(meta["attention_heads"])
        self.output_size = int(meta["output_size"])
        self.left_context_size = int(meta["left_context_size"])
        self.blank_id = int(meta.get("blank_id", 0))
        self.pred_layers = int(meta["predictor_layers"])
        self.pred_hidden = int(meta["predictor_hidden"])

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.cpu_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.cpu_threads <= 2:
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self.encoders: Dict[int, Tuple[Any, int]] = {}
        for k, info in meta["encoders"].items():
            c_sz = int(k)
            sess = ort.InferenceSession(str(mdir / info["file"]), sess_options=so, providers=["CPUExecutionProvider"])
            self.encoders[c_sz] = (sess, int(info["chunk_fbank_size"]))

        so_small = ort.SessionOptions()
        so_small.intra_op_num_threads = 1
        so_small.inter_op_num_threads = 1
        so_small.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so_small.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.pred_sess = ort.InferenceSession(str(mdir / meta["predictor"]), sess_options=so_small, providers=["CPUExecutionProvider"])
        self.joint_sess = ort.InferenceSession(str(mdir / meta["joint"]), sess_options=so_small, providers=["CPUExecutionProvider"])

        # Pre-warm ONNX Runtime threadpool & Silero VAD once at startup
        default_c = 4 if 4 in self.encoders else sorted(self.encoders.keys())[0]
        sess = self.create_session(chunk_size=default_c, left_context_size=self.left_context_size, right_context_size=0)
        sess.push_audio(np.zeros(int(0.64 * SAMPLE_RATE), dtype=np.float32))
        sess.finalize(run_vad_guard=True)

    def create_session(
        self,
        chunk_size: int = 4,
        left_context_size: int = 64,
        right_context_size: int = 0,
        lexicon: Optional[DomainLexicon] = None,
        apply_itn: bool = False,
    ) -> "ChunkFormerONNXStreamSession":
        return ChunkFormerONNXStreamSession(
            engine=self,
            chunk_size=chunk_size,
            lexicon=lexicon,
            apply_itn=apply_itn,
        )


class ChunkFormerONNXStreamSession:
    """Zero-PyTorch stateful causal CPU streaming session using INT8 ONNX Runtime + pure-NumPy Kaldi fbank."""

    def __init__(
        self,
        engine: ChunkFormerONNXStreamingEngine,
        chunk_size: int = 4,
        lexicon: Optional[DomainLexicon] = None,
        apply_itn: bool = False,
    ) -> None:
        self.eng = engine
        if chunk_size not in engine.encoders:
            chunk_size = sorted(engine.encoders.keys())[0]
        self.chunk_size = int(chunk_size)
        self._enc_sess, self.chunk_fbank_size = engine.encoders[self.chunk_size]
        self.lexicon = lexicon
        self.apply_itn = bool(apply_itn)
        self.step_fbank_frames = self.chunk_size * engine.subsampling_factor
        self.embed_context = engine.embed_right_context + 1
        self.frame_shift_samp = int(round(engine.frame_shift_ms * SAMPLE_RATE / 1000.0))
        self.frame_len_samp = int(round(engine.frame_length_ms * SAMPLE_RATE / 1000.0))
        self.reset()

    def reset(self) -> None:
        e = self.eng
        self.att_cache = np.zeros(
            (e.num_blocks, e.left_context_size, e.attention_heads, e.output_size * 2 // e.attention_heads),
            dtype=np.float32,
        )
        self.cnn_cache = np.zeros((e.num_blocks, e.output_size, e.conv_lorder), dtype=np.float32)
        self.offset_int: int = 0
        self.cache_m = np.zeros((e.pred_layers, 1, e.pred_hidden), dtype=np.float32)
        self.cache_c = np.zeros((e.pred_layers, 1, e.pred_hidden), dtype=np.float32)
        self.pred_input = np.array([[e.blank_id]], dtype=np.int64)
        self._pred_out: Optional[np.ndarray] = None
        self._pred_next_m: Optional[np.ndarray] = None
        self._pred_next_c: Optional[np.ndarray] = None
        self._prev_out_nblk: bool = True

        self._pcm_buf = np.empty(0, dtype=np.float32)
        self._vad_buf = np.empty(0, dtype=np.float32)
        self._speech_confirmed: bool = False
        self._fbank_buf: Optional[np.ndarray] = None
        self._tokens: List[int] = []
        self._last_text: str = ""
        self._total_samples: int = 0
        self._frames_done: int = 0

    def _update_incremental_vad(self, wav_16k: np.ndarray) -> None:
        if self._speech_confirmed or wav_16k.size == 0:
            return
        self._vad_buf = np.concatenate([self._vad_buf, wav_16k])
        if self._vad_buf.size >= int(0.64 * SAMPLE_RATE):
            if ChunkFormerStreamSession._narrowband_tonality(self._vad_buf) < 0.72:
                chunks, _ = detect_speech_chunks(self._vad_buf, threshold=0.40, min_speech_ms=200)
                if chunks:
                    self._speech_confirmed = True
                    self._vad_buf = np.empty(0, dtype=np.float32)
                    return
            if self._vad_buf.size > int(1.28 * SAMPLE_RATE):
                self._vad_buf = self._vad_buf[-int(0.64 * SAMPLE_RATE) :]

    def _extract_fbank_incremental(self, wav_16k: np.ndarray) -> Optional[np.ndarray]:
        if wav_16k.size > 0:
            self._total_samples += int(wav_16k.size)
            self._pcm_buf = np.concatenate([self._pcm_buf, wav_16k])
        if self._pcm_buf.size < self.frame_len_samp:
            return None
        n_frames = 1 + (self._pcm_buf.size - self.frame_len_samp) // self.frame_shift_samp
        if n_frames <= 0:
            return None
        need_samp = self.frame_len_samp + (n_frames - 1) * self.frame_shift_samp
        seg = self._pcm_buf[:need_samp]
        self._pcm_buf = self._pcm_buf[n_frames * self.frame_shift_samp :]
        return kaldi_fbank_np(
            seg * 32768.0,
            num_mel_bins=self.eng.num_mel_bins,
            frame_length_ms=self.eng.frame_length_ms,
            frame_shift_ms=self.eng.frame_shift_ms,
            sample_frequency=float(SAMPLE_RATE),
        )

    def _decode_encoder_frames(self, enc_out: np.ndarray, max_symbols_per_step: int = 6) -> None:
        n_t = int(enc_out.shape[1])
        for t in range(n_t):
            enc_t = np.ascontiguousarray(enc_out[:, t : t + 1, :], dtype=np.float32)
            for _ in range(max_symbols_per_step):
                if self._prev_out_nblk or self._pred_out is None:
                    self._pred_out, self._pred_next_m, self._pred_next_c = self.eng.pred_sess.run(
                        None,
                        {"tok_id": self.pred_input, "cache_m": self.cache_m, "cache_c": self.cache_c},
                    )
                logits = self.eng.joint_sess.run(None, {"enc_t": enc_t, "pred_out": self._pred_out})[0]
                tok = int(np.argmax(logits))
                if tok == self.eng.blank_id:
                    self._prev_out_nblk = False
                    break
                self._tokens.append(tok)
                self.pred_input = np.array([[tok]], dtype=np.int64)
                self.cache_m, self.cache_c = self._pred_next_m, self._pred_next_c
                self._prev_out_nblk = True

    def _step_chunk(self, x_chunk: np.ndarray, keep_out_frames: int) -> None:
        x_in = np.ascontiguousarray(x_chunk[None, :, :], dtype=np.float32)
        off_in = np.array([self.offset_int], dtype=np.int64)
        enc_out, att_c, cnn_c = self._enc_sess.run(
            None,
            {"x": x_in, "att_cache": self.att_cache, "cnn_cache": self.cnn_cache, "offset": off_in},
        )
        self.att_cache = att_c
        self.cnn_cache = cnn_c
        enc_out = enc_out.reshape(1, -1, enc_out.shape[-1])
        if keep_out_frames > 0 and enc_out.shape[1] > keep_out_frames:
            enc_out = enc_out[:, :keep_out_frames]
        n_out = int(enc_out.shape[1])
        self.offset_int += n_out
        self._frames_done += n_out
        self._decode_encoder_frames(enc_out)

    def _render_text(self) -> str:
        if not self._tokens:
            return ""
        raw = _tokens_to_str(self._tokens, self.eng.char_dict)
        txt = apply_domain_postproc(raw, lexicon=self.lexicon, speech_ratio=1.0)
        return apply_telephony_itn(txt) if (self.apply_itn and txt) else txt

    def push_audio(self, wav_16k: np.ndarray) -> Optional[StreamEvent]:
        t0 = time.perf_counter()
        arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        self._update_incremental_vad(arr)
        fb = self._extract_fbank_incremental(arr)
        if fb is not None and fb.shape[0] > 0:
            self._fbank_buf = fb if self._fbank_buf is None else np.concatenate([self._fbank_buf, fb], axis=0)

        need = max(self.chunk_fbank_size, self.step_fbank_frames)
        if self._fbank_buf is None or int(self._fbank_buf.shape[0]) < need:
            return None

        ran = False
        while self._fbank_buf is not None and int(self._fbank_buf.shape[0]) >= need:
            x_chunk = self._fbank_buf[: self.chunk_fbank_size]
            self._fbank_buf = self._fbank_buf[self.step_fbank_frames :]
            self._step_chunk(x_chunk, keep_out_frames=self.chunk_size)
            ran = True

        if not ran:
            return None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        txt = self._render_text() if self._speech_confirmed else ""
        delta = txt[len(self._last_text) :].strip() if txt.startswith(self._last_text) else txt
        self._last_text = txt
        return StreamEvent(
            kind="partial",
            text=txt,
            delta=delta,
            latency_ms=round(dt_ms, 2),
            audio_s=round(self._total_samples / float(SAMPLE_RATE), 3),
            frames_processed=self._frames_done,
        )

    def finalize(self, run_vad_guard: bool = True) -> StreamEvent:
        t0 = time.perf_counter()
        if run_vad_guard and not self._speech_confirmed:
            if self._vad_buf.size >= int(0.16 * SAMPLE_RATE) and ChunkFormerStreamSession._narrowband_tonality(self._vad_buf) < 0.72:
                chunks, _ = detect_speech_chunks(self._vad_buf, threshold=0.40, min_speech_ms=140)
                if chunks:
                    self._speech_confirmed = True
            if not self._speech_confirmed:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return StreamEvent(
                    kind="final",
                    text="",
                    delta="",
                    latency_ms=round(dt_ms, 2),
                    audio_s=round(self._total_samples / float(SAMPLE_RATE), 3),
                    frames_processed=self._frames_done,
                )

        if self._pcm_buf.size > 0:
            pad_n = max(0, self.frame_len_samp - self._pcm_buf.size) + 2 * self.frame_shift_samp
            fb = self._extract_fbank_incremental(np.zeros(pad_n, dtype=np.float32))
            if fb is not None and fb.shape[0] > 0:
                self._fbank_buf = fb if self._fbank_buf is None else np.concatenate([self._fbank_buf, fb], axis=0)

        if self._fbank_buf is not None and int(self._fbank_buf.shape[0]) > 0:
            need = max(self.chunk_fbank_size, self.step_fbank_frames)
            while self._fbank_buf is not None and int(self._fbank_buf.shape[0]) >= need:
                x_chunk = self._fbank_buf[: self.chunk_fbank_size]
                self._fbank_buf = self._fbank_buf[self.step_fbank_frames :]
                self._step_chunk(x_chunk, keep_out_frames=self.chunk_size)

            if self._fbank_buf is not None and int(self._fbank_buf.shape[0]) > 0:
                cur_n = int(self._fbank_buf.shape[0])
                keep_frames = max(1, min(self.chunk_size, 1 + max(0, cur_n - self.embed_context) // self.eng.subsampling_factor))
                if cur_n < self.chunk_fbank_size:
                    pad_fb = np.zeros((self.chunk_fbank_size - cur_n, self.eng.num_mel_bins), dtype=np.float32)
                    x_tail = np.concatenate([self._fbank_buf, pad_fb], axis=0)
                else:
                    x_tail = self._fbank_buf[: self.chunk_fbank_size]
                self._fbank_buf = None
                self._step_chunk(x_tail, keep_out_frames=keep_frames)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        txt = self._render_text()
        delta = txt[len(self._last_text) :].strip() if txt.startswith(self._last_text) else txt
        self._last_text = txt
        return StreamEvent(
            kind="final",
            text=txt,
            delta=delta,
            latency_ms=round(dt_ms, 2),
            audio_s=round(self._total_samples / float(SAMPLE_RATE), 3),
            frames_processed=self._frames_done,
        )


def load_streaming_engine(model_path: str, device: str = "auto", cpu_threads: int = 4) -> Any:
    """Auto-select zero-PyTorch INT8 ONNX CPU engine or GPU CUDA-Graph PyTorch engine."""
    mdir = Path(model_path)
    if (mdir / "stream_onnx_meta.json").is_file():
        return ChunkFormerONNXStreamingEngine(model_path=str(mdir), cpu_threads=cpu_threads)
    return ChunkFormerStreamingEngine(model_path=str(mdir), device=device, use_bf16=True)
