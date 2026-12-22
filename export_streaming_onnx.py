#!/usr/bin/env python3
"""Export causal `ChunkFormer-RNNT` streaming model to zero-PyTorch ONNX + INT8 CPU models (~90 MB).

Produces:
  - encoder_chunk_c{chunk_size}_int8.onnx  (12-layer stateful Conformer chunk encoder, INT8)
  - predictor_step_int8.onnx               (2-layer stateful RNN-T LSTM predictor, INT8)
  - joint_int8.onnx                        (RNN-T joint network -> logits, INT8)
  - vocab.txt, stream_onnx_meta.json       (drop-in for `ChunkFormerONNXStreamingEngine`)

Runs on ANY x86/ARM CPU via `onnxruntime` with ZERO PyTorch / CUDA / torchaudio dependency.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ExportableEncoderChunk(nn.Module):
    """Static-shape single-chunk causal ChunkFormer encoder for ONNX export."""

    def __init__(self, enc: nn.Module, chunk_size: int, left_context_size: int, right_context_size: int = 0) -> None:
        super().__init__()
        self.enc = enc
        self.chunk_size = int(chunk_size)
        self.left_context_size = int(left_context_size)
        self.right_context_size = int(right_context_size)
        self.subsampling = int(enc.embed.subsampling_rate)
        self.context = int(enc.embed.right_context) + 1
        self.size = (self.chunk_size - 1) * self.subsampling + self.context
        self.conv_lorder = int(enc.cnn_module_kernel // 2)
        self.max_len = 1 + (self.size - self.context) // self.subsampling
        self.xscale = float(getattr(enc.embed.pos_enc, "xscale", 1.0))

        with torch.no_grad():
            probe_x = torch.zeros((1, self.size, 80), dtype=torch.float32)
            probe_m = torch.ones((1, 1, self.size), dtype=torch.bool)
            _, pos_emb, _ = enc.embed(
                probe_x,
                probe_m,
                chunk_size=self.chunk_size,
                left_context_size=self.left_context_size,
                right_context_size=self.right_context_size,
            )
        self.register_buffer("const_pos_emb", pos_emb.detach().clone().float())
        self.register_buffer(
            "att_arange",
            torch.arange(0, self.left_context_size + self.chunk_size + self.right_context_size, dtype=torch.int64).unsqueeze(0),
        )
        self.register_buffer(
            "conv_arange",
            torch.arange(0, self.conv_lorder + self.chunk_size + self.conv_lorder, dtype=torch.int64).unsqueeze(0),
        )
        # Extract exact rel_shift gather index table numerically (replaces ONNX-unsupported as_strided!)
        pos_len = int(pos_emb.shape[1])
        probe_idx = torch.arange(pos_len, dtype=torch.float32).view(1, 1, 1, pos_len).expand(1, 1, self.chunk_size, pos_len).contiguous()
        shifted_idx = enc.encoders[0].self_attn.rel_shift(probe_idx, self.left_context_size, self.right_context_size).long()
        self.register_buffer("rel_shift_idx", shifted_idx)

    def _attn_single_chunk(
        self, attn: nn.Module, x: torch.Tensor, att_mask: torch.Tensor, att_cache_i: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact zero-unfold single-chunk causal attention matching ChunkFormer `forward_parallel_chunk`."""
        q, k, v = attn.forward_qkv(x, x, x)  # (1, h, T, d_k)
        q_t = q.transpose(1, 2)  # (1, T, h, d_k)
        kv_cur = torch.cat([k, v], dim=-1).transpose(1, 2).reshape(self.chunk_size, attn.h, attn.d_k * 2)
        kv = torch.cat([att_cache_i, kv_cur], dim=0)  # (left_context + T, h, 2*d_k)
        new_cache = kv[-self.left_context_size :]
        kv_b = kv.unsqueeze(0).transpose(1, 2)  # (1, h, left_context + T, 2*d_k)
        k_full, v_full = torch.split(kv_b, attn.d_k, dim=-1)

        p = attn.linear_pos(self.const_pos_emb).view(1, -1, attn.h, attn.d_k).transpose(1, 2)
        q_u = (q_t + attn.pos_bias_u).transpose(1, 2)
        q_v = (q_t + attn.pos_bias_v).transpose(1, 2)
        matrix_ac = torch.matmul(q_u, k_full.transpose(-2, -1))
        matrix_bd = torch.matmul(q_v, p.transpose(-2, -1))
        matrix_bd = torch.gather(matrix_bd, dim=-1, index=self.rel_shift_idx.expand(1, attn.h, self.chunk_size, -1))
        scores = (matrix_ac + matrix_bd) / math.sqrt(attn.d_k)
        return attn.forward_attention(v_full, scores, att_mask), new_cache

    def _conv_single_chunk(
        self, conv: nn.Module, x: torch.Tensor, mask_pad: torch.Tensor, cnn_cache_i: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact zero-unfold single-chunk causal depthwise conv matching ChunkFormer `forward_parallel_chunk`."""
        lorder = self.conv_lorder
        xc = x.transpose(1, 2)  # (1, C, T)
        xc = F.glu(conv.pointwise_conv1(xc), dim=1)  # (1, C, T)
        xc = torch.cat([cnn_cache_i.unsqueeze(0), xc], dim=-1)  # (1, C, lorder + T)
        new_cache = xc[0, :, -lorder:]
        xc = F.pad(xc, (0, lorder), "constant", 0.0)  # (1, C, lorder + T + lorder)
        xc = torch.where(mask_pad, xc, torch.zeros_like(xc))
        xc = conv.depthwise_conv(xc)
        if conv.use_layer_norm:
            xc = conv.activation(conv.norm(xc.transpose(1, 2))).transpose(1, 2)
        else:
            xc = conv.activation(conv.norm(xc))
        xc = conv.pointwise_conv2(xc)
        xc = torch.where(mask_pad[:, :, lorder:-lorder], xc, torch.zeros_like(xc))
        return xc.transpose(1, 2), new_cache

    def forward(
        self,
        x: torch.Tensor,
        att_cache: torch.Tensor,
        cnn_cache: torch.Tensor,
        offset: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.enc
        if enc.global_cmvn is not None:
            x = enc.global_cmvn(x)
        x = x.unsqueeze(1)
        x = enc.embed.conv(x)
        b, c, t, f = x.size()
        x = enc.embed.out(x.transpose(1, 2).contiguous().view(b, t, c * f))
        if self.xscale != 1.0:
            x = x * self.xscale

        upper_att = (self.chunk_size + self.right_context_size) + offset.unsqueeze(1)
        lower_att = self.chunk_size + self.right_context_size - self.max_len
        att_mask = ((lower_att <= self.att_arange) & (self.att_arange < upper_att)).flip(-1).unsqueeze(1)

        upper_conv = (self.chunk_size + self.conv_lorder) + offset.unsqueeze(1)
        lower_conv = max(self.chunk_size + self.conv_lorder - self.max_len, self.conv_lorder - self.right_context_size)
        mask_pad = ((lower_conv <= self.conv_arange) & (self.conv_arange < upper_conv)).flip(-1).unsqueeze(1)

        r_att: List[torch.Tensor] = []
        r_cnn: List[torch.Tensor] = []
        for i, layer in enumerate(enc.encoders):
            if layer.feed_forward_macaron is not None:
                res = x
                if layer.normalize_before:
                    x = layer.norm_ff_macaron(x)
                x = res + layer.ff_scale * layer.feed_forward_macaron(x)
                if not layer.normalize_before:
                    x = layer.norm_ff_macaron(x)

            res = x
            if layer.normalize_before:
                x = layer.norm_mha(x)
            x_att, new_att = self._attn_single_chunk(layer.self_attn, x, att_mask, att_cache[i])
            x = res + x_att
            if not layer.normalize_before:
                x = layer.norm_mha(x)

            res = x
            if layer.normalize_before:
                x = layer.norm_conv(x)
            x_conv, new_cnn = self._conv_single_chunk(layer.conv_module, x, mask_pad, cnn_cache[i])
            x = res + x_conv
            if not layer.normalize_before:
                x = layer.norm_conv(x)

            if layer.feed_forward is not None:
                res = x
                if layer.normalize_before:
                    x = layer.norm_ff(x)
                x = res + layer.ff_scale * layer.feed_forward(x)
                if not layer.normalize_before:
                    x = layer.norm_ff(x)

            if layer.conv_module is not None:
                x = layer.norm_final(x)

            r_att.append(new_att)
            r_cnn.append(new_cnn)
        if enc.normalize_before:
            x = enc.after_norm(x)
        return x, torch.stack(r_att, dim=0), torch.stack(r_cnn, dim=0)


class _ExportablePredictorStep(nn.Module):
    def __init__(self, predictor: nn.Module) -> None:
        super().__init__()
        self.predictor = predictor

    def forward(
        self, tok_id: torch.Tensor, cache_m: torch.Tensor, cache_c: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_out, new_cache = self.predictor.forward_step(tok_id, (cache_m, cache_c))
        return pred_out, new_cache[0], new_cache[1]


class _ExportableJoint(nn.Module):
    def __init__(self, joint: nn.Module) -> None:
        super().__init__()
        self.joint = joint

    def forward(self, enc_t: torch.Tensor, pred_out: torch.Tensor) -> torch.Tensor:
        return self.joint(enc_t, pred_out)


def _export_and_quantize(
    mod: nn.Module,
    args_tuple: tuple,
    input_names: List[str],
    output_names: List[str],
    fp32_path: Path,
    int8_path: Path,
    keep_fp32: bool = False,
) -> float:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    torch.onnx.export(
        mod,
        args_tuple,
        str(fp32_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    sz_mb = int8_path.stat().st_size / (1024 * 1024)
    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)
    return sz_mb


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Export ChunkFormer-RNNT to INT8 ONNX for zero-PyTorch CPU streaming")
    ap.add_argument("--model-path", required=True, help="Local ChunkFormer-RNNT directory")
    ap.add_argument("--out-dir", required=True, help="Output ONNX INT8 directory")
    ap.add_argument("--chunk-sizes", default="4,8", help="Comma-separated chunk_size values to export (4=320ms, 8=640ms)")
    ap.add_argument("--left-context", type=int, default=64)
    ap.add_argument("--keep-fp32", action="store_true")
    args = ap.parse_args()

    from chunkformer import ChunkFormerModel

    src_dir = Path(args.model_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[export_onnx] Loading ChunkFormer-RNNT from {src_dir} on CPU...", flush=True)
    cf = ChunkFormerModel.from_pretrained(str(src_dir)).cpu().float().eval()
    model = cf.model
    enc = model.encoder
    subsampling = int(enc.embed.subsampling_rate)
    embed_rc = int(enc.embed.right_context)
    conv_lorder = int(enc.cnn_module_kernel // 2)
    num_blocks = int(enc.num_blocks)
    att_heads = int(enc.attention_heads)
    out_size = int(enc._output_size)
    blank_id = int(getattr(model, "blank", 0))

    # Copy vocab.txt
    shutil.copy2(src_dir / "vocab.txt", out_dir / "vocab.txt")

    chunk_sizes = [int(x.strip()) for x in args.chunk_sizes.split(",") if x.strip()]
    exported_encoders = {}
    total_mb = 0.0

    for c_size in chunk_sizes:
        wrapper = _ExportableEncoderChunk(enc, chunk_size=c_size, left_context_size=args.left_context, right_context_size=0).eval()
        x = torch.zeros((1, wrapper.size, 80), dtype=torch.float32)
        att_c = torch.zeros((num_blocks, args.left_context, att_heads, out_size * 2 // att_heads), dtype=torch.float32)
        cnn_c = torch.zeros((num_blocks, out_size, conv_lorder), dtype=torch.float32)
        off = torch.zeros((1,), dtype=torch.int64)

        fp32_p = out_dir / f"encoder_chunk_c{c_size}_fp32.onnx"
        int8_p = out_dir / f"encoder_chunk_c{c_size}_int8.onnx"
        print(f"[export_onnx] Exporting & INT8-quantizing encoder chunk_size={c_size} (size={wrapper.size}, left={args.left_context})...", flush=True)
        mb = _export_and_quantize(
            wrapper,
            (x, att_c, cnn_c, off),
            ["x", "att_cache", "cnn_cache", "offset"],
            ["enc_out", "new_att_cache", "new_cnn_cache"],
            fp32_p,
            int8_p,
            keep_fp32=args.keep_fp32,
        )
        exported_encoders[str(c_size)] = {"file": int8_p.name, "chunk_fbank_size": wrapper.size, "size_mb": round(mb, 2)}
        total_mb += mb
        print(f"  -> {int8_p.name}: {mb:.1f} MB", flush=True)

    # Export RNN-T predictor step
    pred_w = _ExportablePredictorStep(model.predictor).eval()
    cm, cc = model.predictor.init_state(1, method="zero", device=torch.device("cpu"))
    tok = torch.tensor([[blank_id]], dtype=torch.long)
    pred_mb = _export_and_quantize(
        pred_w,
        (tok, cm, cc),
        ["tok_id", "cache_m", "cache_c"],
        ["pred_out", "new_m", "new_c"],
        out_dir / "predictor_step_fp32.onnx",
        out_dir / "predictor_step_int8.onnx",
        keep_fp32=args.keep_fp32,
    )
    total_mb += pred_mb
    print(f"  -> predictor_step_int8.onnx: {pred_mb:.1f} MB", flush=True)

    # Export RNN-T joint
    joint_w = _ExportableJoint(model.joint).eval()
    enc_t = torch.zeros((1, 1, out_size), dtype=torch.float32)
    pred_o = torch.zeros((1, 1, int(cm.shape[-1])), dtype=torch.float32)
    joint_mb = _export_and_quantize(
        joint_w,
        (enc_t, pred_o),
        ["enc_t", "pred_out"],
        ["logits"],
        out_dir / "joint_fp32.onnx",
        out_dir / "joint_int8.onnx",
        keep_fp32=args.keep_fp32,
    )
    total_mb += joint_mb
    print(f"  -> joint_int8.onnx: {joint_mb:.1f} MB", flush=True)

    meta = {
        "architecture": "chunkformer-rnnt-onnx-int8",
        "license": "CC-BY-4.0",
        "num_mel_bins": 80,
        "frame_length_ms": 25.0,
        "frame_shift_ms": 10.0,
        "subsampling_factor": subsampling,
        "embed_right_context": embed_rc,
        "conv_lorder": conv_lorder,
        "num_blocks": num_blocks,
        "attention_heads": att_heads,
        "output_size": out_size,
        "left_context_size": args.left_context,
        "blank_id": blank_id,
        "predictor_layers": int(cm.shape[0]),
        "predictor_hidden": int(cm.shape[-1]),
        "encoders": exported_encoders,
        "predictor": "predictor_step_int8.onnx",
        "joint": "joint_int8.onnx",
        "vocab": "vocab.txt",
    }
    (out_dir / "stream_onnx_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Quick parity verification on c4 encoder via ONNX Runtime CPU!
    import onnxruntime as ort

    c0 = chunk_sizes[0]
    sess = ort.InferenceSession(str(out_dir / f"encoder_chunk_c{c0}_int8.onnx"), providers=["CPUExecutionProvider"])
    w0 = _ExportableEncoderChunk(enc, chunk_size=c0, left_context_size=args.left_context, right_context_size=0).eval()
    rng = np.random.default_rng(42)
    rx = rng.standard_normal((1, w0.size, 80)).astype(np.float32)
    ra = np.zeros((num_blocks, args.left_context, att_heads, out_size * 2 // att_heads), dtype=np.float32)
    rc = np.zeros((num_blocks, out_size, conv_lorder), dtype=np.float32)
    ro = np.array([0], dtype=np.int64)
    with torch.no_grad():
        ref_o, _, _ = w0(torch.from_numpy(rx), torch.from_numpy(ra), torch.from_numpy(rc), torch.from_numpy(ro))
    ort_o, _, _ = sess.run(None, {"x": rx, "att_cache": ra, "cnn_cache": rc, "offset": ro})
    cos = float(np.dot(ref_o.numpy().ravel(), ort_o.ravel()) / (np.linalg.norm(ref_o.numpy()) * np.linalg.norm(ort_o) + 1e-9))
    print(f"[export_onnx] DONE in {time.perf_counter()-t0:.1f}s | total INT8 size={total_mb:.1f} MB | c{c0} FP32-vs-INT8 cosine={cos:.5f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
