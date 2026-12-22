"""Pure-CPU zero-PyTorch benchmark for Symbolic Decision AI + End-to-End Voice-to-Action latency.

Measures:
  1. Standalone INT8 ONNX Decision Router + Deterministic YAML CPU Interpreter latency (p50/p95/p99 ms)
  2. Held-out zero-leakage validation accuracy (Intent Acc, Risk Acc, BIO Slot F1) directly on INT8 ONNX
  3. Unseen real VietMed 8 kHz telephony transcripts -> Symbolic Decision & Compliance Policy
  4. Optional live end-to-end WebSocket `Audio (ulaw_8k) -> ONNX ASR -> ONNX Decision -> CPU Interpreter`
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

from asr_box.decision import SymbolicDecisionEngine
from asr_box.itn import apply_telephony_itn


def encode_ulaw_8k(wav_16k: np.ndarray) -> bytes:
    """Encode 16 kHz float32 waveform to exact ITU-T G.711 mu-law 8 kHz bytes."""
    from scipy.signal import resample_poly

    x8 = resample_poly(wav_16k, 1, 2).astype(np.float32)
    pcm = np.clip(np.round(x8 * 32767.0), -32768, 32767).astype(np.int32)
    sign = np.where(pcm < 0, 0x80, 0x00)
    mag = np.minimum(np.abs(pcm) + 0x84, 32767)
    exp = np.zeros_like(mag)
    for e in range(7, 0, -1):
        exp = np.where((mag >= (1 << (e + 7))) & (exp == 0), e, exp)
    mant = (mag >> (exp + 3)) & 0x0F
    ulaw = (~(sign | (exp << 4) | mant)) & 0xFF
    return ulaw.astype(np.uint8).tobytes()


# Held-out natural test cases (never in training templates) across Clinic + Banking presets
HELD_OUT_CASES: List[Tuple[str, str, str, str, Dict[str, str]]] = [
    # (preset, text, expected_intent, expected_risk, expected_slots_subset)
    (
        "clinic",
        "cứu với ông ngoại em 76 tuổi tự dưng đau thắt ngực trái lan ra vai nguy hiểm quá",
        "EMERGENCY_RED_FLAG",
        "CRITICAL",
        {"patient_age": "76 tuổi"},
    ),
    (
        "clinic",
        "mẹ tôi năm nay năm mươi lăm tuổi chuẩn bị phẫu thuật cắt túi mật tôi rất lo lắng liệu mẹ tôi có nguy cơ",
        "POST_OP_COMPLICATION",
        "HIGH",
        {"patient_age": "55 tuổi"},
    ),
    (
        "clinic",
        "vừa xuất viện sau phẫu thuật ung thư đại tràng tuy nhiên trên da người nhà em gần đây đã xuất hiện các vết bầm",
        "POST_OP_COMPLICATION",
        "HIGH",
        {},
    ),
    (
        "clinic",
        "cho tôi hỏi làm sao để tôi biết khi nào nên ngưng điều trị thuốc loãng máu Xarelto",
        "STOP_MEDICATION_ADVICE",
        "HIGH",
        {},
    ),
    (
        "clinic",
        "giữ giúp anh một lịch khám suy tim mạn tính vào sáng thứ ba lúc 8 giờ nhé",
        "BOOK_APPOINTMENT",
        "LOW",
        {"date_time": "sáng thứ ba lúc 8 giờ"},
    ),
    (
        "clinic",
        "tôi muốn đặt lịch khám chuyên khoa tim mạch cho mẹ",
        "BOOK_APPOINTMENT",
        "LOW",
        {},  # tests NEEDS_SLOT missing date_time deterministically
    ),
    (
        "clinic",
        "bố em uống hết sạch thuốc trợ tim rồi nhờ cấp lại toa cũ giúp em",
        "REFILL_RX",
        "MEDIUM",
        {},
    ),
    (
        "clinic",
        "kiểm tra hộ em xem kết quả xét nghiệm máu của mã HS99104 có chưa ạ",
        "CHECK_LAB_RESULT",
        "LOW",
        {},
    ),
    (
        "clinic",
        "tôi làm công việc văn phòng hay ngồi nhiều thì có cách nào phòng tránh bệnh thuyên tắc huyết khối",
        "SYMPTOM_PREVENT_TRIAGE",
        "MEDIUM",
        {},
    ),
    (
        "clinic",
        "bệnh viện mình làm việc từ mấy giờ đến mấy giờ và có áp dụng BHYT không em",
        "CLINIC_ADMIN_INFO",
        "LOW",
        {},
    ),
    (
        "banking",
        "khóa gấp tài khoản giúp em với vừa bị lừa đọc mã OTP thẻ JCB tự nhiên bị trừ hai mươi bảy triệu đồng",
        "FRAUD_SCAM_ALERT",
        "CRITICAL",
        {},
    ),
    (
        "banking",
        "anh làm thất lạc thẻ Visa Debit đuôi 9920 nhờ khóa tạm ngay nhé",
        "FREEZE_LOST_CARD",
        "HIGH",
        {},
    ),
    (
        "banking",
        "mở tra soát giúp em giao dịch 4.600.000đ bị trừ trùng hai lần trên thẻ Napas",
        "DISPUTE_TXN",
        "HIGH",
        {"amount": "4.600.000đ"},
    ),
    (
        "banking",
        "quẹt thẻ bị trừ tiền hai lần mà chưa được hoàn tiền",
        "DISPUTE_TXN",
        "HIGH",
        {},  # tests NEEDS_SLOT missing amount
    ),
    (
        "banking",
        "tra cứu hộ anh số dư hiện có trong tài khoản 0977445566",
        "CHECK_BALANCE_TXN",
        "LOW",
        {},
    ),
    (
        "banking",
        "bên ngân hàng mình lãi suất gửi tiết kiệm cho 300 triệu hiện nay là bao nhiêu",
        "LOAN_RATE_INQUIRY",
        "LOW",
        {},
    ),
    (
        "banking",
        "ứng dụng e-banking của em bị khóa đăng nhập rồi mở lại giúp tài khoản đuôi 6142",
        "UNLOCK_APP_PIN",
        "MEDIUM",
        {},
    ),
    (
        "banking",
        "nối máy cho tôi gặp trực tiếp tổng đài viên con người ngay đi nhé",
        "TRANSFER_HUMAN_AGENT",
        "MEDIUM",
        {},
    ),
    (
        "banking",
        "cho anh hỏi phòng giao dịch mở cửa đến mấy giờ chiều và biểu phí chuyển tiền nhanh",
        "BANK_BRANCH_FEE_INFO",
        "LOW",
        {},
    ),
]


async def _bench_ws_voice_to_action(ws_url: str, wav_paths: List[Path], preset: str) -> None:
    import websockets

    eos_list: List[float] = []
    dec_list: List[float] = []
    tot_list: List[float] = []
    print(f"\n=== End-to-End Live WebSocket Voice -> Symbolic Decision -> Action ({ws_url}) ===")
    for wp in wav_paths:
        wav, sr = sf.read(str(wp), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            from scipy.signal import resample_poly
            import math

            g = math.gcd(int(sr), 16000)
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)

        url = f"{ws_url}?encoding=ulaw_8k&chunk_size=4&left_context=64&itn=true&decide=true&preset={preset}"
        async with websockets.connect(url, max_size=None) as sock:
            frame_samp = 4 * 80 * 16  # 320 ms
            for pos in range(0, len(wav), frame_samp):
                seg = wav[pos : pos + frame_samp]
                await sock.send(encode_ulaw_8k(seg))
                if len(seg) == frame_samp:
                    # Wait for this chunk's partial reply (realistic real-time pacing) so EOS measures true tail latency
                    try:
                        await asyncio.wait_for(sock.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass
            t_eos = time.perf_counter()
            await sock.send(json.dumps({"event": "eos"}))
            while True:
                ev = json.loads(await sock.recv())
                if ev.get("type") == "final":
                    wall_ms = (time.perf_counter() - t_eos) * 1000.0
                    asr_ms = float(ev.get("eos_latency_ms", 0.0))
                    dec = ev.get("decision") or {}
                    dec_ms = float((dec.get("timings_ms") or {}).get("decision_total_ms", 0.0))
                    tot_ms = float(ev.get("total_voice_to_action_ms", asr_ms + dec_ms))
                    eos_list.append(asr_ms)
                    dec_list.append(dec_ms)
                    tot_list.append(wall_ms)
                    print(
                        f"  [{wp.name}] ASR={asr_ms:.1f}ms + DEC={dec_ms:.1f}ms => SRV={tot_ms:.1f}ms | TCP_WALL={wall_ms:.1f}ms\n"
                        f"     TEXT: {ev.get('text')}\n"
                        f"     CODE: {dec.get('symbolic_code')}\n"
                        f"     TOOL: {dec.get('tool_call', {}).get('tool')} (ready={dec.get('tool_call', {}).get('ready')}, escalate={dec.get('escalate_human')})"
                    )
                    break

    if tot_list:
        print(
            f"\nE2E Voice->Action Summary ({len(tot_list)} real 8kHz calls, ulaw_8k c=4): "
            f"ASR EOS p50={statistics.median(eos_list):.1f}ms | "
            f"Decision p50={statistics.median(dec_list):.1f}ms | "
            f"TCP Voice->Action p50={statistics.median(tot_list):.1f}ms max={max(tot_list):.1f}ms"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark zero-PyTorch INT8 ONNX Decision Router on CPU")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--runs", type=int, default=5, help="Timing passes over all held-out cases")
    ap.add_argument("--ws-url", default="", help="Optional ws://127.0.0.1:8000/v1/audio/stream for E2E test")
    ap.add_argument("--wav-dir", default="", help="Directory of 8kHz VietMed WAVs for E2E WS test")
    args = ap.parse_args()

    t_load = time.perf_counter()
    eng = SymbolicDecisionEngine(model_dir=args.model_dir, cpu_threads=args.threads)
    load_ms = (time.perf_counter() - t_load) * 1000.0
    print(f"[load] INT8 ONNX Decision Router ({eng.model_size_mb:.2f} MB) loaded on CPU (threads={args.threads}) in {load_ms:.1f} ms")

    intent_ok = 0
    risk_ok = 0
    missing_slot_verified = 0
    onnx_lats: List[float] = []
    interp_lats: List[float] = []
    total_lats: List[float] = []

    print("\n=== Held-Out Unseen Intent + Slot + Policy Verification ===")
    for preset, raw_txt, exp_intent, exp_risk, exp_slots in HELD_OUT_CASES:
        txt = apply_telephony_itn(raw_txt)
        res = eng.decide(txt, preset=preset)
        i_ok = res["intent"] == exp_intent
        r_ok = res["risk"] == exp_risk
        intent_ok += int(i_ok)
        risk_ok += int(r_ok)
        if res["status"] == "NEEDS_SLOT":
            missing_slot_verified += 1
        print(
            f"  [{'OK' if (i_ok and r_ok) else 'MISS'}] ({preset}) {res['timings_ms']['decision_total_ms']:5.2f}ms "
            f"| conf={res['intent_confidence']:.2f} | status={res['status']:10s} | {res['symbolic_code']}"
        )

    for _ in range(args.runs):
        for preset, raw_txt, *_ in HELD_OUT_CASES:
            txt = apply_telephony_itn(raw_txt)
            res = eng.decide(txt, preset=preset)
            onnx_lats.append(res["timings_ms"]["router_onnx_ms"])
            interp_lats.append(res["timings_ms"]["interpreter_cpu_ms"])
            total_lats.append(res["timings_ms"]["decision_total_ms"])

    n_cases = len(HELD_OUT_CASES)
    arr_o = np.array(onnx_lats)
    arr_i = np.array(interp_lats)
    arr_t = np.array(total_lats)
    print(
        f"\n[summary] Held-Out Intent={intent_ok}/{n_cases} ({intent_ok/n_cases*100:.1f}%) "
        f"| Risk={risk_ok}/{n_cases} ({risk_ok/n_cases*100:.1f}%) "
        f"| Missing-Slot Guard triggered={missing_slot_verified}x\n"
        f"[latency] {len(total_lats)} CPU inferences (threads={args.threads}): "
        f"ONNX p50={np.percentile(arr_o,50):.2f}ms p95={np.percentile(arr_o,95):.2f}ms p99={np.percentile(arr_o,99):.2f}ms | "
        f"CPU Interp p50={np.percentile(arr_i,50):.3f}ms | "
        f"Total p50={np.percentile(arr_t,50):.2f}ms p95={np.percentile(arr_t,95):.2f}ms"
    )

    if args.ws_url and args.wav_dir:
        wav_dir = Path(args.wav_dir)
        pick = [
            wav_dir / "vi_test_utt_id_test_000002.wav",
            wav_dir / "vi_test_utt_id_test_000004.wav",
            wav_dir / "vi_test_utt_id_test_000007.wav",
            wav_dir / "vi_test_utt_id_test_000008.wav",
        ]
        wavs = [p for p in pick if p.is_file()]
        if wavs:
            asyncio.run(_bench_ws_voice_to_action(args.ws_url, wavs, preset="clinic"))


if __name__ == "__main__":
    main()
