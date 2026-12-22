"""Zero-PyTorch INT8 ONNX Dual-Head Symbolic Decision Router (`~5-12 ms` on 4-core CPU).

Dependencies: `onnxruntime`, `tokenizers` (Rust), `numpy`, and `PyYAML` via `asr_box.rules`.
Zero PyTorch, zero `transformers`, zero external network egress.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .rules import RulebookRegistry, format_symbolic_code

_PHATIC_WORDS = frozenset(
    {
        "alo",
        "a",
        "lô",
        "dạ",
        "vâng",
        "ừ",
        "ừm",
        "ờ",
        "à",
        "ơi",
        "ạ",
        "nhé",
        "nha",
        "em",
        "anh",
        "chị",
        "bác",
        "cô",
        "chú",
        "xin",
        "chào",
        "nghe",
        "rõ",
        "không",
        "hông",
        "có",
        "ai",
        "đó",
        "đây",
        "được",
        "chưa",
        "rồi",
        "ok",
        "okay",
        "hello",
        "hi",
        "hey",
        "yes",
        "yeah",
        "yep",
        "can",
        "you",
        "hear",
        "me",
        "test",
        "testing",
        "một",
        "hai",
        "ba",
        "one",
        "two",
        "three",
    }
)
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def _is_pure_phatic(text: str) -> bool:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    return 1 <= len(words) <= 8 and all(w in _PHATIC_WORDS for w in words)


def _softmax(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    e = np.exp(x - m)
    return e / float(np.sum(e) + 1e-12)


class SymbolicDecisionEngine:
    """Runs INT8 ONNX Dual-Head Intent + Risk + BIO-Slot Router and deterministic YAML CPU interpreter."""

    def __init__(
        self,
        model_dir: str | Path,
        rules_dir: Optional[str | Path] = None,
        cpu_threads: int = 2,
    ):
        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "decision_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing decision_meta.json in {self.model_dir}")
        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

        onnx_path = self.model_dir / self.meta["onnx_file"]
        tok_path = self.model_dir / self.meta["tokenizer_file"]
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing ONNX decision model: {onnx_path}")
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer file: {tok_path}")

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.max_len: int = int(self.meta.get("max_len", 96))
        self.intents: List[str] = list(self.meta["intents"])
        self.preset_intents: Dict[str, List[str]] = {
            k.lower(): list(v) for k, v in self.meta.get("preset_intents", {}).items()
        }
        self.intent_to_preset: Dict[str, str] = {}
        for p_name, i_list in self.preset_intents.items():
            for iname in i_list:
                self.intent_to_preset[iname] = p_name

        self.risks: List[str] = list(self.meta["risks"])
        self.bio_tags: List[str] = list(self.meta["bio_tags"])
        self.rules = RulebookRegistry(rules_dir=rules_dir)

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(cpu_threads))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if cpu_threads <= 2:
            # Avoid spin-wait stalls when sharing cores with live streaming ASR sessions
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.device = "cpu"
        self.model_size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)

        # Warm up once on init so the first live telephony turn has zero JIT/allocator jitter
        self._run_onnx("cho tôi đặt lịch khám ngày mai")

    def _run_onnx(self, text: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]], List[int], float]:
        t0 = time.perf_counter()
        enc = self.tokenizer.encode(text)
        ids = enc.ids[: self.max_len]
        mask = enc.attention_mask[: self.max_len]
        offsets = enc.offsets[: self.max_len]
        if not ids:
            ids = [0, 2]
            mask = [1, 1]
            offsets = [(0, 0), (0, 0)]
        ids_arr = np.asarray([ids], dtype=np.int64)
        mask_arr = np.asarray([mask], dtype=np.int64)
        intent_logits, risk_logits, slot_logits = self.session.run(
            None,
            {"input_ids": ids_arr, "attention_mask": mask_arr},
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return intent_logits[0], risk_logits[0], slot_logits[0], offsets, mask, dt_ms

    def _decode_slots(
        self,
        slot_logits: np.ndarray,
        offsets: Sequence[Tuple[int, int]],
        mask: Sequence[int],
        text: str,
    ) -> Dict[str, str]:
        pred_ids = np.argmax(slot_logits, axis=-1).tolist()
        spans: List[Tuple[str, str]] = []
        cur_type: Optional[str] = None
        cur_s = -1
        cur_e = -1

        for i, tag_id in enumerate(pred_ids):
            if i >= len(mask) or mask[i] == 0:
                break
            os_, oe_ = offsets[i]
            if os_ == 0 and oe_ == 0:
                continue
            tag = self.bio_tags[tag_id]
            if tag.startswith("B-"):
                if cur_type is not None:
                    val = text[cur_s:cur_e].strip(" ,.;:!?")
                    if val:
                        spans.append((cur_type, val))
                cur_type = tag[2:].lower()
                cur_s, cur_e = os_, oe_
            elif tag.startswith("I-") and cur_type == tag[2:].lower():
                cur_e = oe_
            else:
                if cur_type is not None:
                    val = text[cur_s:cur_e].strip(" ,.;:!?")
                    if val:
                        spans.append((cur_type, val))
                    cur_type = None

        if cur_type is not None:
            val = text[cur_s:cur_e].strip(" ,.;:!?")
            if val:
                spans.append((cur_type, val))

        out: Dict[str, str] = {}
        for stype, val in spans:
            if len(val) < 2:
                continue
            # Keep the most informative (longest) extracted span per slot type
            if stype not in out or len(val) > len(out[stype]):
                out[stype] = val
        return out

    def decide(self, text: str, preset: str = "clinic") -> Dict[str, Any]:
        clean = (text or "").strip()
        p_req = (preset or "clinic").strip().lower()
        if not clean:
            dom = "AUTO" if p_req == "auto" else p_req.upper()
            return {
                "symbolic_code": format_symbolic_code(dom, "NO_SPEECH", "SILENCE", "LOW", "NEUTRAL", {}),
                "preset": p_req,
                "domain": dom,
                "intent": "SILENCE",
                "raw_intent": "SILENCE",
                "intent_confidence": 1.0,
                "action": "NO_SPEECH",
                "risk": "LOW",
                "tone": "NEUTRAL",
                "status": "NO_OP",
                "escalate_human": False,
                "bypass_llm": True,
                "sla_seconds": 0,
                "fallback_triggered": False,
                "slots": {},
                "missing_slots": [],
                "response_text": "",
                "tool_call": {"tool": "none", "ready": False, "priority": "P2", "sla_seconds": 0, "missing_slots": [], "args": {}},
                "input_text": "",
                "timings_ms": {"router_onnx_ms": 0.0, "interpreter_cpu_ms": 0.0, "decision_total_ms": 0.0},
            }

        if _is_pure_phatic(clean):
            t0 = time.perf_counter()
            dom = "AUTO" if p_req == "auto" else p_req.upper()
            dt = (time.perf_counter() - t0) * 1000.0
            return {
                "symbolic_code": format_symbolic_code(dom, "ACKNOWLEDGE_GREETING", "PHATIC_GREETING", "LOW", "WARM", {}),
                "preset": p_req,
                "domain": dom,
                "intent": "PHATIC_GREETING",
                "raw_intent": "PHATIC_GREETING",
                "intent_confidence": 1.0,
                "action": "ACKNOWLEDGE_GREETING",
                "risk": "LOW",
                "tone": "WARM",
                "status": "GREETING",
                "escalate_human": False,
                "bypass_llm": True,
                "sla_seconds": 0,
                "fallback_triggered": False,
                "slots": {},
                "missing_slots": [],
                "response_text": "Dạ em nghe rõ ạ. Anh/chị cần hỗ trợ thông tin gì cứ nói để hệ thống xử lý ngay nhé.",
                "tool_call": {"tool": "none", "ready": False, "priority": "P2", "sla_seconds": 0, "missing_slots": [], "args": {}},
                "input_text": clean,
                "timings_ms": {"router_onnx_ms": 0.0, "interpreter_cpu_ms": round(dt, 3), "decision_total_ms": round(dt, 3)},
            }

        i_logits, r_logits, s_logits, offsets, mask, onnx_ms = self._run_onnx(clean)

        if p_req == "auto" or p_req not in self.preset_intents:
            probs = _softmax(i_logits)
            best_idx = int(np.argmax(probs))
            best_intent = self.intents[best_idx]
            best_conf = float(probs[best_idx])
            resolved_preset = self.intent_to_preset.get(best_intent, "clinic")
        else:
            allowed = self.preset_intents[p_req]
            allowed_idx = [self.intents.index(name) for name in allowed if name in self.intents]
            sub_logits = i_logits[allowed_idx]
            sub_probs = _softmax(sub_logits)
            local_best = int(np.argmax(sub_probs))
            best_intent = self.intents[allowed_idx[local_best]]
            best_conf = float(sub_probs[local_best])
            resolved_preset = p_req

        r_probs = _softmax(r_logits)
        neural_risk = self.risks[int(np.argmax(r_probs))]
        slots = self._decode_slots(s_logits, offsets, mask, clean)

        return self.rules.interpret(
            preset=resolved_preset,
            intent=best_intent,
            intent_confidence=best_conf,
            neural_risk=neural_risk,
            slots=slots,
            text=clean,
            router_onnx_ms=onnx_ms,
        )
