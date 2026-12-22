"""Plug-and-play YAML policy rulebooks and deterministic (<0.1 ms) CPU interpreter.

Translates compact neural Symbolic Decision Protocol tokens (`DOM | ACT | INT | RISK | TONE | SLOTS`)
into compliance-locked responses, required-slot follow-ups, escalation flags, and structured tool payloads
with zero generative hallucination and hot-reloadable YAML editing.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_RISK_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

_SLOT_DEFAULTS_VI: Dict[str, str] = {
    "patient_age": "chưa rõ tuổi",
    "symptom": "triệu chứng đang theo dõi",
    "condition": "tình trạng sức khỏe",
    "medication": "đơn thuốc hiện tại",
    "date_time": "thời gian gần nhất",
    "amount": "số tiền đang xác minh",
    "account_ref": "tài khoản đang xác thực",
    "channel_bank": "kênh giao dịch/thẻ",
}


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "chưa xác định"


@dataclass
class IntentRule:
    intent: str
    action: str
    risk: str = "LOW"
    tone: str = "NEUTRAL"
    escalate_human: bool = False
    bypass_llm: bool = True
    sla_seconds: int = 120
    tool: str = "crm.log_event"
    required_slots: List[str] = field(default_factory=list)
    response_template: str = ""
    missing_slot_template: str = ""


@dataclass
class PresetRulebook:
    preset: str
    domain_code: str
    display_name: str
    description: str
    min_confidence: float
    fallback: IntentRule
    intents: Dict[str, IntentRule]
    source_path: Path
    mtime: float


def _parse_rule(intent_name: str, raw: Dict[str, Any]) -> IntentRule:
    return IntentRule(
        intent=intent_name,
        action=str(raw.get("action", "LOG_EVENT")),
        risk=str(raw.get("risk", "LOW")).upper(),
        tone=str(raw.get("tone", "NEUTRAL")).upper(),
        escalate_human=bool(raw.get("escalate_human", False)),
        bypass_llm=bool(raw.get("bypass_llm", True)),
        sla_seconds=int(raw.get("sla_seconds", 120)),
        tool=str(raw.get("tool", "crm.log_event")),
        required_slots=[str(s).lower() for s in (raw.get("required_slots") or [])],
        response_template=str(raw.get("response_template", "")),
        missing_slot_template=str(raw.get("missing_slot_template", "")),
    )


def format_symbolic_code(
    domain_code: str,
    action: str,
    intent: str,
    risk: str,
    tone: str,
    slots: Dict[str, str],
) -> str:
    """Format the compact Symbolic Decision Protocol wire string."""
    if slots:
        slot_str = ", ".join(f'{k}="{v}"' for k, v in slots.items())
    else:
        slot_str = ""
    return f"DOM:{domain_code} | ACT:{action} | INT:{intent} | RISK:{risk} | TONE:{tone} | SLOTS:{{{slot_str}}}"


class RulebookRegistry:
    """Loads plug-and-play `*.yaml` rulebooks with transparent mtime hot-reload."""

    def __init__(self, rules_dir: Optional[str | Path] = None):
        if rules_dir is None:
            env_dir = os.environ.get("ASR_BOX_RULES_DIR")
            if env_dir:
                rules_dir = Path(env_dir)
            else:
                rules_dir = Path(__file__).resolve().parent.parent / "rules"
        self.rules_dir = Path(rules_dir)
        self._books: Dict[str, PresetRulebook] = {}
        self.reload()

    def reload(self) -> None:
        if not self.rules_dir.is_dir():
            return
        loaded: Dict[str, PresetRulebook] = {}
        for p in sorted(self.rules_dir.glob("*.yaml")):
            book = self._load_one(p)
            loaded[book.preset] = book
        self._books = loaded

    def _load_one(self, path: Path) -> PresetRulebook:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        preset = str(raw.get("preset") or path.stem).lower()
        fb_raw = raw.get("fallback") or {}
        fallback = _parse_rule(str(fb_raw.get("intent", "HUMAN_REVIEW")), fb_raw)
        intents: Dict[str, IntentRule] = {}
        for iname, iraw in (raw.get("intents") or {}).items():
            intents[str(iname).upper()] = _parse_rule(str(iname).upper(), iraw or {})
        return PresetRulebook(
            preset=preset,
            domain_code=str(raw.get("domain_code", preset.upper())).upper(),
            display_name=str(raw.get("display_name", preset)),
            description=str(raw.get("description", "")),
            min_confidence=float(raw.get("min_confidence", 0.45)),
            fallback=fallback,
            intents=intents,
            source_path=path,
            mtime=path.stat().st_mtime,
        )

    def get(self, preset: str) -> PresetRulebook:
        key = (preset or "clinic").strip().lower()
        if key not in self._books:
            self.reload()
        if key not in self._books:
            raise KeyError(f"Unknown decision preset '{preset}'. Available: {sorted(self._books.keys())}")
        book = self._books[key]
        # Hot-reload if YAML was edited on disk
        if book.source_path.is_file() and book.source_path.stat().st_mtime > book.mtime:
            book = self._load_one(book.source_path)
            self._books[key] = book
        return book

    def list_presets(self) -> List[Dict[str, Any]]:
        self.reload()
        out: List[Dict[str, Any]] = []
        for key, b in sorted(self._books.items()):
            out.append(
                {
                    "preset": key,
                    "domain_code": b.domain_code,
                    "display_name": b.display_name,
                    "description": b.description,
                    "min_confidence": b.min_confidence,
                    "intent_count": len(b.intents),
                    "intents": list(b.intents.keys()),
                    "source_file": b.source_path.name,
                }
            )
        return out

    def interpret(
        self,
        *,
        preset: str,
        intent: str,
        intent_confidence: float,
        neural_risk: str,
        slots: Dict[str, str],
        text: str,
        router_onnx_ms: float = 0.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        book = self.get(preset)
        norm_slots = {k.lower(): v for k, v in slots.items() if v}
        intent_u = intent.upper()

        fallback_triggered = False
        if intent_confidence < book.min_confidence or intent_u not in book.intents:
            rule = book.fallback
            fallback_triggered = True
        else:
            rule = book.intents[intent_u]

        # Safety hard-floor on confident intents; on low-confidence OOS fallback, trust the policy's fallback risk
        r_neural = neural_risk.upper() if neural_risk.upper() in _RISK_ORDER else "LOW"
        r_rule = rule.risk if rule.risk in _RISK_ORDER else "LOW"
        if fallback_triggered:
            effective_risk = r_rule
        else:
            effective_risk = r_neural if _RISK_ORDER[r_neural] >= _RISK_ORDER[r_rule] else r_rule

        missing_slots = [s for s in rule.required_slots if not norm_slots.get(s)]

        # Template context with clean fallback defaults
        fmt_ctx = _SafeFormatDict()
        for k, default_val in _SLOT_DEFAULTS_VI.items():
            val = norm_slots.get(k, "")
            fmt_ctx[k] = val or default_val
            fmt_ctx[f"{k}_or_default"] = val or default_val
        # Short alias convenience (`age_or_default`, `channel_or_default`)
        fmt_ctx["age_or_default"] = norm_slots.get("patient_age") or _SLOT_DEFAULTS_VI["patient_age"]
        fmt_ctx["channel_or_default"] = norm_slots.get("channel_bank") or _SLOT_DEFAULTS_VI["channel_bank"]

        if missing_slots and rule.missing_slot_template:
            status = "NEEDS_SLOT"
            action = f"ASK_{missing_slots[0].upper()}"
            response_text = rule.missing_slot_template.format_map(fmt_ctx)
            tool_ready = False
        else:
            status = "FALLBACK" if fallback_triggered else "EXECUTABLE"
            action = rule.action
            response_text = rule.response_template.format_map(fmt_ctx)
            tool_ready = not fallback_triggered

        priority = "P0" if effective_risk == "CRITICAL" else ("P1" if effective_risk == "HIGH" else "P2")
        symbolic_code = format_symbolic_code(
            domain_code=book.domain_code,
            action=action,
            intent=rule.intent if fallback_triggered else intent_u,
            risk=effective_risk,
            tone=rule.tone,
            slots=norm_slots,
        )
        interp_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "symbolic_code": symbolic_code,
            "preset": book.preset,
            "domain": book.domain_code,
            "intent": rule.intent if fallback_triggered else intent_u,
            "raw_intent": intent_u,
            "intent_confidence": round(float(intent_confidence), 4),
            "action": action,
            "risk": effective_risk,
            "tone": rule.tone,
            "status": status,
            "escalate_human": bool(rule.escalate_human or effective_risk == "CRITICAL"),
            "bypass_llm": bool(rule.bypass_llm),
            "sla_seconds": int(rule.sla_seconds),
            "fallback_triggered": fallback_triggered,
            "slots": norm_slots,
            "missing_slots": missing_slots,
            "response_text": response_text,
            "tool_call": {
                "tool": rule.tool,
                "ready": tool_ready,
                "priority": priority,
                "sla_seconds": int(rule.sla_seconds),
                "missing_slots": missing_slots,
                "args": dict(norm_slots),
            },
            "input_text": text,
            "timings_ms": {
                "router_onnx_ms": round(float(router_onnx_ms), 2),
                "interpreter_cpu_ms": round(interp_ms, 3),
                "decision_total_ms": round(float(router_onnx_ms) + interp_ms, 2),
            },
        }
