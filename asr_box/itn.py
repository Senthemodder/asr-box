"""Zero-latency (<0.2 ms) deterministic Vietnamese & English Telephony Inverse Text Normalization (ITN).

Converts spoken numbers, VND currency, Vietnamese mobile/hotline digit sequences, dates,
and percentages into CRM-ready formatted text while strictly preserving normal Vietnamese prose
(e.g., 'một trong những', 'không có triệu chứng', 'năm nay' are never corrupted).
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

_VI_DIGITS = {
    "không": 0,
    "linh": 0,
    "lẻ": 0,
    "một": 1,
    "mốt": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "tư": 4,
    "năm": 5,
    "lăm": 5,
    "nhăm": 5,
    "sáu": 6,
    "bảy": 7,
    "bẩy": 7,
    "tám": 8,
    "chín": 9,
}

_VI_PHONE_DIGITS = {
    "không": "0",
    "một": "1",
    "hai": "2",
    "ba": "3",
    "bốn": "4",
    "tư": "4",
    "năm": "5",
    "sáu": "6",
    "bảy": "7",
    "bẩy": "7",
    "tám": "8",
    "chín": "9",
}

_VI_NUM_WORDS = set(_VI_DIGITS.keys()) | {
    "mười",
    "mươi",
    "trăm",
    "nghìn",
    "ngàn",
    "triệu",
    "tỷ",
    "tỉ",
    "rưỡi",
}

_UNIT_FOLLOWERS = {
    "tuổi",
    "giờ",
    "phút",
    "giây",
    "đồng",
    "độ",
    "lít",
    "gam",
    "ký",
    "mét",
    "kg",
    "mg",
    "ml",
    "cm",
    "km",
    "tháng",
    "ngày",
    "tuần",
    "viên",
    "lọ",
    "hộp",
    "tầng",
    "phòng",
}

_CURRENCY_WORDS = {"đồng", "vnđ", "vnd"}
_SCALE_WORDS = {"nghìn", "ngàn", "triệu", "tỷ", "tỉ"}


def _fmt_vi_int(n: int, group_thousands: bool = False) -> str:
    if group_thousands and n >= 1000:
        return f"{n:,}".replace(",", ".")
    return str(n)


def _parse_under_1000(words: List[str]) -> Optional[int]:
    """Parse Vietnamese spoken integer in [0, 999] (supports 'rưỡi' as +50/+5 when appropriate)."""
    if not words:
        return None
    i = 0
    n = len(words)
    total = 0
    saw_hundred = False
    saw_ten = False

    # Hundreds: "<d> trăm"
    if i + 1 < n and words[i] in _VI_DIGITS and words[i + 1] == "trăm":
        d = _VI_DIGITS[words[i]]
        if words[i] in ("linh", "lẻ", "mốt", "lăm", "nhăm"):
            return None
        total += d * 100
        i += 2
        saw_hundred = True
        if i < n and words[i] == "rưỡi":
            total += 50
            i += 1
            return total if i == n else None

    if i == n:
        return total if saw_hundred else None

    # Optional "lẻ"/"linh" after hundreds
    if saw_hundred and words[i] in ("lẻ", "linh"):
        i += 1
        if i < n and words[i] in _VI_DIGITS and words[i] not in ("linh", "lẻ", "mốt"):
            total += _VI_DIGITS[words[i]]
            i += 1
            return total if i == n else None
        return None

    # Tens: "mười [d]" or "<d> mươi [d]"
    if words[i] == "mười":
        total += 10
        i += 1
        saw_ten = True
    elif i + 1 < n and words[i] in _VI_DIGITS and words[i + 1] == "mươi":
        d = _VI_DIGITS[words[i]]
        if d < 2 or words[i] in ("linh", "lẻ", "mốt", "lăm", "nhăm"):
            return None
        total += d * 10
        i += 2
        saw_ten = True
    elif saw_hundred and i < n and words[i] in _VI_DIGITS and words[i] not in ("linh", "lẻ"):
        # Shorthand "hai trăm năm" = 250 or "ba trăm hai" = 320? Keep explicit "hai trăm năm" -> 250 only if no trailing
        d = _VI_DIGITS[words[i]]
        if i + 1 == n:
            total += d * 10
            return total
        return None

    if i == n:
        return total if (saw_hundred or saw_ten) else None

    # Units after tens, or standalone single digit
    if words[i] in _VI_DIGITS:
        if words[i] in ("linh", "lẻ"):
            return None
        if words[i] in ("mốt", "lăm", "nhăm") and not saw_ten:
            return None
        total += _VI_DIGITS[words[i]]
        i += 1
        return total if i == n else None

    return None


def _parse_vi_number(words: List[str]) -> Optional[Tuple[int, bool]]:
    """Parse Vietnamese compound integer up to billions. Returns (value, has_scale_word)."""
    if not words:
        return None
    # Split on descending scales: tỷ/tỉ -> triệu -> nghìn/ngàn
    scales = [(("tỷ", "tỉ"), 1_000_000_000), (("triệu",), 1_000_000), (("nghìn", "ngàn"), 1_000)]

    total = 0
    rem = list(words)
    used_scale = False

    for names, mult in scales:
        pos = -1
        for idx, w in enumerate(rem):
            if w in names:
                pos = idx
                break
        if pos == -1:
            continue
        left = rem[:pos]
        right = rem[pos + 1 :]
        if not left:
            return None
        lv = _parse_under_1000(left)
        if lv is None:
            return None
        total += lv * mult
        used_scale = True
        # Handle "<scale> rưỡi" (e.g., "hai triệu rưỡi" -> 2,500,000)
        if right == ["rưỡi"]:
            total += mult // 2
            rem = []
            break
        # Handle shorthand "<scale> <single_digit>" (e.g., "một triệu hai" -> 1,200,000; "một tỷ hai" -> 1,200,000,000)
        if len(right) == 1 and right[0] in _VI_DIGITS and right[0] not in ("linh", "lẻ", "không", "mốt"):
            total += _VI_DIGITS[right[0]] * (mult // 10)
            rem = []
            break
        rem = right

    if rem:
        if rem == ["rưỡi"]:
            return None
        # Allow "không trăm linh/lẻ X" or standard <1000 tail
        rv = _parse_under_1000(rem)
        if rv is None:
            return None
        total += rv

    return total, used_scale


def _is_phone_digit_run(words: List[str]) -> bool:
    """Detect 4+ consecutive single-digit spoken tokens (mobile numbers, 1900 hotlines, OTP codes)."""
    if len(words) < 4:
        return False
    return all(w in _VI_PHONE_DIGITS for w in words)


def apply_telephony_itn(text: str) -> str:
    """Apply fast, prose-safe Vietnamese telephony Inverse Text Normalization."""
    if not text or not text.strip():
        return text

    # Tokenize keeping punctuation attached separately so we preserve exact spacing
    raw_tokens = text.strip().split()
    tokens: List[Tuple[str, str, str]] = []
    for tok in raw_tokens:
        m = re.match(r"^([^\w]*)(.*?)([^\w]*)$", tok, flags=re.UNICODE)
        if m:
            tokens.append((m.group(1), m.group(2), m.group(3)))
        else:
            tokens.append(("", tok, ""))

    out: List[str] = []
    i = 0
    n = len(tokens)

    while i < n:
        pre, core, post = tokens[i]
        low = core.lower()

        # 1. Phone / Hotline / OTP digit sequence: >= 4 consecutive single-digit words
        if low in _VI_PHONE_DIGITS and not pre and not post:
            j = i
            while j < n and not tokens[j][0] and (tokens[j][1].lower() in _VI_PHONE_DIGITS):
                if tokens[j][2] and j > i:
                    j += 1
                    break
                if tokens[j][2]:
                    break
                j += 1
            run = [tokens[k][1].lower() for k in range(i, j)]
            # Ensure next token isn't a scale/tens word ("một nghìn..." is a number, not phone digits!)
            next_low = tokens[j][1].lower() if j < n else ""
            if _is_phone_digit_run(run) and next_low not in ("mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ"):
                trailing_p = tokens[j - 1][2]
                out.append("".join(_VI_PHONE_DIGITS[w] for w in run) + trailing_p)
                i = j
                continue

        # 2. Compound number / decimal / currency / percentage span
        if low in _VI_NUM_WORDS:
            j = i
            while j < n:
                t_pre, t_core, t_post = tokens[j]
                t_low = t_core.lower()
                if j > i and t_pre:
                    break
                # Break before "năm" when it acts as the noun "year" (e.g. "tháng mười hai năm hai nghìn...", "năm nay")
                if j > i and t_low == "năm":
                    nxt = tokens[j + 1][1].lower() if j + 1 < n else ""
                    prv = tokens[j - 1][1].lower()
                    if nxt in ("nay", "ngoái", "sau", "tới", "trước", "kia", "một", "hai") and prv not in ("mười", "mươi", "lẻ", "linh", "trăm"):
                        break
                if t_low in _VI_NUM_WORDS:
                    j += 1
                    if t_post:
                        break
                else:
                    break

            span_words = [tokens[k][1].lower() for k in range(i, j)]
            next_low = tokens[j][1].lower() if j < n else ""
            next2_low = tokens[j + 1][1].lower() if j + 1 < n else ""
            prev_low = out[-1].lower().strip(".,!?") if out else ""

            # Check decimal: "<num> phẩy <num>"
            if j + 1 < n and next_low == "phẩy" and not tokens[j - 1][2]:
                k = j + 1
                while k < n and tokens[k][1].lower() in _VI_NUM_WORDS and not tokens[k][0]:
                    k += 1
                    if tokens[k - 1][2]:
                        break
                frac_words = [tokens[m][1].lower() for m in range(j + 1, k)]
                p_int = _parse_vi_number(span_words)
                p_frac = _parse_vi_number(frac_words)
                if p_int is not None and p_frac is not None:
                    # Handle trailing "phần trăm"
                    if k + 1 < n and tokens[k][1].lower() == "phần" and tokens[k + 1][1].lower() == "trăm":
                        out.append(f"{pre}{p_int[0]},{p_frac[0]}%{tokens[k + 1][2]}")
                        i = k + 2
                        continue
                    out.append(f"{pre}{p_int[0]},{p_frac[0]}{tokens[k - 1][2]}")
                    i = k
                    continue

            # Guard against standalone prose words ("một", "không", "năm", "hai", "ba", ...)
            is_single = len(span_words) == 1
            allow_single = (
                is_single
                and low not in ("không", "linh", "lẻ", "mốt", "lăm", "nhăm", "mươi", "trăm", "rưỡi", "nghìn", "ngàn", "triệu", "tỷ", "tỉ")
                and (
                    next_low in _UNIT_FOLLOWERS
                    or (next_low == "phần" and next2_low == "trăm")
                    or prev_low in ("ngày", "tháng", "số", "tầng", "phòng", "nhóm", "loại", "độ")
                )
            )
            # Protect "năm nay", "năm ngoái", "năm sau", "năm tới"
            if is_single and low == "năm" and next_low in ("nay", "ngoái", "sau", "tới", "trước", "kia"):
                allow_single = False

            parsed = _parse_vi_number(span_words) if (not is_single or allow_single) else None
            # Reject invalid bare words like "triệu chứng" or "trăm phần trăm" mismatch
            if parsed is not None:
                val, has_scale = parsed
                end_post = tokens[j - 1][2]

                # Percentage: "<num> phần trăm"
                if not end_post and j + 1 < n and next_low == "phần" and next2_low == "trăm":
                    out.append(f"{pre}{_fmt_vi_int(val, has_scale)}%{tokens[j + 1][2]}")
                    i = j + 2
                    continue

                # Currency: "<num> đồng" (or "<num> triệu/nghìn/ngàn đồng")
                if not end_post and j < n and next_low in _CURRENCY_WORDS:
                    out.append(f"{pre}{_fmt_vi_int(val, group_thousands=True)}đ{tokens[j][2]}")
                    i = j + 1
                    continue

                # Keep 4-digit years ungrouped ("1995", "2026") while grouping currency/large counts ("15.500.000", "50.000")
                group_k = has_scale and (val >= 10_000 or (val % 100 == 0 and not (1900 <= val <= 2100)))
                out.append(f"{pre}{_fmt_vi_int(val, group_thousands=group_k)}{end_post}")
                i = j
                continue

        out.append(f"{pre}{core}{post}")
        i += 1

    res = " ".join(out)
    # Compact Vietnamese dates: "ngày 22 tháng 12 năm 2026" -> "ngày 22/12/2026", "ngày 22 tháng 12" -> "ngày 22/12"
    res = re.sub(
        r"\bngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})\b",
        r"ngày \1/\2/\3",
        res,
        flags=re.IGNORECASE,
    )
    res = re.sub(
        r"\bngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\b",
        r"ngày \1/\2",
        res,
        flags=re.IGNORECASE,
    )
    return res
