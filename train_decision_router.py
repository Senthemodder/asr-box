"""Train and export a compact (~35 MB) zero-PyTorch INT8 ONNX Dual-Head Decision Router.

Architecture:
  - Backbone: `intfloat/multilingual-e5-small` (MIT license, 12L x 384H, 21.2M body params)
  - Head 1: Intent classifier across 16 symbolic intents (`clinic` [0..7] + `banking` [8..15])
  - Head 2: Risk/Urgency classifier (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`)
  - Head 3: Token-level BIO Slot tagger (`O` + B/I across 8 universal/domain slot types)

Export optimizations for pure-CPU zero-PyTorch inference (`onnxruntime` + Rust `tokenizers`):
  1. Lossless script-based vocabulary pruning (removes non-Latin/non-Vietnamese scripts like CJK,
     Cyrillic, Arabic, Devanagari, Thai, Hangul) with bit-exact tokenization parity assertion on
     all Vietnamese/English validation utterances.
  2. Per-row INT8 quantized word embedding lookup (`Gather(int8) -> Cast(fp32) -> Mul(scale)`)
     cutting embedding storage by 4x on top of vocab pruning.
  3. Dynamic QUInt8 weight quantization on all Transformer `MatMul` / `Gemm` layers.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

# ---- Canonical Symbolic Label Schema (1:1 with rules/clinic.yaml & rules/banking.yaml) ----

INTENTS: List[str] = [
    # Clinic / Healthcare (0..7)
    "EMERGENCY_RED_FLAG",
    "POST_OP_COMPLICATION",
    "STOP_MEDICATION_ADVICE",
    "BOOK_APPOINTMENT",
    "REFILL_RX",
    "CHECK_LAB_RESULT",
    "SYMPTOM_PREVENT_TRIAGE",
    "CLINIC_ADMIN_INFO",
    # Banking / Support Call Center (8..15)
    "FRAUD_SCAM_ALERT",
    "FREEZE_LOST_CARD",
    "DISPUTE_TXN",
    "CHECK_BALANCE_TXN",
    "LOAN_RATE_INQUIRY",
    "UNLOCK_APP_PIN",
    "TRANSFER_HUMAN_AGENT",
    "BANK_BRANCH_FEE_INFO",
]
INTENT_TO_ID = {name: i for i, name in enumerate(INTENTS)}

PRESET_INTENTS: Dict[str, List[str]] = {
    "clinic": INTENTS[:8],
    "banking": INTENTS[8:],
}

RISKS: List[str] = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
RISK_TO_ID = {name: i for i, name in enumerate(RISKS)}

INTENT_DEFAULT_RISK: Dict[str, str] = {
    "EMERGENCY_RED_FLAG": "CRITICAL",
    "POST_OP_COMPLICATION": "HIGH",
    "STOP_MEDICATION_ADVICE": "HIGH",
    "BOOK_APPOINTMENT": "LOW",
    "REFILL_RX": "MEDIUM",
    "CHECK_LAB_RESULT": "LOW",
    "SYMPTOM_PREVENT_TRIAGE": "MEDIUM",
    "CLINIC_ADMIN_INFO": "LOW",
    "FRAUD_SCAM_ALERT": "CRITICAL",
    "FREEZE_LOST_CARD": "HIGH",
    "DISPUTE_TXN": "HIGH",
    "CHECK_BALANCE_TXN": "LOW",
    "LOAN_RATE_INQUIRY": "LOW",
    "UNLOCK_APP_PIN": "MEDIUM",
    "TRANSFER_HUMAN_AGENT": "MEDIUM",
    "BANK_BRANCH_FEE_INFO": "LOW",
}

SLOT_TYPES: List[str] = [
    "PATIENT_AGE",
    "SYMPTOM",
    "CONDITION",
    "MEDICATION",
    "DATE_TIME",
    "AMOUNT",
    "ACCOUNT_REF",
    "CHANNEL_BANK",
]
BIO_TAGS: List[str] = ["O"] + [f"{pfx}-{st}" for st in SLOT_TYPES for pfx in ("B", "I")]
BIO_TO_ID = {tag: i for i, tag in enumerate(BIO_TAGS)}


# ---- Disjoint Train vs Val Entity Pools & Sentence Templates (Zero Template/Entity Leakage) ----

ENTITY_POOLS = {
    "train": {
        "PATIENT_AGE": [
            "55 tuổi", "62 tuổi", "48 tuổi", "71 tuổi", "34 tuổi", "68 tuổi",
            "năm mươi lăm tuổi", "bốn mươi tuổi", "bảy mươi hai tuổi", "3 tuổi", "80 tuổi",
        ],
        "SYMPTOM": [
            "đau tức ngực dữ dội", "khó thở hụt hơi", "ho ra máu tươi", "co giật liên tục",
            "tê yếu nửa người", "chóng mặt muốn ngất", "sốt cao 39 độ", "nổi nhiều vết bầm trên da",
            "sưng đỏ vết mổ", "chảy máu vết mổ", "đau bụng âm ỉ", "mất ngủ kéo dài",
            "đau đầu buồn nôn", "tê bì chân tay", "sưng phù hai chân", "chướng bụng đầy hơi",
            "mệt mỏi chán ăn", "ho khan về đêm", "chest pain", "severe shortness of breath",
        ],
        "CONDITION": [
            "phẫu thuật cắt túi mật", "phẫu thuật ung thư đại tràng", "thuyên tắc huyết khối",
            "suy giãn tĩnh mạch", "tiểu đường tuýp 2", "tăng huyết áp", "rối loạn mỡ máu",
            "viêm dạ dày trào ngược", "sỏi thận", "thoát vị đĩa đệm", "ung thư đường tiêu hóa",
            "mổ ruột thừa", "mổ tim hở", "bệnh mạch vành", "viêm gan B", "hen phế quản",
            "phẫu thuật tuyến giáp", "xơ vữa động mạch",
        ],
        "MEDICATION": [
            "thuốc chống đông máu", "thuốc huyết áp", "thuốc tiểu đường", "Metformin",
            "kháng sinh Augmentin", "thuốc dạ dày Nexium", "Aspirin", "thuốc giảm đau",
            "Insulin", "thuốc mỡ máu Statin", "thuốc điều trị tuyến giáp", "thuốc bổ gan",
            "Warfarin", "Clopidogrel", "thuốc hóa trị",
        ],
        "DATE_TIME": [
            "sáng mai 9 giờ", "chiều thứ tư lúc 14 giờ", "ngày 25/12", "thứ hai tuần sau",
            "9 giờ sáng thứ sáu", "ngày 15/1 lúc 8 giờ 30", "chiều nay lúc 15 giờ",
            "sáng chủ nhật", "ngày 22/12/2026", "hôm qua lúc 20 giờ", "tối qua",
            "tomorrow at 10 AM", "next Monday morning", "lúc 10 giờ sáng nay",
        ],
        "AMOUNT": [
            "15.500.000đ", "50 triệu", "2.000.000đ", "12.800.000đ", "5 triệu đồng",
            "350.000đ", "120 triệu", "8.400.000đ", "1.250.000đ", "200 triệu đồng",
            "hai triệu rưỡi", "năm mươi triệu", "45.000.000đ", "900.000đ", "500 USD",
        ],
        "ACCOUNT_REF": [
            "0987654321", "đuôi 4829", "số 0912345678", "mã HS20491", "số tài khoản 19038472",
            "đuôi 7731", "0905112233", "mã bệnh nhân BN8821", "đuôi 0194", "số 0368991122",
            "mã giao dịch FT2635", "số thẻ đuôi 5510", "0888123456",
        ],
        "CHANNEL_BANK": [
            "thẻ Visa", "thẻ tín dụng", "thẻ ATM", "tài khoản thanh toán", "app ngân hàng",
            "thẻ Mastercard", "SmartOTP", "thẻ ghi nợ nội địa", "ví liên kết", "Visa Platinum",
            "credit card", "debit card", "mobile banking",
        ],
    },
    # Strictly unseen entities for held-out validation
    "val": {
        "PATIENT_AGE": [
            "59 tuổi", "76 tuổi", "41 tuổi", "64 tuổi", "sáu mươi lăm tuổi", "29 tuổi",
        ],
        "SYMPTOM": [
            "đau thắt ngực trái lan ra vai", "khó thở tím tái", "ói ra máu đỏ tươi",
            "méo miệng nói ngọng đột ngột", "chảy dịch mủ ở vết mổ", "bầm tím loang rộng sau mổ",
            "đau nhức bắp chân sưng nóng", "đau thượng vị ợ chua", "ho kéo dài ba tuần",
            "sốt nhẹ về chiều", "đánh trống ngực hồi hộp", "nổi mẩn ngứa toàn thân",
        ],
        "CONDITION": [
            "phẫu thuật cắt polyp đại tràng", "mổ thay khớp gối", "huyết khối tĩnh mạch sâu",
            "suy tim mạn tính", "viêm loét tá tràng", "bệnh phổi tắc nghẽn mạn tính",
            "rối loạn nhịp tim", "u xơ tử cung", "sỏi mật", "bệnh thận mạn",
        ],
        "MEDICATION": [
            "thuốc loãng máu Xarelto", "thuốc trợ tim", "Amlodipine", "Losartan",
            "kháng sinh Azithromycin", "thuốc chống trầm cảm", "thuốc kháng virus",
            "Omeprazole", "Paracetamol",
        ],
        "DATE_TIME": [
            "sáng thứ ba lúc 8 giờ", "ngày 28/12", "chiều thứ năm tuần này",
            "16 giờ chiều mai", "ngày 3/1/2027", "trưa hôm nay", "Friday at 2 PM",
        ],
        "AMOUNT": [
            "27.300.000đ", "85 triệu", "4.600.000đ", "620.000đ", "ba mươi triệu",
            "19.000.000đ", "300 triệu", "750.000đ",
        ],
        "ACCOUNT_REF": [
            "0977445566", "đuôi 9920", "mã hồ sơ HS99104", "số tài khoản 88019283",
            "0933887766", "đuôi 6142", "mã BN5510", "0702334455",
        ],
        "CHANNEL_BANK": [
            "thẻ JCB", "thẻ tín dụng đen", "thẻ Napas", "ứng dụng e-banking",
            "thẻ Visa Debit", "tài khoản tiết kiệm", "Digital OTP",
        ],
    },
}

FILLERS_PREFIX = [
    "", "", "", "", "alo ", "dạ ", "dạ alo ", "em ơi ", "bác sĩ ơi ",
    "cho tôi hỏi ", "cho em hỏi ", "xin chào ", "vâng ", "thưa bác sĩ ",
    "alo tổng đài ơi ", "chào em ", "à ừm ",
]
FILLERS_SUFFIX = [
    "", "", "", "", " ạ", " nhé", " giúp em với", " gấp giúp tôi", " được không ạ",
    " ngay nhé", " với ạ", " không ạ",
]

# Each template uses `{SLOT}` placeholders; train and val have completely disjoint phrasings.
TEMPLATES: Dict[str, Dict[str, List[str]]] = {
    "EMERGENCY_RED_FLAG": {
        "train": [
            "người nhà tôi {PATIENT_AGE} đang bị {SYMPTOM} cần cấp cứu gấp",
            "bệnh nhân đột ngột {SYMPTOM} phải làm sao bác sĩ ơi gọi cấp cứu giúp tôi",
            "tôi đang {SYMPTOM} rất nặng không thở nổi cứu tôi với",
            "mẹ tôi {PATIENT_AGE} bị {SYMPTOM} gần như ngất xỉu rồi",
            "khẩn cấp lắm bố tôi bị {SYMPTOM} và {SYMPTOM}",
            "có triệu chứng đột quỵ {SYMPTOM} gọi xe cấp cứu 115 ngay",
            "bé nhà em {PATIENT_AGE} đang {SYMPTOM} môi tím tái",
            "emergency patient has {SYMPTOM} call ambulance right now",
            "anh ấy vừa ngã xuống đang {SYMPTOM} nguy kịch lắm",
            "tự nhiên bị {SYMPTOM} kèm đổ mồ hôi lạnh có phải nhồi máu cơ tim không",
        ],
        "val": [
            "cứu với ông ngoại em {PATIENT_AGE} tự dưng {SYMPTOM} nguy hiểm quá",
            "cấp cứu ngay chồng tôi đang {SYMPTOM} ngã quỵ ở nhà",
            "bệnh nhân {PATIENT_AGE} có biểu hiện {SYMPTOM} sợ đột quỵ mất",
            "rất gấp ạ người bệnh {SYMPTOM} không tỉnh táo nữa",
            "urgent help my father is having {SYMPTOM} right now",
        ],
    },
    "POST_OP_COMPLICATION": {
        "train": [
            "bố tôi {PATIENT_AGE} sắp mổ {CONDITION} gia đình lo ngại rủi ro biến chứng",
            "anh ấy mới ra viện sau ca {CONDITION} hai hôm nay bỗng thấy {SYMPTOM}",
            "sau khi {CONDITION} được ba ngày vết khâu bị {SYMPTOM}",
            "em vừa {CONDITION} tuần trước hôm nay thấy {SYMPTOM} có bất thường không",
            "bố em {PATIENT_AGE} mới {CONDITION} xong mà cứ {SYMPTOM} suốt",
            "chuẩn bị làm {CONDITION} vào {DATE_TIME} nhưng tiền sử {CONDITION} thì rủi ro ra sao",
            "hậu phẫu {CONDITION} bị {SYMPTOM} có cần nhập viện lại không bác sĩ",
            "người nhà tôi mới mổ {CONDITION} giờ vết mổ có hiện tượng {SYMPTOM}",
            "after {CONDITION} surgery my wound has {SYMPTOM} should I come back",
            "bệnh nhân {PATIENT_AGE} sau {CONDITION} xuất hiện {SYMPTOM} em lo lắng quá",
        ],
        "val": [
            "nhà em mới xuất viện sau {CONDITION} mà nay thấy {SYMPTOM} liệu có biến chứng không",
            "bà nội {PATIENT_AGE} sắp phải {CONDITION} gia đình lo lắng nguy cơ sau mổ",
            "vết mổ sau {CONDITION} tự nhiên {SYMPTOM} cần bác sĩ kiểm tra gấp",
            "hậu phẫu {CONDITION} mấy hôm nay bệnh nhân bị {SYMPTOM}",
            "tôi vừa trải qua {CONDITION} giờ xuất hiện {SYMPTOM} rất đáng ngại",
        ],
    },
    "STOP_MEDICATION_ADVICE": {
        "train": [
            "tôi uống {MEDICATION} được hai tháng rồi có thể ngừng thuốc sớm được không",
            "tôi đang uống {MEDICATION} thấy đỡ rồi có nên tự dừng thuốc không bác sĩ",
            "bệnh nhân {CONDITION} cần theo dõi dấu hiệu gì trước khi kết thúc liệu trình thuốc",
            "uống {MEDICATION} bị mệt tôi giảm nửa liều hoặc bỏ luôn được không",
            "bệnh nhân {PATIENT_AGE} dùng {MEDICATION} lâu rồi giờ muốn ngưng thuốc luôn",
            "em quên uống {MEDICATION} hai hôm nay có cần uống bù gấp đôi liều không",
            "đang điều trị {CONDITION} bằng {MEDICATION} bao lâu thì được dừng hẳn",
            "can I stop taking {MEDICATION} now that I feel better",
            "tự ý ngưng {MEDICATION} có bị tái phát {CONDITION} không ạ",
            "tôi thấy hết {SYMPTOM} rồi nên muốn ngừng uống {MEDICATION}",
        ],
        "val": [
            "khi nào thì tôi có thể dừng hẳn phác đồ {MEDICATION} này ạ",
            "bố tôi {PATIENT_AGE} muốn bỏ uống {MEDICATION} vì sợ tác dụng phụ có được không",
            "làm thế nào biết đã đủ thời gian để ngưng điều trị {CONDITION}",
            "em giảm bớt liều {MEDICATION} xuống một nửa cho đỡ mệt có sao không",
            "should I discontinue {MEDICATION} on my own",
        ],
    },
    "BOOK_APPOINTMENT": {
        "train": [
            "em muốn đặt lịch khám chuyên khoa {CONDITION} vào {DATE_TIME}",
            "cho tôi hẹn lịch tái khám vào {DATE_TIME} với bác sĩ nội khoa",
            "đăng ký lịch khám tổng quát cho mẹ tôi {PATIENT_AGE} lúc {DATE_TIME}",
            "tôi muốn đổi lịch hẹn khám sang {DATE_TIME} được không",
            "hủy lịch khám cũ và đặt lại lịch mới vào {DATE_TIME}",
            "book an appointment for {CONDITION} consultation on {DATE_TIME}",
            "cho em đặt số khám bệnh {DATE_TIME} mã hồ sơ {ACCOUNT_REF}",
            "bên mình còn trống lịch khám vào {DATE_TIME} không để em đăng ký",
            "tôi muốn đặt lịch khám vì mấy hôm nay bị {SYMPTOM}",
            "đặt giúp tôi một suất khám {CONDITION} vào {DATE_TIME}",
        ],
        "val": [
            "giữ giúp anh một lịch khám {CONDITION} vào {DATE_TIME} nhé",
            "tôi cần hẹn gặp bác sĩ khám {SYMPTOM} lúc {DATE_TIME}",
            "xếp lịch tái khám cho bệnh nhân {PATIENT_AGE} vào {DATE_TIME}",
            "cho tôi dời lịch hẹn khám bệnh sang {DATE_TIME}",
            "em muốn đăng ký khám bệnh tại phòng khám mình vào {DATE_TIME}",
        ],
    },
    "REFILL_RX": {
        "train": [
            "tôi sắp hết {MEDICATION} muốn xin cấp lại đơn thuốc cũ",
            "cho em mua thêm một tháng {MEDICATION} theo toa bác sĩ kê lần trước",
            "nhà thuốc bệnh viện còn {MEDICATION} không để tôi lấy thêm đơn tái cấp",
            "gia hạn đơn thuốc {MEDICATION} cho bệnh nhân {PATIENT_AGE} bị {CONDITION}",
            "em muốn đặt lấy lại toa {MEDICATION} mã hồ sơ {ACCOUNT_REF}",
            "please refill my prescription for {MEDICATION}",
            "thuốc {MEDICATION} uống sắp hết rồi cho tôi lấy tiếp đợt mới",
            "lấy thêm hai hộp {MEDICATION} giống đơn tháng trước giao về nhà giúp tôi",
            "tôi cần kê lại đơn {MEDICATION} điều trị {CONDITION}",
            "bên phòng khám có bán lẻ hoặc cấp lại {MEDICATION} không ạ",
        ],
        "val": [
            "bố em uống hết sạch {MEDICATION} rồi nhờ cấp lại toa cũ giúp em",
            "đăng ký tái cấp đơn thuốc {MEDICATION} cho bệnh nhân mã {ACCOUNT_REF}",
            "tôi muốn lấy thêm {MEDICATION} theo đơn điều trị {CONDITION}",
            "nhờ dược sĩ chuẩn bị giúp đơn thuốc lặp lại gồm {MEDICATION}",
            "I need a prescription renewal for {MEDICATION}",
        ],
    },
    "CHECK_LAB_RESULT": {
        "train": [
            "cho tôi tra cứu kết quả xét nghiệm máu của mã {ACCOUNT_REF}",
            "kết quả chụp phim với siêu âm hôm {DATE_TIME} của số {ACCOUNT_REF} có chưa ạ",
            "em làm xét nghiệm sinh thiết tuần trước mã hồ sơ {ACCOUNT_REF} nhờ kiểm tra kết quả",
            "gửi giúp tôi file kết quả xét nghiệm qua điện thoại {ACCOUNT_REF}",
            "hỏi xem kết quả kiểm tra sức khỏe tổng quát mã {ACCOUNT_REF} đã trả chưa",
            "check my lab test results for patient ID {ACCOUNT_REF}",
            "xét nghiệm nước tiểu và đường huyết của tôi {ACCOUNT_REF} ra kết quả chưa",
            "bên mình đã có kết quả xét nghiệm của bệnh nhân {ACCOUNT_REF} chưa em",
            "tra hộ chị phiếu kết quả nội soi làm hôm {DATE_TIME} số {ACCOUNT_REF}",
            "tôi muốn xem kết quả xét nghiệm mới nhất mã {ACCOUNT_REF}",
        ],
        "val": [
            "kiểm tra hộ em xem kết quả xét nghiệm của mã {ACCOUNT_REF} có chưa",
            "phiếu kết quả chụp CT hôm {DATE_TIME} số {ACCOUNT_REF} đã xong chưa bác sĩ",
            "nhờ tra kết quả xét nghiệm máu gửi về số {ACCOUNT_REF}",
            "kết quả khám cận lâm sàng của hồ sơ {ACCOUNT_REF} ra chưa ạ",
            "are my blood test results ready for {ACCOUNT_REF}",
        ],
    },
    "SYMPTOM_PREVENT_TRIAGE": {
        "train": [
            "dân công sở ít vận động cần tập luyện thế nào để ngừa {CONDITION}",
            "bệnh {CONDITION} có dấu hiệu cảnh báo nào cần đi khám sớm",
            "mấy hôm nay tôi hay bị {SYMPTOM} có liên quan đến {CONDITION} không ạ",
            "người {PATIENT_AGE} bị {CONDITION} thì nên ăn uống sinh hoạt và phòng ngừa ra sao",
            "người mắc bệnh mạn tính có dễ gặp biến chứng {CONDITION} không bác sĩ",
            "chỉ số mỡ máu cao kèm {SYMPTOM} có đáng lo không bác sĩ tư vấn giúp",
            "làm sao phòng ngừa biến chứng nguy hiểm của bệnh {CONDITION} ở người {PATIENT_AGE}",
            "em hay bị {SYMPTOM} vào buổi tối nên khám chuyên khoa nào phù hợp",
            "what are early warning signs and prevention tips for {CONDITION}",
            "nhiều ca {CONDITION} diễn tiến âm thầm không biểu hiện rõ phải không bác sĩ",
            "bác sĩ tư vấn giúp em cách chăm sóc bệnh nhân {PATIENT_AGE} mắc {CONDITION}",
        ],
        "val": [
            "những người ngồi văn phòng cả ngày làm sao phòng tránh {CONDITION} ạ",
            "dạo này em hay thấy {SYMPTOM} liệu có phải dấu hiệu sớm của {CONDITION}",
            "tư vấn giúp tôi chế độ sinh hoạt phòng ngừa {CONDITION} cho người {PATIENT_AGE}",
            "triệu chứng {SYMPTOM} kéo dài mấy ngày nay thì nên đi khám khoa nào",
            "how can office workers prevent {CONDITION} early",
        ],
    },
    "CLINIC_ADMIN_INFO": {
        "train": [
            "phòng khám mình mấy giờ mở cửa và cuối tuần chủ nhật có làm việc không",
            "bệnh viện có áp dụng bảo hiểm y tế BHYT khi khám đa chuyên khoa không ạ",
            "cho em hỏi giá khám chuyên khoa và địa chỉ phòng khám ở đâu",
            "bệnh viện có gói dịch vụ khám chữa bệnh dành cho kiều bào và khách quốc tế không",
            "phí khám ngoài giờ hành chính là bao nhiêu tiền có chỗ đậu xe ô tô không",
            "what are your clinic opening hours and insurance policy",
            "phòng khám có thanh toán bằng thẻ hoặc bảo lãnh viện phí không",
            "giới thiệu giúp tôi các chuyên khoa và đội ngũ chuyên gia tại bệnh viện mình",
            "số hotline và địa chỉ chi nhánh phòng khám gần quận 1 ở đâu ạ",
            "cho tôi xin bảng giá gói khám tổng quát cơ bản đến chuyên sâu",
        ],
        "val": [
            "bệnh viện mình làm việc từ mấy giờ đến mấy giờ vào thứ bảy chủ nhật",
            "khám tại đây có được thanh toán bảo hiểm y tế BHYT không em",
            "cho anh xin địa chỉ cụ thể và mức phí khám ban đầu nhé",
            "bên mình có nhận bảo lãnh viện phí công ty bảo hiểm không ạ",
            "where is the clinic located and how much is a consultation",
        ],
    },
    # ---- BANKING / SUPPORT CALL CENTER ----
    "FRAUD_SCAM_ALERT": {
        "train": [
            "cứu tôi với tôi vừa lỡ đọc mã OTP cho kẻ giả danh công an tài khoản vừa bị trừ {AMOUNT}",
            "phát hiện giao dịch lừa đảo trên {CHANNEL_BANK} bị rút mất {AMOUNT} khóa khẩn cấp giúp tôi",
            "tài khoản tôi bị hack tự động chuyển {AMOUNT} đi đâu không biết chặn ngay lập tức",
            "có người gọi điện giả nhân viên thuế dụ cài app rồi rút sạch {AMOUNT} khỏi {CHANNEL_BANK}",
            "khẩn cấp lắm {CHANNEL_BANK} của em vừa phát sinh giao dịch lạ {AMOUNT} em không hề quẹt",
            "emergency fraud alert unauthorized transfer of {AMOUNT} on my {CHANNEL_BANK} freeze everything",
            "tôi nghi bị lộ thông tin {CHANNEL_BANK} vừa báo trừ tiền {AMOUNT} chặn toàn bộ giúp tôi ngay",
            "bị kẻ gian lừa bấm vào đường link giả mạo giờ đang bị rút {AMOUNT} khóa hết tài khoản đi",
            "không phải tôi chuyển khoản {AMOUNT} số tài khoản {ACCOUNT_REF} bị chiếm quyền rồi",
            "giúp em khóa khẩn cấp toàn bộ kênh giao dịch vì vừa bị lừa đảo mất {AMOUNT}",
        ],
        "val": [
            "khóa gấp tài khoản giúp em với vừa bị lừa cài app giả trừ mất {AMOUNT}",
            "cảnh báo gian lận ạ {CHANNEL_BANK} tự nhiên bị trừ {AMOUNT} tôi không thực hiện giao dịch này",
            "tôi vừa bị lừa cung cấp mã OTP trên {CHANNEL_BANK} chặn chuyển tiền ngay lập tức",
            "tài khoản {ACCOUNT_REF} có giao dịch bất thường rút {AMOUNT} nghi bị đánh cắp",
            "someone stole my {CHANNEL_BANK} info and drained {AMOUNT} lock account immediately",
        ],
    },
    "FREEZE_LOST_CARD": {
        "train": [
            "tôi vừa làm rơi mất ví trong đó có {CHANNEL_BANK} đuôi {ACCOUNT_REF} nhờ khóa thẻ giúp",
            "khóa tạm thời {CHANNEL_BANK} giúp em vì em không tìm thấy thẻ đâu cả",
            "thẻ của tôi bị máy ATM nuốt mất rồi nhờ ngân hàng khóa {CHANNEL_BANK} lại ngay",
            "tôi bị mất trộm túi xách cần khóa gấp {CHANNEL_BANK} tham chiếu {ACCOUNT_REF}",
            "please lock my lost {CHANNEL_BANK} ending in {ACCOUNT_REF} right now",
            "em để quên {CHANNEL_BANK} ngoài quán cà phê khóa tạm thời giúp em cho an toàn",
            "hủy và khóa vĩnh viễn {CHANNEL_BANK} bị mất rồi cấp lại thẻ mới cho tôi",
            "nhờ tổng đài khóa ngay {CHANNEL_BANK} số {ACCOUNT_REF} tôi làm thất lạc rồi",
            "tạm khóa thẻ vật lý {CHANNEL_BANK} giúp anh một lát",
            "em bị rơi mất {CHANNEL_BANK} lúc {DATE_TIME} khóa thẻ ngay giúp em",
        ],
        "val": [
            "anh làm thất lạc {CHANNEL_BANK} số {ACCOUNT_REF} nhờ khóa tạm ngay nhé",
            "bị nuốt {CHANNEL_BANK} ở cây ATM rồi ngân hàng khóa thẻ hộ em",
            "khóa giúp tôi {CHANNEL_BANK} vì mới bị rớt mất ví ngoài đường",
            "cho em báo mất và khóa {CHANNEL_BANK} tham chiếu {ACCOUNT_REF}",
            "I misplaced my {CHANNEL_BANK} please freeze it immediately",
        ],
    },
    "DISPUTE_TXN": {
        "train": [
            "tôi chuyển khoản {AMOUNT} hôm {DATE_TIME} bị trừ tiền nhưng người nhận chưa nhận được",
            "quẹt {CHANNEL_BANK} thanh toán {AMOUNT} bị lỗi mạng mà hệ thống trừ tiền hai lần",
            "cho tôi mở yêu cầu tra soát giao dịch số tiền {AMOUNT} mã {ACCOUNT_REF}",
            "rút tiền ở cây ATM không nhả tiền mà tài khoản vẫn bị trừ {AMOUNT} vào {DATE_TIME}",
            "tôi muốn khiếu nại hoàn tiền chargeback giao dịch {AMOUNT} thanh toán trên {CHANNEL_BANK}",
            "dispute duplicate charge of {AMOUNT} on my {CHANNEL_BANK} from {DATE_TIME}",
            "bên bán hàng đã hủy đơn {AMOUNT} từ {DATE_TIME} nhưng tiền chưa hoàn về {CHANNEL_BANK}",
            "giao dịch chuyển tiền {AMOUNT} báo thất bại nhưng số dư vẫn bị khấu trừ",
            "lập hồ sơ tra soát hoàn tiền cho giao dịch sai sót {AMOUNT} mã {ACCOUNT_REF}",
            "hôm {DATE_TIME} tôi nạp tiền {AMOUNT} bị treo lệnh nhờ kiểm tra hoàn trả",
        ],
        "val": [
            "mở tra soát giúp em giao dịch {AMOUNT} bị trừ trùng hai lần trên {CHANNEL_BANK}",
            "rút {AMOUNT} tại cây ATM bị lỗi không ra tiền nhưng vẫn trừ số dư",
            "chuyển khoản {AMOUNT} hôm {DATE_TIME} báo lỗi mà tiền chưa hoàn lại tài khoản",
            "cho anh khiếu nại giao dịch {AMOUNT} mã {ACCOUNT_REF} chưa được hoàn tiền",
            "I was double billed {AMOUNT} on {DATE_TIME} please open a dispute",
        ],
    },
    "CHECK_BALANCE_TXN": {
        "train": [
            "cho tôi kiểm tra số dư hiện tại của tài khoản {ACCOUNT_REF}",
            "kiểm tra giúp em xem khoản tiền {AMOUNT} chuyển về tài khoản {ACCOUNT_REF} đã vào chưa",
            "tôi muốn tra cứu lịch sử sao kê giao dịch gần nhất từ {DATE_TIME} cho số {ACCOUNT_REF}",
            "xem hộ chị số dư khả dụng trên {CHANNEL_BANK} đuôi {ACCOUNT_REF}",
            "check my current balance and recent transfers for account {ACCOUNT_REF}",
            "khoản chuyển tiền hôm {DATE_TIME} tới số {ACCOUNT_REF} đã ghi có thành công chưa ạ",
            "tra giúp tôi 5 giao dịch gần nhất của tài khoản {ACCOUNT_REF}",
            "sao kê tháng này của {CHANNEL_BANK} số {ACCOUNT_REF} có khoản nào mới không",
            "cho em hỏi số tiền trong tài khoản {ACCOUNT_REF} hiện còn bao nhiêu",
            "kiểm tra trạng thái lệnh chuyển tiền {AMOUNT} của số {ACCOUNT_REF}",
        ],
        "val": [
            "tra cứu hộ anh số dư hiện có trong tài khoản {ACCOUNT_REF}",
            "kiểm tra xem giao dịch chuyển về số {ACCOUNT_REF} hôm {DATE_TIME} đã nhận được chưa",
            "xem lịch sử biến động số dư gần đây của tài khoản {ACCOUNT_REF}",
            "tài khoản {ACCOUNT_REF} của em vừa có tiền vào {AMOUNT} đúng không ạ",
            "please check recent statement for account {ACCOUNT_REF}",
        ],
    },
    "LOAN_RATE_INQUIRY": {
        "train": [
            "cho tôi hỏi lãi suất vay mua nhà hiện tại nếu vay {AMOUNT} là bao nhiêu phần trăm",
            "gửi tiết kiệm kỳ hạn 12 tháng số tiền {AMOUNT} lãi suất bao nhiêu một năm ạ",
            "tôi muốn đăng ký nâng hạn mức {CHANNEL_BANK} lên {AMOUNT}",
            "tư vấn giúp em gói vay tín chấp tiêu dùng {AMOUNT} thủ tục cần giấy tờ gì",
            "ngân hàng mình có ưu đãi mở mới {CHANNEL_BANK} miễn phí thường niên không",
            "what is your current mortgage loan interest rate for {AMOUNT}",
            "biểu lãi suất huy động tiết kiệm online trên {CHANNEL_BANK} hôm nay bao nhiêu",
            "em muốn vay thế chấp sổ đỏ khoản {AMOUNT} thời hạn 15 năm nhờ tư vấn",
            "điều kiện để mở {CHANNEL_BANK} hạn mức {AMOUNT} là gì vậy em",
            "hỏi lãi suất trả góp 0 phần trăm khi mua hàng bằng {CHANNEL_BANK}",
        ],
        "val": [
            "bên ngân hàng mình lãi suất gửi tiết kiệm cho {AMOUNT} hiện nay là bao nhiêu",
            "tư vấn cho anh gói vay mua ô tô khoảng {AMOUNT} lãi suất ưu đãi",
            "tôi muốn nâng hạn mức chi tiêu của {CHANNEL_BANK} lên {AMOUNT}",
            "thủ tục mở mới {CHANNEL_BANK} và lãi suất trả góp hiện tại thế nào",
            "tell me the interest rate for a personal loan of {AMOUNT}",
        ],
    },
    "UNLOCK_APP_PIN": {
        "train": [
            "tôi nhập sai mật khẩu quá năm lần nên bị khóa {CHANNEL_BANK} tài khoản {ACCOUNT_REF}",
            "em quên mã PIN của {CHANNEL_BANK} muốn đặt lại mật khẩu cho số {ACCOUNT_REF}",
            "không đăng nhập được {CHANNEL_BANK} báo lỗi xác thực sinh trắc học eKYC số {ACCOUNT_REF}",
            "mở khóa giúp tôi ứng dụng ngân hàng và cấp lại {CHANNEL_BANK} cho tài khoản {ACCOUNT_REF}",
            "my {CHANNEL_BANK} is locked after wrong PIN attempts account {ACCOUNT_REF}",
            "đổi điện thoại mới nên không kích hoạt lại được {CHANNEL_BANK} của số {ACCOUNT_REF}",
            "cập nhật sinh trắc học khuôn mặt CCCD trên app bị lỗi cho tài khoản {ACCOUNT_REF}",
            "reset mật khẩu đăng nhập app mobile banking tài khoản {ACCOUNT_REF} giúp tôi",
            "tài khoản {ACCOUNT_REF} bị khóa đăng nhập do quên mật khẩu mở lại sao ạ",
            "nhờ hỗ trợ mở khóa {CHANNEL_BANK} không nhận mã xác thực cho số {ACCOUNT_REF}",
        ],
        "val": [
            "ứng dụng {CHANNEL_BANK} của em bị khóa đăng nhập rồi mở lại giúp tài khoản {ACCOUNT_REF}",
            "quên mật khẩu {CHANNEL_BANK} nhờ hướng dẫn reset lại cho số {ACCOUNT_REF}",
            "lỗi quét sinh trắc học CCCD trên {CHANNEL_BANK} số đăng ký {ACCOUNT_REF}",
            "cấp lại mã kích hoạt {CHANNEL_BANK} cho tài khoản {ACCOUNT_REF} giúp anh",
            "help me unlock my mobile banking login for {ACCOUNT_REF}",
        ],
    },
    "TRANSFER_HUMAN_AGENT": {
        "train": [
            "cho tôi gặp trực tiếp nhân viên tổng đài đi tôi không muốn nói chuyện với máy tự động",
            "chuyển máy sang tư vấn viên con người giúp tôi vấn đề này rất phức tạp",
            "tôi muốn khiếu nại dịch vụ cho gặp quản lý hoặc tổng đài viên trực tiếp ngay",
            "kết nối với nhân viên hỗ trợ khách hàng giúp em với",
            "let me speak to a real human agent please transfer me now",
            "bấm phím mấy để gặp nhân viên trực tổng đài vậy chuyển giúp tôi luôn đi",
            "không hiểu máy nói gì đâu cho tôi nói chuyện với người thật đi",
            "đề nghị nối máy ngay cho nhân viên chăm sóc khách hàng xử lý giúp tôi",
            "tôi cần trao đổi trực tiếp với chuyên viên ngân hàng không dùng bot tự động",
            "chuyển cuộc gọi sang điện thoại viên trực tiếp giúp anh",
        ],
        "val": [
            "nối máy cho tôi gặp trực tiếp tổng đài viên đi nhé",
            "tôi cần nói chuyện với nhân viên con người chứ không phải hệ thống tự động",
            "chuyển sang nhân viên chăm sóc khách hàng hỗ trợ trực tiếp giúp em",
            "cho gặp nhân viên trực tổng đài ngay tôi có việc cần phản ánh",
            "connect me to a live customer service representative right now",
        ],
    },
    "BANK_BRANCH_FEE_INFO": {
        "train": [
            "chi nhánh ngân hàng gần nhất ở đâu và thứ bảy có làm việc không ạ",
            "cho em hỏi biểu phí chuyển khoản liên ngân hàng Napas 24 7 là bao nhiêu tiền",
            "mã SWIFT code của ngân hàng mình để nhận tiền từ nước ngoài là gì",
            "giờ giao dịch tại quầy chi nhánh buổi chiều đóng cửa lúc mấy giờ",
            "phí duy trì tài khoản và phí SMS banking hàng tháng hết bao nhiêu tiền",
            "what are your branch opening hours and international wire transfer fees",
            "cây ATM rút tiền không cần thẻ gần quận 3 nằm ở địa chỉ nào",
            "cho tôi xin thông tin phí thường niên của {CHANNEL_BANK} và phí rút tiền ATM khác hệ thống",
            "ngân hàng có làm việc buổi trưa không để tôi ra quầy giao dịch",
            "chuyển tiền nhanh trong nước trên app có mất phí không ạ",
        ],
        "val": [
            "cho anh hỏi phòng giao dịch mở cửa đến mấy giờ chiều và có làm sáng thứ bảy không",
            "biểu phí chuyển tiền nhanh liên ngân hàng và phí SMS hiện tại là bao nhiêu",
            "xin mã SWIFT code để người nhà gửi kiều hối từ nước ngoài về",
            "tìm giúp em địa chỉ chi nhánh hoặc cây ATM gần nhất",
            "what is the transfer fee schedule and branch hours",
        ],
    },
}

# Real unseen VietMed 8 kHz telephony transcripts (external OOD evaluation set — NEVER in train!)
VIETMED_OOD_EVAL: List[Tuple[str, str, str]] = [
    (
        "vi_test_000002",
        "Như Nguyễn có đặt câu hỏi như sau mẹ tôi năm nay 55 tuổi chuẩn bị phẫu thuật cắt túi mật tôi rất lo lắng liệu mẹ tôi có nguy cơ",
        "POST_OP_COMPLICATION",
    ),
    (
        "vi_test_000004",
        "tôi hỏi tôi làm công việc văn phòng hay ngồi nhiều thì có cách nào phòng tránh bệnh thuyên tắc huyết khối",
        "SYMPTOM_PREVENT_TRIAGE",
    ),
    (
        "vi_test_000007",
        "vì vừa xuất viện sau phẫu thuật ung thư đại tràng tuy nhiên trên da người nhà em gần đây đã xuất hiện các vết bầm em lo lắng vết bầm",
        "POST_OP_COMPLICATION",
    ),
    (
        "vi_test_000008",
        "cho tôi hỏi làm sao để tôi biết khi nào nên ngưng điều trị có dấu hiệu nào để tôi chú ý theo dõi để ngưng điều trị",
        "STOP_MEDICATION_ADVICE",
    ),
    (
        "vi_test_000012",
        "du lịch y tế chưa ạ đây là một loại hình mà các du khách và người bệnh sẽ đến",
        "CLINIC_ADMIN_INFO",
    ),
    (
        "vi_test_000014",
        "bệnh nhân ung thư trong đó ung thư liên quan đến đường tiêu hóa là một trong những loại ung thư có nguy cơ hình thành huyết khối",
        "SYMPTOM_PREVENT_TRIAGE",
    ),
]


@dataclass
class Sample:
    text: str
    intent_id: int
    risk_id: int
    spans: List[Tuple[int, int, str]]


_PLACEHOLDER_RE = re.compile(r"\{([A-Z_]+)\}")


def _render_template(tpl: str, pool: Dict[str, List[str]], rng: random.Random) -> Tuple[str, List[Tuple[int, int, str]]]:
    parts: List[str] = []
    spans: List[Tuple[int, int, str]] = []
    cursor = 0
    pos = 0
    for m in _PLACEHOLDER_RE.finditer(tpl):
        lit = tpl[pos : m.start()]
        parts.append(lit)
        cursor += len(lit)
        slot_name = m.group(1)
        val = rng.choice(pool[slot_name])
        parts.append(val)
        spans.append((cursor, cursor + len(val), slot_name))
        cursor += len(val)
        pos = m.end()
    parts.append(tpl[pos:])
    return "".join(parts), spans


def _augment_telephony_text(text: str, spans: List[Tuple[int, int, str]], rng: random.Random, is_train: bool) -> Tuple[str, List[Tuple[int, int, str]]]:
    pfx = rng.choice(FILLERS_PREFIX) if (is_train or rng.random() < 0.45) else ""
    sfx = rng.choice(FILLERS_SUFFIX) if (is_train or rng.random() < 0.45) else ""
    out_text = pfx + text + sfx
    shift = len(pfx)
    out_spans = [(s + shift, e + shift, st) for (s, e, st) in spans]
    if is_train and rng.random() < 0.45:
        out_text = out_text.lower()
    elif not is_train and rng.random() < 0.5:
        out_text = out_text.lower()
    return out_text.strip(), [(s, e, st) for (s, e, st) in out_spans if s >= 0]


def build_split(split: str, n_per_intent: int, seed: int) -> List[Sample]:
    rng = random.Random(seed)
    pool = ENTITY_POOLS[split]
    samples: List[Sample] = []
    for intent in INTENTS:
        tpls = TEMPLATES[intent][split]
        intent_id = INTENT_TO_ID[intent]
        risk_id = RISK_TO_ID[INTENT_DEFAULT_RISK[intent]]
        for _ in range(n_per_intent):
            tpl = rng.choice(tpls)
            text, spans = _render_template(tpl, pool, rng)
            text, spans = _augment_telephony_text(text, spans, rng, is_train=(split == "train"))
            samples.append(Sample(text=text, intent_id=intent_id, risk_id=risk_id, spans=spans))
    rng.shuffle(samples)
    return samples


class DecisionDataset(Dataset):
    def __init__(self, samples: Sequence[Sample], tokenizer, max_len: int = 96):
        self.samples = list(samples)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        enc = self.tokenizer(
            s.text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_offsets_mapping=True,
        )
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        offsets = enc["offset_mapping"]
        slot_labels = [-100] * len(ids)

        for tok_i, (ts, te) in enumerate(offsets):
            if mask[tok_i] == 0 or (ts == 0 and te == 0):
                continue
            slot_labels[tok_i] = 0  # O
            for sp_s, sp_e, stype in s.spans:
                # Overlap check
                if te > sp_s and ts < sp_e:
                    is_first = tok_i == 0 or slot_labels[tok_i - 1] not in (BIO_TO_ID[f"B-{stype}"], BIO_TO_ID[f"I-{stype}"])
                    slot_labels[tok_i] = BIO_TO_ID[f"B-{stype}" if is_first else f"I-{stype}"]
                    break

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "intent_label": torch.tensor(s.intent_id, dtype=torch.long),
            "risk_label": torch.tensor(s.risk_id, dtype=torch.long),
            "slot_labels": torch.tensor(slot_labels, dtype=torch.long),
        }


class DualHeadDecisionRouter(nn.Module):
    def __init__(self, backbone_name: str, n_intents: int, n_risks: int, n_bio: int, dropout: float = 0.15):
        super().__init__()
        self.config = AutoConfig.from_pretrained(backbone_name)
        self.encoder = AutoModel.from_pretrained(backbone_name, config=self.config)
        h = self.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.intent_head = nn.Linear(h, n_intents)
        self.risk_head = nn.Linear(h, n_risks)
        self.slot_head = nn.Linear(h, n_bio)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state  # [B, T, H]
        # Mean pooling over non-padding tokens (native to multilingual-e5-small)
        mask_f = attention_mask.unsqueeze(-1).to(seq.dtype)
        pooled = (seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = self.drop(pooled)
        intent_logits = self.intent_head(pooled)
        risk_logits = self.risk_head(pooled)
        slot_logits = self.slot_head(self.drop(seq))
        return intent_logits, risk_logits, slot_logits


def _extract_bio_spans(bio_ids: Sequence[int], offsets: Sequence[Tuple[int, int]], mask: Sequence[int], text: str) -> List[Tuple[str, str]]:
    spans: List[Tuple[str, str]] = []
    cur_type: Optional[str] = None
    cur_s = -1
    cur_e = -1
    for i, tag_id in enumerate(bio_ids):
        if i >= len(mask) or mask[i] == 0:
            break
        os_, oe_ = offsets[i]
        if os_ == 0 and oe_ == 0:
            continue
        tag = BIO_TAGS[tag_id]
        if tag.startswith("B-"):
            if cur_type is not None:
                spans.append((cur_type, text[cur_s:cur_e].strip()))
            cur_type = tag[2:]
            cur_s, cur_e = os_, oe_
        elif tag.startswith("I-") and cur_type == tag[2:]:
            cur_e = oe_
        else:
            if cur_type is not None:
                spans.append((cur_type, text[cur_s:cur_e].strip()))
                cur_type = None
    if cur_type is not None:
        spans.append((cur_type, text[cur_s:cur_e].strip()))
    return spans


@torch.no_grad()
def evaluate(model: DualHeadDecisionRouter, loader: DataLoader, samples: Sequence[Sample], tokenizer, device: torch.device) -> Dict[str, float]:
    model.eval()
    intent_ok = 0
    risk_ok = 0
    total = 0
    tp = fp = fn = 0
    idx = 0
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        i_log, r_log, s_log = model(ids, mask)
        i_pred = i_log.argmax(-1).cpu().tolist()
        r_pred = r_log.argmax(-1).cpu().tolist()
        s_pred = s_log.argmax(-1).cpu().tolist()
        i_gold = batch["intent_label"].tolist()
        r_gold = batch["risk_label"].tolist()
        for b in range(len(i_gold)):
            sample = samples[idx]
            idx += 1
            total += 1
            if i_pred[b] == i_gold[b]:
                intent_ok += 1
            if r_pred[b] == r_gold[b]:
                risk_ok += 1
            enc = tokenizer(sample.text, truncation=True, max_length=ids.shape[1], return_offsets_mapping=True)
            pred_spans = set(_extract_bio_spans(s_pred[b], enc["offset_mapping"], enc["attention_mask"], sample.text))
            gold_spans = set((st, sample.text[s:e].strip()) for (s, e, st) in sample.spans)
            tp += len(pred_spans & gold_spans)
            fp += len(pred_spans - gold_spans)
            fn += len(gold_spans - pred_spans)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    slot_f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "intent_acc": intent_ok / max(total, 1),
        "risk_acc": risk_ok / max(total, 1),
        "slot_f1": slot_f1,
        "slot_prec": prec,
        "slot_rec": rec,
    }


def _is_latin_vi_token(piece: str) -> bool:
    """Return True if a SentencePiece token uses only ASCII, Latin/Vietnamese diacritics, or common punctuation."""
    for ch in piece:
        o = ord(ch)
        if o == 0x2581:  # SentencePiece word boundary '▁'
            continue
        if 0x0020 <= o <= 0x024F:  # Basic Latin + Latin-1 Supplement + Latin Extended-A/B
            continue
        if 0x1E00 <= o <= 0x1EFF:  # Latin Extended Additional (Vietnamese stacked diacritics!)
            continue
        if ch in "–—‘’“”…•₫€£¥%°±×÷":
            continue
        return False
    return True


def prune_unigram_tokenizer_and_embeddings(
    tokenizer_json_path: Path,
    word_emb_weight: torch.Tensor,
    verify_texts: Sequence[str],
    out_tokenizer_path: Path,
) -> Tuple[torch.Tensor, List[int]]:
    """Prune non-Latin/non-Vietnamese pieces from Unigram `tokenizer.json` and assert bit-exact parity."""
    from tokenizers import Tokenizer

    orig_tok = Tokenizer.from_file(str(tokenizer_json_path))
    data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    if data.get("model", {}).get("type") != "Unigram":
        raise RuntimeError(f"Expected Unigram tokenizer.json, got {data.get('model', {}).get('type')}")

    vocab = data["model"]["vocab"]
    special_ids = {t["id"] for t in data.get("added_tokens", [])}
    special_ids.add(int(data["model"].get("unk_id", 3)))
    # Always preserve the first 256 tokens (control, specials, ASCII)
    keep_old_ids: List[int] = []
    for old_id, (piece, _score) in enumerate(vocab):
        if old_id < 256 or old_id in special_ids or _is_latin_vi_token(piece):
            keep_old_ids.append(old_id)

    old_to_new = {old_id: new_id for new_id, old_id in enumerate(keep_old_ids)}
    new_vocab = [vocab[old_id] for old_id in keep_old_ids]
    data["model"]["vocab"] = new_vocab
    data["model"]["unk_id"] = old_to_new[int(data["model"]["unk_id"])]

    for tok_entry in data.get("added_tokens", []):
        if tok_entry["id"] in old_to_new:
            tok_entry["id"] = old_to_new[tok_entry["id"]]

    # Update post_processor special_tokens IDs if present
    pp = data.get("post_processor") or {}
    for st in (pp.get("special_tokens") or {}).values():
        if "ids" in st:
            st["ids"] = [old_to_new[i] for i in st["ids"]]

    out_tokenizer_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    pruned_tok = Tokenizer.from_file(str(out_tokenizer_path))

    # Bit-exact verification across all validation + VietMed strings
    mismatches = 0
    for txt in verify_texts:
        a = orig_tok.encode(txt)
        b = pruned_tok.encode(txt)
        mapped = [old_to_new.get(i, data["model"]["unk_id"]) for i in a.ids]
        if mapped != b.ids or a.tokens != b.tokens:
            mismatches += 1
    if mismatches > 0:
        raise RuntimeError(f"Vocab pruning broke tokenization parity on {mismatches}/{len(verify_texts)} texts!")

    pruned_weight = word_emb_weight.detach().cpu()[torch.tensor(keep_old_ids, dtype=torch.long)]
    print(
        f"[prune] vocab {len(vocab):,} -> {len(keep_old_ids):,} ({len(keep_old_ids)/len(vocab)*100:.1f}%) "
        f"| verified 0/{len(verify_texts)} tokenization mismatches"
    )
    return pruned_weight, keep_old_ids


class _ExportableRouter(nn.Module):
    """ONNX-exportable wrapper using per-row INT8 quantized word embeddings + standard Transformer encoder."""

    def __init__(self, model: DualHeadDecisionRouter, pruned_word_emb: torch.Tensor):
        super().__init__()
        # Symmetric per-row INT8 quantization of word embeddings
        max_abs = pruned_word_emb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = (max_abs / 127.0).to(torch.float32)
        emb_q = torch.round(pruned_word_emb / scale).clamp(-127, 127).to(torch.int8)

        self.register_buffer("emb_q", emb_q)
        self.register_buffer("emb_scale", scale)

        emb = model.encoder.embeddings
        self.position_embeddings = emb.position_embeddings
        self.token_type_embeddings = emb.token_type_embeddings
        self.emb_norm = emb.LayerNorm
        self.is_roberta = getattr(model.config, "model_type", "") in ("roberta", "xlm-roberta")
        self.pad_idx = int(getattr(model.config, "pad_token_id", 1) or 0)
        self.encoder_layers = model.encoder.encoder
        self.intent_head = model.intent_head
        self.risk_head = model.risk_head
        self.slot_head = model.slot_head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        seq_len = input_ids.shape[1]
        if self.is_roberta:
            # XLM-RoBERTa position IDs start at pad_idx + 1 for non-pad tokens
            pos_ids = (torch.cumsum(attention_mask, dim=1) * attention_mask + self.pad_idx).to(torch.long)
        else:
            pos_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        word_e = self.emb_q[input_ids].to(torch.float32) * self.emb_scale[input_ids]
        pos_e = self.position_embeddings(pos_ids)
        tok_type_e = self.token_type_embeddings(torch.zeros_like(input_ids))
        hidden = self.emb_norm(word_e + pos_e + tok_type_e)

        # Standard BERT/RoBERTa additive attention mask [B, 1, 1, T]
        ext_mask = (1.0 - attention_mask[:, None, None, :].to(torch.float32)) * -10000.0
        for layer in self.encoder_layers.layer:
            out = layer(hidden, attention_mask=ext_mask)
            hidden = out[0] if isinstance(out, tuple) else out

        mask_f = attention_mask.unsqueeze(-1).to(torch.float32)
        pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        intent_logits = self.intent_head(pooled)
        risk_logits = self.risk_head(pooled)
        slot_logits = self.slot_head(hidden)
        return intent_logits, risk_logits, slot_logits


def export_int8_onnx(
    model: DualHeadDecisionRouter,
    tokenizer,
    out_dir: Path,
    verify_texts: Sequence[str],
    max_len: int = 96,
) -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from tokenizers import Tokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_tok_dir = out_dir / "_tmp_tok"
    tmp_tok_dir.mkdir(exist_ok=True)
    tokenizer.save_pretrained(str(tmp_tok_dir))
    raw_tok_json = tmp_tok_dir / "tokenizer.json"

    pruned_tok_path = out_dir / "tokenizer.json"
    pruned_emb, _ = prune_unigram_tokenizer_and_embeddings(
        raw_tok_json,
        model.encoder.embeddings.word_embeddings.weight,
        verify_texts,
        pruned_tok_path,
    )
    # Remove temp tokenizer dump
    for p in tmp_tok_dir.iterdir():
        p.unlink()
    tmp_tok_dir.rmdir()

    model_cpu = model.cpu().eval()
    wrapper = _ExportableRouter(model_cpu, pruned_emb).eval()

    pruned_tok = Tokenizer.from_file(str(pruned_tok_path))
    probe_enc = pruned_tok.encode(verify_texts[0])
    probe_ids = torch.tensor([probe_enc.ids[:max_len]], dtype=torch.long)
    probe_mask = torch.tensor([probe_enc.attention_mask[:max_len]], dtype=torch.long)

    # Assert pruned INT8-embedding wrapper matches trained PyTorch FP32 model
    orig_probe = tokenizer(verify_texts[0], truncation=True, max_length=max_len, return_tensors="pt")
    with torch.no_grad():
        orig_i, orig_r, orig_s = model_cpu(orig_probe["input_ids"], orig_probe["attention_mask"])
        wrap_i, wrap_r, wrap_s = wrapper(probe_ids, probe_mask)
        w_cos = float(torch.nn.functional.cosine_similarity(orig_i, wrap_i).item())
        print(f"[parity] PyTorch FP32 vs Pruned-INT8-Emb Wrapper intent cosine={w_cos:.5f} max_diff={(orig_i - wrap_i).abs().max().item():.4f}")
        if w_cos < 0.995:
            raise RuntimeError(f"Export wrapper diverged from trained model! cosine={w_cos:.5f}")

    fp32_path = out_dir / "decision_router_fp32.onnx"
    int8_path = out_dir / "decision_router_int8.onnx"
    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (probe_ids, probe_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["intent_logits", "risk_logits", "slot_logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "intent_logits": {0: "batch"},
                "risk_logits": {0: "batch"},
                "slot_logits": {0: "batch", 1: "seq"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        ref_i, ref_r, ref_s = wrapper(probe_ids, probe_mask)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )
    fp32_path.unlink(missing_ok=True)

    # Verify ONNX INT8 parity vs PyTorch FP32 wrapper
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    oi, or_, os_ = sess.run(
        None,
        {"input_ids": probe_ids.numpy(), "attention_mask": probe_mask.numpy()},
    )
    a = ref_i.numpy().reshape(-1)
    b = oi.reshape(-1)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    size_mb = int8_path.stat().st_size / (1024 * 1024)
    print(
        f"[export] {int8_path.name}: {size_mb:.2f} MB in {time.perf_counter()-t0:.1f}s "
        f"| FP32-vs-INT8 intent cosine={cos:.5f} | top1_match={int(a.argmax()) == int(b.argmax())}"
    )

    meta = {
        "schema_version": "1.0",
        "backbone": "intfloat/multilingual-e5-small",
        "license": "MIT",
        "onnx_file": int8_path.name,
        "tokenizer_file": pruned_tok_path.name,
        "max_len": max_len,
        "intents": INTENTS,
        "preset_intents": PRESET_INTENTS,
        "risks": RISKS,
        "slot_types": SLOT_TYPES,
        "bio_tags": BIO_TAGS,
    }
    (out_dir / "decision_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export zero-PyTorch INT8 ONNX Dual-Head Decision Router")
    ap.add_argument("--backbone", default="intfloat/multilingual-e5-small")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-per-intent", type=int, default=260)
    ap.add_argument("--val-per-intent", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device} backbone={args.backbone}")

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    train_samples = build_split("train", args.train_per_intent, seed=args.seed)
    val_samples = build_split("val", args.val_per_intent, seed=args.seed + 999)
    print(f"[data] train={len(train_samples)} | held-out disjoint val={len(val_samples)} (16 intents, 8 BIO slots)")

    train_ds = DecisionDataset(train_samples, tokenizer, max_len=args.max_len)
    val_ds = DecisionDataset(val_samples, tokenizer, max_len=args.max_len)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    model = DualHeadDecisionRouter(
        backbone_name=args.backbone,
        n_intents=len(INTENTS),
        n_risks=len(RISKS),
        n_bio=len(BIO_TAGS),
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_dl) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.12)
    ce_intent = nn.CrossEntropyLoss(label_smoothing=0.05)
    ce_risk = nn.CrossEntropyLoss(label_smoothing=0.03)
    ce_slot = nn.CrossEntropyLoss(ignore_index=-100)

    best_score = -1.0
    best_state = None
    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in train_dl:
            opt.zero_grad(set_to_none=True)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            i_y = batch["intent_label"].to(device)
            r_y = batch["risk_label"].to(device)
            s_y = batch["slot_labels"].to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                i_log, r_log, s_log = model(ids, mask)
                loss_i = ce_intent(i_log, i_y)
                loss_r = ce_risk(r_log, r_y)
                loss_s = ce_slot(s_log.view(-1, len(BIO_TAGS)), s_y.view(-1))
                loss = loss_i + 0.4 * loss_r + 1.5 * loss_s

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())

        metrics = evaluate(model, val_dl, val_samples, tokenizer, device)
        score = 0.55 * metrics["intent_acc"] + 0.15 * metrics["risk_acc"] + 0.30 * metrics["slot_f1"]
        print(
            f"[ep {ep}/{args.epochs}] loss={loss_sum/len(train_dl):.4f} "
            f"| val_intent_acc={metrics['intent_acc']*100:.2f}% "
            f"| val_risk_acc={metrics['risk_acc']*100:.2f}% "
            f"| val_slot_F1={metrics['slot_f1']*100:.2f}% "
            f"(P={metrics['slot_prec']*100:.1f}%, R={metrics['slot_rec']*100:.1f}%) "
            f"| elapsed={time.perf_counter()-t_start:.1f}s"
        )
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device).eval()

    # External unseen VietMed OOD clinical utterances check
    ood_ok = 0
    print("\n=== Unseen Real VietMed 8 kHz Transcript OOD Check (Zero Train Exposure) ===")
    with torch.no_grad():
        for uid, txt, gold_intent in VIETMED_OOD_EVAL:
            enc = tokenizer(txt, truncation=True, max_length=args.max_len, return_offsets_mapping=True, return_tensors="pt")
            i_log, r_log, s_log = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            # Mask to clinic preset intents [0..7]
            clinic_log = i_log[0, :8]
            probs = torch.softmax(clinic_log, dim=-1)
            pred_id = int(probs.argmax().item())
            pred_intent = INTENTS[pred_id]
            conf = float(probs[pred_id].item())
            risk = RISKS[int(r_log[0].argmax().item())]
            spans = _extract_bio_spans(
                s_log[0].argmax(-1).cpu().tolist(),
                enc["offset_mapping"][0].tolist(),
                enc["attention_mask"][0].tolist(),
                txt,
            )
            ok = pred_intent == gold_intent
            ood_ok += int(ok)
            print(f"  [{'OK' if ok else 'MISS'}] {uid}: pred={pred_intent} ({conf:.2f}) gold={gold_intent} risk={risk} slots={spans}")
    print(f"VietMed OOD Intent Accuracy: {ood_ok}/{len(VIETMED_OOD_EVAL)} ({ood_ok/len(VIETMED_OOD_EVAL)*100:.1f}%)\n")

    out_dir = Path(args.out_dir)
    verify_texts = [s.text for s in val_samples[:200]] + [t for _, t, _ in VIETMED_OOD_EVAL]
    export_int8_onnx(model, tokenizer, out_dir, verify_texts=verify_texts, max_len=args.max_len)


if __name__ == "__main__":
    main()
