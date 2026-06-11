# -*- coding: utf-8 -*-
# merge_sources.py
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ============================================================
# Codebooks
# ============================================================

POS_CODEBOOK = {
    "noun": 1,
    "verb": 2,
    "adj": 3,
    "adv": 4,
    "interjection": 5,
    "particle": 6,
    "classifier": 7,
    "unknown": 99,
    "any": 99,
}

REGISTER_CODEBOOK = {
    "neutral": 0,
    "formal": 1,
    "informal": 2,
    "colloquial": 3,
    "slang": 4,
    "rough": 5,
    "archaic": 6,
    "honorific": 7,
    "unknown": 99,
}

SENTIMENT_TONE_CODEBOOK = {
    "neutral": 0,
    "positive": 1,
    "negative": 2,
    "derogatory": 3,
    "euphemistic": 4,
    "intensifying": 5,
    "unknown": 99,
}

USAGE_SCOPE_CODEBOOK = {
    "general": 0,
    "regional": 1,
    "literary": 2,
    "specialized": 3,
    "rare": 4,
    "idiomatic": 5,
    "unknown": 99,
}

RELATION_CODEBOOK = {
    "synonym": 1,
    "near_synonym": 2,
    "antonym": 3,
    "related": 4,
}

DIFFICULTY_CODEBOOK = {
    "easy": 1,
    "medium": 2,
    "hard": 3,
    "unknown": 99,
}

REVIEW_CONFIDENCE_CODEBOOK = {
    "low": 1,
    "medium": 2,
    "high": 3,
}

KB_TIER_CODEBOOK = {
    "raw": 1,
    "silver": 2,
    "gold": 3,
}

DOMAIN_CODEBOOK = {
    "general": 0,
    "law": 1,
    "medicine": 2,
    "military": 3,
    "religion": 4,
    "sports": 5,
    "education": 6,
    "physics": 7,
    "technology": 8,
    "literature": 9,
    "unknown": 99,
}


# ============================================================
# Runtime configuration
# ============================================================

SUPPORTED_ENTRY_POS = {"noun", "verb", "adj"}
SUPPORTED_CANDIDATE_POS = {"noun", "verb", "adj"}

MAX_SENSES_PER_TARGET = 4
MAX_CANDIDATES_PER_ENTRY = 12
MAX_WORDNET_CANDIDATES_PER_ENTRY = 6
MIN_CLEAN_CANDIDATES_BEFORE_WORDNET = 4
MAX_VICON_CANDIDATES_PER_ENTRY = 10
MAX_VISIM_CANDIDATES_PER_ENTRY = 5
VISIM_MIN_SCORE = 6.5

NOMINALIZATION_PREFIXES = (
    "sự ",
    "việc ",
    "cuộc ",
    "lời ",
    "mức độ ",
    "tình trạng ",
    "trạng thái ",
    "quá trình ",
)

BAD_FINAL_PARTICLES = {
    "vào",
    "với",
    "đến",
    "tới",
    "khỏi",
    "lên",
    "xuống",
    "ra",
    "qua",
    "lại",
}


BAD_WORDNET_CANDIDATES = {
    # Quá ngắn/đa nghĩa, thường không thay trực tiếp được trong câu.
    "áp", "ứng", "dự", "đoán", "chỉ", "thử", "phải",
    # Các candidate gây lệch nghĩa phổ biến trong demo/runtime.
    "tiên tri", "lời tiên tri", "lời tiên đoán", "lời dự báo",
    "sự dự đoán", "sự áp dụng", "việc áp dụng", "sự ứng dụng", "việc ứng dụng",
    "ứng vào", "áp vào", "chuyển giao",
}

BAD_WORDNET_CANDIDATES_BY_TARGET = {
    "áp dụng": {"áp", "ứng", "ứng vào", "áp vào", "chuyển giao", "xài"},
    "ứng dụng": {"áp", "ứng", "ứng vào", "áp vào", "xài"},
    "dự đoán": {"dự", "đoán", "nghĩ", "tiên tri", "lời dự báo", "lời tiên đoán", "lời tiên tri", "cho là"},
    "hiển thị": {"chỉ"},
    "phân tích": {"thử", "xét nghiệm", "thí nghiệm", "thể nghiệm", "kiểm nghiệm", "khảo nghiệm"},
    "chính xác": {"phải", "thật", "thực", "đủ"},
    "hay": {"kĩ càng", "hay hay", "xinh xinh"},
}

BAD_TARGETS = {
    "hh",
    "studlo",
    "i",
    "ii",
    "iii",
    "iv",
    "v",
    "vi",
    "a i",
    "ä i",
}

MANUAL_CANDIDATES: Dict[Tuple[str, str], List[str]] = {
    ("áp dụng", "verb"): ["vận dụng", "sử dụng", "ứng dụng", "dùng", "đưa vào sử dụng"],
    ("ứng dụng", "verb"): ["áp dụng", "vận dụng", "sử dụng", "dùng"],
    ("dự đoán", "verb"): ["dự báo", "ước đoán", "suy đoán", "đoán trước", "phỏng đoán"],
    ("hiển thị", "verb"): ["trình bày", "hiện", "cho thấy", "biểu thị", "trình chiếu"],
    ("phân tích", "verb"): ["xem xét", "mổ xẻ", "đánh giá", "khảo sát"],
    ("tính toán", "verb"): ["tính", "ước tính", "xử lý", "ước lượng"],

    ("tốt", "adj"): ["hay", "ổn", "chất lượng", "hiệu quả", "tích cực"],
    ("hay", "adj"): ["hấp dẫn", "thú vị", "lôi cuốn", "tốt", "đặc sắc"],
    ("chính xác", "adj"): ["đúng", "chuẩn xác", "xác thực", "đúng đắn"],
    ("phù hợp", "adj"): ["thích hợp", "hợp lý", "tương thích", "vừa vặn"],
    ("quan trọng", "adj"): ["cốt yếu", "trọng yếu", "thiết yếu", "chủ chốt"],
    ("nhanh", "adj"): ["mau", "nhanh chóng", "mau lẹ", "gấp"],
    ("khó", "adj"): ["phức tạp", "gian nan", "khó khăn", "nan giải"],
    ("dễ", "adj"): ["đơn giản", "dễ dàng", "thuận lợi"],

    ("mô hình", "noun"): ["kiểu mẫu", "mẫu hình", "khuôn mẫu"],
    ("dữ liệu", "noun"): ["số liệu", "thông tin", "dữ kiện"],
    ("kết quả", "noun"): ["thành quả", "kết luận", "đáp án"],
    ("công thức", "noun"): ["biểu thức", "công thức tính", "quy tắc"],
}


# ============================================================
# Common utilities
# ============================================================

def normalize_unicode(text: Any) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


def normalize_spaces(text: Any) -> str:
    text = normalize_unicode(text)
    text = text.replace("\ufeff", "")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def strip_accents(text: Any) -> str:
    text = normalize_unicode(text)
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_target(text: Any) -> str:
    text = normalize_spaces(text).lower()
    return re.sub(r"\s+", " ", text).strip()


def normalize_target_no_accent(text: Any) -> str:
    return normalize_target(strip_accents(text))


def slugify(text: Any) -> str:
    text = normalize_target_no_accent(text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "x"


def load_jsonl(path: Path, required: bool = True) -> List[Dict[str, Any]]:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"File not found: {path}")
        return []

    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def save_jsonl(records: Iterable[Dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def first_non_empty(*values: Any) -> str:
    for v in values:
        if isinstance(v, str):
            v = normalize_spaces(v)
            if v:
                return v
    return ""


def safe_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def normalize_pos(raw_pos: Any) -> str:
    p = normalize_target(raw_pos)
    if not p:
        return "unknown"

    p = (
        p.replace("đẹ.", "đg.")
        .replace("đạ.", "đg.")
        .replace("đø.", "đg.")
        .replace("đg,", "đg.")
        .replace("d,", "d.")
        .replace("t,", "t.")
    )

    direct = {
        "n": "noun",
        "noun": "noun",
        "danh từ": "noun",
        "d": "noun",
        "d.": "noun",
        "dt": "noun",
        "dt.": "noun",

        "v": "verb",
        "verb": "verb",
        "động từ": "verb",
        "đg": "verb",
        "đg.": "verb",
        "đgt": "verb",
        "đgt.": "verb",

        "a": "adj",
        "adj": "adj",
        "adjective": "adj",
        "tính từ": "adj",
        "t": "adj",
        "t.": "adj",
        "tt": "adj",
        "tt.": "adj",

        "adv": "adv",
        "adverb": "adv",
        "trạng từ": "adv",
        "phó từ": "adv",
        "ph": "adv",
        "ph.": "adv",
        "tr": "adv",
        "tr.": "adv",

        "particle": "particle",
        "p": "particle",
        "p.": "particle",
        "k": "particle",
        "k.": "particle",

        "interjection": "interjection",
        "c": "interjection",
        "c.": "interjection",
        "thán từ": "interjection",

        "any": "any",
        "unknown": "unknown",
    }
    if p in direct:
        return direct[p]

    if re.search(r"(^|[\s\n])(?:đg|đgt|v|verb)\.?\s", p):
        return "verb"
    if re.search(r"(^|[\s\n])(?:d|dt|n|noun)\.?\s", p):
        return "noun"
    if re.search(r"(^|[\s\n])(?:t|tt|adj|adjective)\.?\s", p):
        return "adj"
    if re.search(r"(^|[\s\n])(?:ph|trgt|adv|adverb)\.?\s", p):
        return "adv"

    return "unknown"


def is_phrase_too_long(text: str, max_words: int = 6, max_chars: int = 45) -> bool:
    txt = normalize_spaces(text)
    if not txt:
        return True
    if len(txt) > max_chars:
        return True
    if len(txt.split()) > max_words:
        return True
    return False


def looks_like_vietnamese_text(word: str) -> bool:
    w = normalize_spaces(word)
    wn = normalize_target_no_accent(w)

    if not w:
        return False
    if len(w.replace(" ", "")) <= 1:
        return False
    if normalize_target(w) in BAD_TARGETS:
        return False
    if re.fullmatch(r"[A-Za-z]{1,2}", w):
        return False
    if re.fullmatch(r"[\W\d_]+", w, flags=re.UNICODE):
        return False
    if re.search(r"[<>+=_|`~{}\[\]\\]", w):
        return False

    bad_latin_terms = {
        "are",
        "ar",
        "angstrom",
        "ampere",
        "acre",
        "acid",
        "album",
        "alpha",
        "atlas",
        "algorithm",
        "almanac",
        "adrenalin",
        "studio",
        "studlo",
    }
    if wn in bad_latin_terms:
        return False

    return True


def clean_pos_leading_gloss(gloss: str) -> str:
    text = normalize_spaces(gloss)
    text = re.sub(
        r"^(?:dt\.|đgt\.|đg\.|d\.|t\.|tt\.|c\.|ph\.|tr\.|cn\.|vt\.)\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^\((?:xã|th|tđp|kng|cũ|id)\)\s*[a-z. ]*", "", text, flags=re.IGNORECASE)
    return normalize_spaces(text).strip(" .,-;:")


def infer_register(word: str) -> str:
    w = normalize_target(word)
    rough_words = {"đớp", "hốc", "phang", "bụp"}
    colloquial_words = {"xơi", "chén", "quẩy", "xài"}
    formal_words = {"dùng bữa", "thưởng thức", "thi hành", "đề nghị"}
    if w in rough_words:
        return "rough"
    if w in colloquial_words:
        return "colloquial"
    if w in formal_words:
        return "formal"
    return "neutral"


def infer_sentiment_tone(word: str) -> str:
    w = normalize_target(word)
    negative_words = {"đớp", "hốc", "chửi", "đập"}
    if w in negative_words:
        return "negative"
    return "neutral"


def infer_domain(gloss: str, definition: str, examples: List[str]) -> List[str]:
    joined = " ".join([normalize_target(gloss), normalize_target(definition)] + [normalize_target(x) for x in examples])

    if any(k in joined for k in ["án", "bị cáo", "phạm tội", "án treo"]):
        return ["law"]
    if any(k in joined for k in ["bệnh", "triệu chứng", "thuốc", "điều trị"]):
        return ["medicine"]
    if any(k in joined for k in ["bóng", "thi đấu", "đá bóng", "sút"]):
        return ["sports"]
    if any(k in joined for k in ["phật", "chùa", "kinh", "thánh"]):
        return ["religion"]
    if any(k in joined for k in ["mô hình", "dữ liệu", "thuật toán", "máy tính", "công nghệ"]):
        return ["technology"]

    return ["general"]


def infer_usage_scope(domains: List[str]) -> str:
    return "general" if domains == ["general"] else "specialized"


def infer_difficulty(score: float) -> str:
    if score >= 0.85:
        return "easy"
    if score >= 0.65:
        return "medium"
    return "hard"


def looks_like_cross_ref(gloss: str, definition: str) -> bool:
    txt = normalize_target(first_non_empty(gloss, definition))
    return txt.startswith("x.") or txt.startswith("id.") or txt.startswith("cv.") or txt.startswith("cn.")


# ============================================================
# Indexing sources
# ============================================================

def build_lexicon_from_underthesea(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lexicon: List[Dict[str, Any]] = []
    seen = set()
    next_target_id = 1

    for rec in records:
        target = first_non_empty(rec.get("raw_target"), rec.get("target"), rec.get("text"))
        if not target:
            continue

        target = normalize_spaces(target)
        norm = normalize_target(target)

        if is_phrase_too_long(target, max_words=6, max_chars=40):
            continue
        if not looks_like_vietnamese_text(target):
            continue
        if norm in seen:
            continue

        seen.add(norm)
        lexicon.append({
            "target_id": next_target_id,
            "target": target,
            "target_normalized": norm,
            "target_no_accent": normalize_target_no_accent(target),
        })
        next_target_id += 1

    return lexicon


def index_definition_source(records: List[Dict[str, Any]]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    exact: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    no_accent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec in records:
        target = first_non_empty(rec.get("target_normalized"), rec.get("raw_target"), rec.get("target"))
        if not target:
            continue

        norm = normalize_target(target)
        no_acc = normalize_target_no_accent(target)

        if not looks_like_vietnamese_text(norm):
            continue

        exact[norm].append(rec)
        no_accent[no_acc].append(rec)

    return exact, no_accent


def index_wordnet(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    exact: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec in records:
        target = first_non_empty(rec.get("target_normalized"), rec.get("target"), rec.get("raw_target"))
        if not target:
            continue
        norm = normalize_target(target)
        exact[norm].append(rec)

    return exact


def index_vicon(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec in records:
        w1 = first_non_empty(rec.get("word1"))
        w2 = first_non_empty(rec.get("word2"))
        if not w1 or not w2:
            continue
        index[normalize_target(w1)].append(rec)
        # ViCon relation is symmetric enough for candidate generation.
        rev = dict(rec)
        rev["word1"] = w2
        rev["word2"] = w1
        index[normalize_target(w2)].append(rev)

    return index


def index_visim(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec in records:
        w1 = first_non_empty(rec.get("word1"))
        w2 = first_non_empty(rec.get("word2"))
        if not w1 or not w2:
            continue
        index[normalize_target(w1)].append(rec)
        rev = dict(rec)
        rev["word1"] = w2
        rev["word2"] = w1
        index[normalize_target(w2)].append(rev)

    return index


def select_definition_matches(
    target_row: Dict[str, Any],
    hp_exact: Dict[str, List[Dict[str, Any]]],
    hp_no_acc: Dict[str, List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], str]:
    norm = target_row["target_normalized"]
    no_acc = target_row["target_no_accent"]

    exact = hp_exact.get(norm, [])
    if exact:
        return exact, "hoang_phe_exact"

    # No-accent fallback is risky, so only use it when it is unambiguous.
    fallback = hp_no_acc.get(no_acc, [])
    fallback_norms = {normalize_target(first_non_empty(x.get("target_normalized"), x.get("raw_target"))) for x in fallback}
    if len(fallback_norms) == 1 and fallback:
        return fallback, "hoang_phe_no_accent_unique"

    return [], "none"


# ============================================================
# Sense handling
# ============================================================

def score_definition_record(rec: Dict[str, Any]) -> float:
    score = 0.0
    gloss = first_non_empty(rec.get("gloss"))
    definition = first_non_empty(rec.get("definition"), rec.get("definition_source"))
    examples = safe_list(rec.get("examples"))

    if gloss:
        score += 2.0
    if 8 <= len(gloss) <= 160:
        score += 1.0
    if definition:
        score += 3.0
    if 15 <= len(definition) <= 500:
        score += 1.0
    if examples:
        score += 0.8
    if looks_like_cross_ref(gloss, definition):
        score -= 3.0
    if normalize_pos(rec.get("pos")) in SUPPORTED_ENTRY_POS:
        score += 1.0

    return score


def guess_sense_label(target: str, pos: str, gloss: str, definition: str, ordinal: int) -> str:
    txt = normalize_target(" ".join([gloss, definition]))
    target_norm = normalize_target(target)

    if target_norm == "ăn" and pos == "verb":
        if any(k in txt for k in ["thức ăn", "cơm", "nuôi sống", "đưa thức ăn"]):
            return "consume_food"
        if "ăn ảnh" in txt or "lên ảnh" in txt:
            return "photogenic"
        if "ăn khớp" in txt or "khớp" in txt:
            return "fit_match"

    if target_norm == "đá":
        if pos == "noun":
            return "stone_material"
        if pos == "verb" and any(k in txt for k in ["bóng", "dùng chân", "sút"]):
            return "kick_with_foot"

    if target_norm == "hay" and pos == "adj":
        if any(k in txt for k in ["thú vị", "hấp dẫn", "đáng chú ý"]):
            return "interesting_good"
        if any(k in txt for k in ["biết", "thạo"]):
            return "skillful"

    return f"sense_{ordinal:02d}"


def build_senses_from_hoang_phe(hp_rows: List[Dict[str, Any]], target: str) -> List[Tuple[str, Dict[str, Any]]]:
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    ordinal_counter: Dict[str, int] = defaultdict(int)

    for rec in hp_rows:
        pos = normalize_pos(rec.get("pos"))
        if pos == "unknown":
            pos = "any"
        if pos not in SUPPORTED_ENTRY_POS:
            continue

        gloss = clean_pos_leading_gloss(first_non_empty(rec.get("gloss")))
        definition = first_non_empty(rec.get("definition"), rec.get("definition_source"), gloss)
        examples = [
            normalize_spaces(x)
            for x in safe_list(rec.get("examples"))
            if isinstance(x, str) and normalize_spaces(x)
        ]

        if not definition or looks_like_cross_ref(gloss, definition):
            continue

        ordinal_counter[pos] += 1
        sense_label = guess_sense_label(target, pos, gloss, definition, ordinal_counter[pos])

        rec_copy = dict(rec)
        rec_copy["pos"] = pos
        rec_copy["gloss"] = gloss
        rec_copy["definition"] = definition
        rec_copy["examples"] = examples

        # De-duplicate near-identical definitions.
        signature = normalize_target(definition[:160])
        buckets[(pos, sense_label + "__" + signature)].append(rec_copy)

    grouped: List[Tuple[str, Dict[str, Any]]] = []
    for (pos_and_label, rows) in buckets.items():
        raw_label = pos_and_label[1].split("__", 1)[0]
        best = sorted(rows, key=score_definition_record, reverse=True)[0]
        grouped.append((raw_label, best))

    grouped.sort(key=lambda x: score_definition_record(x[1]), reverse=True)
    return grouped[:MAX_SENSES_PER_TARGET]


def sense_allows_candidates(target: str, pos: str, gloss: str, definition: str) -> bool:
    if pos not in SUPPORTED_CANDIDATE_POS:
        return False

    txt = normalize_target(" ".join([gloss, definition]))
    t = normalize_target(target)

    if t == "a":
        return any(k in txt for k in ["con chữ", "bảng chữ cái", "nguyên âm", "chữ quốc ngữ"])

    if t == "đá":
        if pos == "verb" and any(k in txt for k in ["bóng", "dùng chân", "sút"]):
            return True
        if pos == "noun" and any(k in txt for k in ["khoáng vật", "rắn", "tảng", "sỏi", "vật liệu"]):
            return True
        return False

    return True


# ============================================================
# Candidate handling
# ============================================================

def is_bad_candidate(
    target: str,
    cand: str,
    pos: str,
    source: str,
    known_vocab: set[str],
) -> bool:
    target_norm = normalize_target(target)
    cand_norm = normalize_target(cand)

    if not cand_norm:
        return True
    if cand_norm == target_norm:
        return True
    if cand_norm in BAD_TARGETS:
        return True
    if not looks_like_vietnamese_text(cand_norm):
        return True

    target_parts = target_norm.split()
    cand_parts = cand_norm.split()

    if len(cand_parts) > 5:
        return True
    if len(cand_norm) > 45:
        return True

    # Loại mảnh con của target: "áp dụng" -> "áp"; "dự đoán" -> "dự", "đoán".
    if len(target_parts) >= 2 and len(cand_parts) == 1 and cand_parts[0] in target_parts:
        return True

    # Loại các candidate danh hóa khi target là động/tính từ.
    if pos in {"verb", "adj", "adv"} and cand_norm.startswith(NOMINALIZATION_PREFIXES):
        return True

    # Các cụm kết thúc bằng giới/phó từ thường không thay trực tiếp tốt trong câu.
    # Áp dụng chủ yếu cho WordNet vì WordNet hay sinh "ứng vào", "áp vào".
    if source == "vn_wordnet" and pos == "verb" and len(cand_parts) >= 2 and cand_parts[-1] in BAD_FINAL_PARTICLES:
        return True

    # WordNet là nguồn phụ: lọc thêm các candidate ngắn/đa nghĩa hoặc lệch nghĩa thường gặp.
    if source == "vn_wordnet":
        if cand_norm in BAD_WORDNET_CANDIDATES:
            return True
        if cand_norm in BAD_WORDNET_CANDIDATES_BY_TARGET.get(target_norm, set()):
            return True

    # Với WordNet/ViSim, chỉ lấy candidate cũng xuất hiện trong Hoàng Phê hoặc Underthesea.
    if source in {"vn_wordnet", "visim"} and cand_norm not in known_vocab:
        return True

    return False


def make_candidate_object(
    entry_id: str,
    candidate_index: int,
    word: str,
    relation: str,
    score: float,
    source: str,
) -> Dict[str, Any]:
    if relation not in RELATION_CODEBOOK:
        relation = "near_synonym"

    register = infer_register(word)
    tone = infer_sentiment_tone(word)
    difficulty = infer_difficulty(score)

    return {
        "candidate_id": f"{entry_id}__cand_{candidate_index}",
        "candidate_index": candidate_index,
        "word": normalize_spaces(word),
        "word_id": None,
        "relation": relation,
        "relation_code": RELATION_CODEBOOK[relation],
        "score": round(float(score), 4),
        "register": register,
        "register_code": REGISTER_CODEBOOK[register],
        "sentiment_tone": tone,
        "sentiment_tone_code": SENTIMENT_TONE_CODEBOOK[tone],
        "domain": ["general"],
        "domain_ids": [DOMAIN_CODEBOOK["general"]],
        "usage_scope": "general",
        "usage_scope_code": USAGE_SCOPE_CODEBOOK["general"],
        "difficulty_level": difficulty,
        "difficulty_code": DIFFICULTY_CODEBOOK[difficulty],
        "usage_note": "",
        "source": [source],
        "linked_entry_id": entry_id,
    }


def add_candidate(
    out: List[Dict[str, Any]],
    seen: set[str],
    entry_id: str,
    next_idx: int,
    target: str,
    cand: str,
    pos: str,
    relation: str,
    score: float,
    source: str,
    known_vocab: set[str],
) -> Tuple[int, bool]:
    cand = normalize_spaces(cand)
    cand_norm = normalize_target(cand)

    if cand_norm in seen:
        return next_idx, False
    if is_bad_candidate(target, cand, pos, source, known_vocab):
        return next_idx, False

    obj = make_candidate_object(
        entry_id=entry_id,
        candidate_index=next_idx,
        word=cand,
        relation=relation,
        score=score,
        source=source,
    )
    out.append(obj)
    seen.add(cand_norm)
    return next_idx + 1, True


def collect_manual_candidates(
    target: str,
    pos: str,
) -> List[Tuple[str, str, float, str]]:
    pairs: List[Tuple[str, str, float, str]] = []
    for cand in MANUAL_CANDIDATES.get((normalize_target(target), pos), []):
        pairs.append((cand, "synonym", 0.98, "manual_patch"))
    return pairs


def collect_vicon_candidates(
    target_norm: str,
    pos: str,
    vicon_index: Dict[str, List[Dict[str, Any]]],
) -> Tuple[List[Tuple[str, str, float, str]], List[Tuple[str, str, float, str]]]:
    candidates: List[Tuple[str, str, float, str]] = []
    antonyms: List[Tuple[str, str, float, str]] = []

    for rec in vicon_index.get(target_norm, []):
        rec_pos = normalize_pos(rec.get("pos"))
        if rec_pos != pos:
            continue

        cand = first_non_empty(rec.get("word2"))
        relation = first_non_empty(rec.get("relation"), "related")
        if relation == "syn":
            relation = "synonym"
        if relation == "ant":
            relation = "antonym"

        if relation == "synonym":
            candidates.append((cand, "synonym", 0.95, "vicon"))
        elif relation == "antonym":
            antonyms.append((cand, "antonym", 0.90, "vicon"))

    return candidates[:MAX_VICON_CANDIDATES_PER_ENTRY], antonyms[:MAX_VICON_CANDIDATES_PER_ENTRY]


def collect_visim_candidates(
    target_norm: str,
    pos: str,
    visim_index: Dict[str, List[Dict[str, Any]]],
) -> List[Tuple[str, str, float, str]]:
    items: List[Tuple[str, str, float, str]] = []

    for rec in visim_index.get(target_norm, []):
        rec_pos = normalize_pos(rec.get("pos"))
        if rec_pos != pos:
            continue

        try:
            raw_score = float(rec.get("similarity_score", 0.0))
        except Exception:
            raw_score = 0.0

        if raw_score < VISIM_MIN_SCORE:
            continue

        cand = first_non_empty(rec.get("word2"))
        score = min(max(raw_score / 10.0, 0.0), 1.0)
        items.append((cand, "near_synonym", score, "visim"))

    items.sort(key=lambda x: x[2], reverse=True)
    return items[:MAX_VISIM_CANDIDATES_PER_ENTRY]


def collect_wordnet_candidates(
    target_norm: str,
    pos: str,
    wordnet_index: Dict[str, List[Dict[str, Any]]],
) -> List[Tuple[str, str, float, str]]:
    items: List[Tuple[str, str, float, str]] = []

    for rec in wordnet_index.get(target_norm, []):
        rec_pos = normalize_pos(rec.get("pos"))
        if rec_pos != pos:
            continue

        cand = first_non_empty(rec.get("candidate_word"), rec.get("word"))
        relation = first_non_empty(rec.get("relation"), "near_synonym")
        if relation not in {"synonym", "near_synonym"}:
            relation = "near_synonym"

        try:
            score = float(rec.get("score", 0.70))
        except Exception:
            score = 0.70

        # Lower WordNet a little so ViCon/manual remain dominant.
        score = min(score, 0.72)

        items.append((cand, relation, score, "vn_wordnet"))

    return items[:MAX_WORDNET_CANDIDATES_PER_ENTRY * 3]


def attach_candidates(
    entry_id: str,
    target_row: Dict[str, Any],
    pos: str,
    gloss: str,
    definition: str,
    wordnet_index: Dict[str, List[Dict[str, Any]]],
    vicon_index: Dict[str, List[Dict[str, Any]]],
    visim_index: Dict[str, List[Dict[str, Any]]],
    known_vocab: set[str],
    candidate_index_start: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, List[str]]:
    if not sense_allows_candidates(target_row["target"], pos, gloss, definition):
        return [], [], candidate_index_start, []

    target = target_row["target"]
    target_norm = target_row["target_normalized"]

    out: List[Dict[str, Any]] = []
    antonyms: List[Dict[str, Any]] = []
    seen: set[str] = set()
    next_idx = candidate_index_start
    used_sources: List[str] = []

    # 1. Manual patch: highest precision for demo/common words.
    for cand, relation, score, source in collect_manual_candidates(target, pos):
        next_idx, added = add_candidate(out, seen, entry_id, next_idx, target, cand, pos, relation, score, source, known_vocab)
        if added and source not in used_sources:
            used_sources.append(source)

    # 2. ViCon synonyms + antonyms.
    vicon_candidates, vicon_antonyms = collect_vicon_candidates(target_norm, pos, vicon_index)
    for cand, relation, score, source in vicon_candidates:
        if len([x for x in out if source in x.get("source", [])]) >= MAX_VICON_CANDIDATES_PER_ENTRY:
            break
        next_idx, added = add_candidate(out, seen, entry_id, next_idx, target, cand, pos, relation, score, source, known_vocab)
        if added and source not in used_sources:
            used_sources.append(source)

    for cand, relation, score, source in vicon_antonyms:
        if is_bad_candidate(target, cand, pos, source, known_vocab):
            continue
        antonyms.append(make_candidate_object(entry_id, next_idx, cand, relation, score, source))
        next_idx += 1
        if source not in used_sources:
            used_sources.append(source)

    # 3. ViSim high-score candidates.
    for cand, relation, score, source in collect_visim_candidates(target_norm, pos, visim_index):
        if len([x for x in out if source in x.get("source", [])]) >= MAX_VISIM_CANDIDATES_PER_ENTRY:
            break
        next_idx, added = add_candidate(out, seen, entry_id, next_idx, target, cand, pos, relation, score, source, known_vocab)
        if added and source not in used_sources:
            used_sources.append(source)

    # 4. VN WordNet, strictly same POS and heavily filtered.
    # Nếu đã có đủ candidate sạch từ manual/ViCon/ViSim thì không trộn thêm WordNet,
    # vì WordNet có coverage cao nhưng dễ làm nhiễu demo/runtime.
    if len(out) >= MIN_CLEAN_CANDIDATES_BEFORE_WORDNET:
        return out[:MAX_CANDIDATES_PER_ENTRY], antonyms, next_idx, used_sources

    wordnet_added = 0
    for cand, relation, score, source in collect_wordnet_candidates(target_norm, pos, wordnet_index):
        if len(out) >= MAX_CANDIDATES_PER_ENTRY:
            break
        if wordnet_added >= MAX_WORDNET_CANDIDATES_PER_ENTRY:
            break

        next_idx, added = add_candidate(out, seen, entry_id, next_idx, target, cand, pos, relation, score, source, known_vocab)
        if added:
            wordnet_added += 1
            if source not in used_sources:
                used_sources.append(source)

    return out[:MAX_CANDIDATES_PER_ENTRY], antonyms, next_idx, used_sources


# ============================================================
# Main merge
# ============================================================

def build_known_vocab(
    underthesea: List[Dict[str, Any]],
    hoang_phe: List[Dict[str, Any]],
) -> set[str]:
    vocab = set()

    for rec in underthesea:
        t = first_non_empty(rec.get("target_normalized"), rec.get("raw_target"), rec.get("target"), rec.get("text"))
        if t:
            vocab.add(normalize_target(t))

    for rec in hoang_phe:
        t = first_non_empty(rec.get("target_normalized"), rec.get("raw_target"), rec.get("target"))
        if t:
            vocab.add(normalize_target(t))

    for (target, _pos), cands in MANUAL_CANDIDATES.items():
        vocab.add(normalize_target(target))
        for c in cands:
            vocab.add(normalize_target(c))

    return vocab


def build_silver_kb(
    underthesea: List[Dict[str, Any]],
    hoang_phe: List[Dict[str, Any]],
    vn_wordnet: List[Dict[str, Any]],
    vicon: List[Dict[str, Any]],
    visim: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    lexicon = build_lexicon_from_underthesea(underthesea)
    hp_exact, hp_no_acc = index_definition_source(hoang_phe)
    wordnet_index = index_wordnet(vn_wordnet)
    vicon_index = index_vicon(vicon)
    visim_index = index_visim(visim)
    known_vocab = build_known_vocab(underthesea, hoang_phe)

    entries: List[Dict[str, Any]] = []
    entry_index = 1000
    candidate_index = 50000
    context_index = 7000

    stats = {
        "lexicon": len(lexicon),
        "no_hoang_phe": 0,
        "no_sense": 0,
        "entries_with_candidates": 0,
    }

    for target_row in lexicon:
        matched_hp, merge_status = select_definition_matches(target_row, hp_exact, hp_no_acc)
        if not matched_hp:
            stats["no_hoang_phe"] += 1
            continue

        grouped = build_senses_from_hoang_phe(matched_hp, target_row["target"])
        if not grouped:
            stats["no_sense"] += 1
            continue

        sense_ord = 1
        for sense_label, best_hp in grouped:
            pos = normalize_pos(best_hp.get("pos"))
            if pos not in SUPPORTED_ENTRY_POS:
                continue

            gloss = clean_pos_leading_gloss(first_non_empty(best_hp.get("gloss")))
            definition = first_non_empty(best_hp.get("definition"), best_hp.get("definition_source"), gloss)
            examples = [
                normalize_spaces(x)
                for x in safe_list(best_hp.get("examples"))
                if isinstance(x, str) and normalize_spaces(x)
            ]

            if not definition:
                continue

            entry_id = f"{slugify(target_row['target'])}_{slugify(pos)}_{slugify(sense_label)}_{sense_ord:02d}"
            sense_id = int(f"{target_row['target_id']}{sense_ord:02d}")
            sense_ord += 1

            domains = infer_domain(gloss, definition, examples)
            usage_scope = infer_usage_scope(domains)
            register = "neutral"
            tone = "neutral"

            candidates, antonyms, candidate_index, candidate_sources = attach_candidates(
                entry_id=entry_id,
                target_row=target_row,
                pos=pos,
                gloss=gloss,
                definition=definition,
                wordnet_index=wordnet_index,
                vicon_index=vicon_index,
                visim_index=visim_index,
                known_vocab=known_vocab,
                candidate_index_start=candidate_index,
            )

            if candidates:
                stats["entries_with_candidates"] += 1

            good_contexts: List[Dict[str, Any]] = []
            for ex in examples[:5]:
                good_contexts.append({"context_id": context_index, "text": ex})
                context_index += 1

            base_sources = ["underthesea_words", "hoang_phe"]
            entry_sources = base_sources + [s for s in candidate_sources if s not in base_sources]

            entry = {
                "entry_id": entry_id,
                "entry_index": entry_index,
                "target": target_row["target"],
                "target_id": target_row["target_id"],
                "target_normalized": target_row["target_normalized"],
                "target_no_accent": target_row["target_no_accent"],
                "pos": pos,
                "pos_code": POS_CODEBOOK.get(pos, POS_CODEBOOK["unknown"]),
                "sense_label": sense_label,
                "sense_id": sense_id,
                "gloss": gloss,
                "definition_source": definition,
                "examples_source": examples,
                "domain": domains,
                "domain_ids": [DOMAIN_CODEBOOK.get(x, DOMAIN_CODEBOOK["unknown"]) for x in domains],
                "register": register,
                "register_code": REGISTER_CODEBOOK[register],
                "sentiment_tone": tone,
                "sentiment_tone_code": SENTIMENT_TONE_CODEBOOK[tone],
                "usage_scope": usage_scope,
                "usage_scope_code": USAGE_SCOPE_CODEBOOK.get(usage_scope, USAGE_SCOPE_CODEBOOK["unknown"]),
                "usage_note": "",
                "candidates": candidates,
                "antonyms": antonyms,
                "good_contexts": good_contexts,
                "bad_contexts": [],
                "source": entry_sources,
                "source_confidence": 0.96 if merge_status == "hoang_phe_exact" else 0.86,
                "merge_confidence": 0.94 if merge_status == "hoang_phe_exact" else 0.78,
                "review_confidence": "medium",
                "review_confidence_code": REVIEW_CONFIDENCE_CODEBOOK["medium"],
                "kb_tier": "silver",
                "kb_tier_code": KB_TIER_CODEBOOK["silver"],
                "notes": "",
                "metadata": {
                    "merge_status": merge_status,
                    "definition_source": "hoang_phe",
                    "candidate_sources": candidate_sources,
                    "generated_fields": [
                        "sense_label",
                        "domain",
                        "register",
                        "sentiment_tone",
                        "usage_scope",
                    ],
                    "missing_fields": [
                        name
                        for name, value in {
                            "usage_note": "",
                            "bad_contexts": [],
                        }.items()
                        if value in ("", [], None)
                    ],
                },
            }
            entries.append(entry)
            entry_index += 1

    print("merge stats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    return entries


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge parsed Vietnamese lexical sources into kb_cleaned.jsonl."
    )
    parser.add_argument("--underthesea", required=True, help="Path to source_underthesea_words.jsonl")
    parser.add_argument("--hoang-phe", required=True, help="Path to source_hoang_phe_runtime.jsonl")
    parser.add_argument("--vn-wordnet", required=False, default="", help="Path to source_vn_wordnet.jsonl")
    parser.add_argument("--vicon", required=False, default="", help="Path to vicon_pairs.jsonl")
    parser.add_argument("--visim", required=False, default="", help="Path to visim_pairs.jsonl")
    parser.add_argument("--output", required=True, help="Path to output KB jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    underthesea = load_jsonl(Path(args.underthesea))
    hoang_phe = load_jsonl(Path(args.hoang_phe))
    vn_wordnet = load_jsonl(Path(args.vn_wordnet), required=False) if args.vn_wordnet else []
    vicon = load_jsonl(Path(args.vicon), required=False) if args.vicon else []
    visim = load_jsonl(Path(args.visim), required=False) if args.visim else []

    print(f"underthesea rows: {len(underthesea)}")
    print(f"hoang_phe rows: {len(hoang_phe)}")
    print(f"vn_wordnet rows: {len(vn_wordnet)}")
    print(f"vicon rows: {len(vicon)}")
    print(f"visim rows: {len(visim)}")

    silver = build_silver_kb(
        underthesea=underthesea,
        hoang_phe=hoang_phe,
        vn_wordnet=vn_wordnet,
        vicon=vicon,
        visim=visim,
    )
    print(f"silver entries built: {len(silver)}")

    out_path = Path(args.output)
    save_jsonl(silver, out_path)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()