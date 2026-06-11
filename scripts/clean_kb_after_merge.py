# clean_kb_after_merge.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


# ============================================================
# CONFIG
# ============================================================

DEFAULT_INPUT_KB = "data/final/saola_kb_cleaned.jsonl"
DEFAULT_OUTPUT_KB = "data/final/kb_gold_cleaned.jsonl"
DEFAULT_OUTPUT_REPORT = "data/final/kb_cleaning_report.json"

SUPPORTED_RUNTIME_POS = {"noun", "verb", "adj"}
MAX_CANDIDATES_PER_ROW = 20
MIN_CANDIDATE_LEN = 2
MAX_CANDIDATE_TOKENS = 5

POS_CODE = {
    "unknown": 0,
    "any": 0,
    "noun": 1,
    "verb": 2,
    "adj": 3,
    "adv": 4,
    "adverb": 4,
    "interjection": 5,
    "particle": 6,
    "classifier": 7,
    "conj": 8,
    "prep": 9,
    "pron": 10,
}

TIER_CODE = {
    "gold": 3,
    "silver": 2,
    "bronze": 1,
}

# Nhiễu/OCR rõ ràng quan sát được trong dữ liệu.
NOISY_TERMS = {
    "hây", "hảy", "hấy",
    "đệp", "xình",
    "gioi", "giọi", "giồi", "giổi", "giỗi", "giối", "giội",
    "tót", "tột", "tớt",
    "thuổng", "thướng",
    "phảng", "phạng", "thảng", "thạnh", "thặng",
    "hh", "studlo",
}

# Candidate dễ sai theo target cụ thể; dùng ít, chỉ chặn lỗi rõ ràng.
TARGET_CANDIDATE_BLACKLIST = {
    "áp dụng": {"áp", "ứng", "ứng vào", "áp vào", "chuyển giao"},
    "ứng dụng": {"áp", "ứng", "ứng vào", "áp vào", "sự ứng dụng", "việc ứng dụng"},
    "dự đoán": {"dự", "đoán", "nghĩ", "tiên tri", "lời dự báo", "lời tiên đoán", "lời tiên tri"},
    "hiển thị": {"chỉ"},
}

NOMINALIZATION_PREFIXES = (
    "sự ", "việc ", "cuộc ", "lời ", "mức độ ", "tình trạng ", "trạng thái ",
)

# Các pattern này chỉ dùng khi POS input bị any/unknown, không override POS chuẩn từ Hoàng Phê.
VERB_GLOSS_PATTERNS = [
    r"^dùng\b", r"^cho\b", r"^làm\b", r"^tạo\b", r"^thực hiện\b",
    r"^tiến hành\b", r"^đưa\b", r"^lấy\b", r"^nhận\b", r"^đánh\b",
    r"^đặt\b", r"^gây\b", r"^biết\b", r"^hiểu\b", r"^dự đoán\b",
]

ADJ_GLOSS_PATTERNS = [
    r"^có\b", r"^dễ\b", r"^khó\b", r"^mang tính\b", r"^thuộc loại\b",
    r"^ở trạng thái\b", r"^được đánh giá\b",
]

NOUN_GLOSS_PATTERNS = [
    r"^người\b", r"^vật\b", r"^thứ\b", r"^cái\b", r"^con\b", r"^điều\b",
    r"^sự\b", r"^việc\b", r"^bộ phận\b", r"^tên gọi\b", r"^loài\b",
    r"^cây\b", r"^nơi\b", r"^chỗ\b", r"^đơn vị\b", r"^hiện tượng\b",
]

SOURCE_PRIORITY = {
    "manual_patch": 5.0,
    "curated": 5.0,
    "vicon": 4.0,
    "visim": 3.0,
    "vn_wordnet": 1.2,
    "hoang_phe": 0.4,
    "underthesea_words": 0.2,
}

# Context cleaning.
# Mục tiêu: tạo lại good_contexts từ câu đầy đủ hơn, tránh các mảnh ví dụ bị cắt.
MIN_CONTEXT_WORDS = 5
MIN_CONTEXT_CHARS = 18
MAX_CONTEXT_CHARS = 360
MAX_CONTEXTS_PER_ROW = 3

BAD_CONTEXT_PATTERNS = [
    r"\bx\.\s*",        # ký hiệu từ điển "x."
    r"\bxem\s+",          # "xem ..."
    r"trái với",
    r"đồng nghĩa với",
    r"viết tắt",
    r"cũng như",
]

BAD_CONTEXT_ENDINGS = (
    ",",
    ";",
    ":",
    "hoặc",
    "và",
    "là",
    "của",
    "với",
    "để",
)


# ============================================================
# NORMALIZATION / IO
# ============================================================

def normalize_unicode(text: Any) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


def normalize_spaces(text: Any) -> str:
    text = normalize_unicode(text)
    text = text.replace("\ufeff", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text: Any) -> str:
    return normalize_spaces(text).lower()


def strip_accents(text: Any) -> str:
    text = normalize_unicode(text)
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower().strip()


def normalize_pos(pos: Any) -> str:
    p = normalize_text(pos)
    mapping = {
        "": "unknown",
        "unknown": "unknown",
        "any": "any",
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
        "r": "adv",
        "adv": "adv",
        "adverb": "adv",
        "trạng từ": "adv",
        "phó từ": "adv",
        "particle": "particle",
        "p": "particle",
        "p.": "particle",
        "interjection": "interjection",
        "c": "interjection",
        "c.": "interjection",
        "conj": "conj",
        "prep": "prep",
        "pron": "pron",
    }
    return mapping.get(p, p or "unknown")


def safe_list(x: Any) -> List[Any]:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def tokenize(text: Any) -> List[str]:
    return re.findall(r"\w+", normalize_text(text), flags=re.UNICODE)


def get_target_norm(row: Dict[str, Any]) -> str:
    return normalize_text(row.get("target_normalized") or row.get("target") or "")


def get_definition_text(row: Dict[str, Any]) -> str:
    return normalize_spaces(
        row.get("definition_source")
        or row.get("definition")
        or row.get("gloss")
        or ""
    )


def as_source_set(x: Any) -> set[str]:
    if isinstance(x, list):
        return {normalize_text(i) for i in x if normalize_spaces(i)}
    if isinstance(x, str):
        return {normalize_text(x)} if x.strip() else set()
    return set()


def load_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    rows: List[Dict[str, Any]] = []
    bad = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows, bad


def save_jsonl(rows: Iterable[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)



# ============================================================
# CONTEXT CLEANING
# ============================================================

def split_into_sentence_candidates(text: Any) -> List[str]:
    """
    Tách definition/examples thành các câu/đoạn ứng viên.
    Giữ dấu câu ở mức vừa đủ để tránh tạo mảnh quá ngắn.
    """
    text = normalize_spaces(text)

    if not text:
        return []

    # Chuẩn hóa vài ký hiệu nhiễu thường xuất hiện trong từ điển.
    text = text.replace(";", ".")
    text = re.sub(r"\s*[•·]\s*", ". ", text)
    text = re.sub(r"\s+", " ", text)

    # Tách theo dấu kết thúc câu. Nếu không có dấu câu, vẫn trả lại cả đoạn.
    parts = re.split(r"(?<=[.!?])\s+|[\n\r]+", text)
    out: List[str] = []

    for part in parts:
        part = normalize_spaces(part)
        part = part.strip(" -–—")

        if not part:
            continue

        # Một số definition nối nhiều ví dụ bằng dấu phẩy. Tách nhẹ nếu đoạn quá dài.
        if len(part) > MAX_CONTEXT_CHARS and "," in part:
            subparts = [normalize_spaces(x) for x in part.split(",")]
            out.extend([x for x in subparts if x])
        else:
            out.append(part)

    return out


def context_contains_target(context: Any, target: Any) -> bool:
    context_norm = normalize_text(context)
    target_norm = normalize_text(target)

    if not context_norm or not target_norm:
        return False

    pattern = re.compile(
        r"(?<!\w)" + re.escape(target_norm) + r"(?!\w)",
        flags=re.IGNORECASE | re.UNICODE,
    )

    return bool(pattern.search(context_norm))


def is_context_too_close_to_target(context: Any, target: Any) -> bool:
    ctx_norm = normalize_text(context)
    tgt_norm = normalize_text(target)

    if not ctx_norm or not tgt_norm:
        return True

    if ctx_norm == tgt_norm:
        return True

    if strip_accents(ctx_norm) == strip_accents(tgt_norm):
        return True

    if len(ctx_norm) <= len(tgt_norm) + 8:
        return True

    return False


def context_quality_reason(context: Any, target: Any, definition: Any = "") -> str:
    ctx = normalize_spaces(context)
    ctx_norm = normalize_text(ctx)
    target_norm = normalize_text(target)
    definition_norm = normalize_text(definition)

    if not ctx_norm:
        return "empty_context"

    if len(ctx) < MIN_CONTEXT_CHARS:
        return "too_short_chars"

    words = tokenize(ctx)
    if len(words) < MIN_CONTEXT_WORDS:
        return "too_few_words"

    if len(ctx) > MAX_CONTEXT_CHARS:
        return "too_long"

    if not context_contains_target(ctx, target_norm):
        return "target_not_in_context"

    if is_context_too_close_to_target(ctx, target_norm):
        return "too_close_to_target"

    # Không lấy lại nguyên cả definition dài làm context.
    if definition_norm and strip_accents(ctx_norm) == strip_accents(definition_norm):
        return "same_as_definition"

    if ctx_norm.endswith(BAD_CONTEXT_ENDINGS):
        return "bad_ending"

    for pattern in BAD_CONTEXT_PATTERNS:
        if re.search(pattern, ctx_norm, flags=re.IGNORECASE):
            return "dictionary_fragment"

    # Mảnh bị cắt đầu thường bắt đầu bằng chữ thường sau dấu phẩy trong definition.
    # Không loại quá mạnh, nhưng đánh rớt các câu có dấu phẩy ngay đầu/đuôi.
    if ctx.startswith(",") or ctx.endswith(","):
        return "comma_fragment"

    return ""


def collect_context_sources(row: Dict[str, Any]) -> List[Tuple[str, str]]:
    """
    Ưu tiên tạo lại context từ definition_source vì các good_contexts cũ có thể đã bị cắt.
    Sau đó mới lấy good_contexts/examples cũ như nguồn phụ.
    """
    sources: List[Tuple[str, str]] = []

    definition = get_definition_text(row)
    for sent in split_into_sentence_candidates(definition):
        sources.append((sent, "definition_sentence"))

    for item in safe_list(row.get("good_contexts")):
        if isinstance(item, dict):
            sources.append((
                normalize_spaces(item.get("text") or item.get("context") or ""),
                "old_good_contexts",
            ))
        else:
            sources.append((normalize_spaces(item), "old_good_contexts"))

    for item in safe_list(row.get("examples_source")):
        if isinstance(item, dict):
            sources.append((
                normalize_spaces(item.get("text") or item.get("sentence") or ""),
                "examples_source",
            ))
        else:
            sources.append((normalize_spaces(item), "examples_source"))

    for item in safe_list(row.get("examples")):
        if isinstance(item, dict):
            sources.append((
                normalize_spaces(item.get("text") or item.get("sentence") or ""),
                "examples",
            ))
        else:
            sources.append((normalize_spaces(item), "examples"))

    return sources


def rebuild_good_contexts_for_row(row: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Counter]:
    """
    Tạo lại good_contexts sạch hơn cho từng row.
    Không bắt buộc row phải có context sạch; nếu không có, để [] và report sẽ ghi nhận.
    """
    target = get_target_norm(row)
    definition = get_definition_text(row)

    removed: Counter = Counter()
    seen: set[str] = set()
    clean_contexts: List[Dict[str, Any]] = []

    for raw_text, source in collect_context_sources(row):
        text = normalize_spaces(raw_text)

        reason = context_quality_reason(text, target, definition)
        if reason:
            removed[reason] += 1
            continue

        norm = normalize_text(text)
        if norm in seen:
            removed["duplicate_context"] += 1
            continue

        seen.add(norm)
        clean_contexts.append({
            "text": text,
            "source": source,
            "quality": "clean_contextual",
        })

        if len(clean_contexts) >= MAX_CONTEXTS_PER_ROW:
            break

    return clean_contexts, removed


# ============================================================
# POS INFERENCE
# ============================================================

def infer_pos_from_entry_id(row: Dict[str, Any]) -> str:
    entry_id = normalize_text(row.get("entry_id", ""))
    if "_verb_" in entry_id or entry_id.endswith("_verb"):
        return "verb"
    if "_adj_" in entry_id or "_adjective_" in entry_id or entry_id.endswith("_adj"):
        return "adj"
    if "_adv_" in entry_id or "_adverb_" in entry_id or entry_id.endswith("_adv"):
        return "adv"
    if "_noun_" in entry_id or entry_id.endswith("_noun"):
        return "noun"
    return ""


def infer_pos_from_gloss(row: Dict[str, Any]) -> str:
    gloss = normalize_text(row.get("gloss") or row.get("definition_source") or "")
    if not gloss:
        return ""
    gloss = re.sub(r"^\d+\.\s*", "", gloss)

    for pat in NOUN_GLOSS_PATTERNS:
        if re.search(pat, gloss):
            return "noun"
    for pat in VERB_GLOSS_PATTERNS:
        if re.search(pat, gloss):
            return "verb"
    for pat in ADJ_GLOSS_PATTERNS:
        if re.search(pat, gloss):
            return "adj"
    return ""


def infer_pos(row: Dict[str, Any]) -> Tuple[str, str]:
    """
    Với pipeline mới, POS từ Hoàng Phê/merge đáng tin hơn rule đoán.
    Chỉ sửa khi POS hiện tại unknown/any hoặc entry_id cho tín hiệu rõ.
    """
    original = normalize_pos(row.get("pos", ""))
    from_entry = infer_pos_from_entry_id(row)
    from_gloss = infer_pos_from_gloss(row)

    if original in {"noun", "verb", "adj", "adv", "particle", "interjection", "conj", "prep", "pron"}:
        return original, "original_trusted"

    if from_entry:
        return from_entry, "entry_id"

    if from_gloss:
        return from_gloss, "gloss"

    return "unknown", "unknown"


# ============================================================
# CANDIDATE FILTERING
# ============================================================

def relation_rank(rel: Any) -> float:
    rel = normalize_text(rel)
    if rel in {"synonym", "đồng nghĩa"}:
        return 3.0
    if rel in {"near_synonym", "similar", "gần nghĩa"}:
        return 2.0
    if rel in {"related", "hypernym", "hyponym"}:
        return 0.7
    if rel in {"antonym", "trái nghĩa"}:
        return -5.0
    return 0.0


def is_valid_term(term: Any) -> bool:
    term = normalize_spaces(term)
    if not term:
        return False
    if len(term) < MIN_CANDIDATE_LEN:
        return False
    if len(term.split()) > MAX_CANDIDATE_TOKENS:
        return False
    if re.search(
        r"[^\w\s\-\+àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ"
        r"ìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
        r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨ"
        r"ÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]",
        term,
    ):
        return False
    return True


def is_bad_candidate_word(candidate: Any, target: Any, row_pos: str) -> Tuple[bool, str]:
    cand = normalize_text(candidate)
    tgt = normalize_text(target)

    if not cand or not tgt:
        return True, "empty"
    if cand == tgt:
        return True, "same_as_target"
    if cand in NOISY_TERMS:
        return True, "noisy_term"
    if cand in TARGET_CANDIDATE_BLACKLIST.get(tgt, set()):
        return True, "target_blacklist"

    cand_parts = cand.split()
    tgt_parts = tgt.split()

    # Lặp chính target: "hay hay", "đẹp đẹp".
    if len(cand_parts) >= 2 and all(p == tgt for p in cand_parts):
        return True, "target_repetition"

    # Mảnh con của target nhiều từ: áp dụng -> áp, dự đoán -> dự/đoán.
    if len(tgt_parts) >= 2 and len(cand_parts) == 1 and cand_parts[0] in tgt_parts:
        return True, "target_subtoken"

    # Cụm chứa nguyên target ở đầu/cuối thường không phải thay thế trực tiếp.
    if cand.startswith(tgt + " ") or cand.endswith(" " + tgt):
        return True, "contains_target_phrase"

    # Danh hóa không phù hợp khi target là động từ/tính từ.
    if row_pos in {"verb", "adj", "adv"} and cand.startswith(NOMINALIZATION_PREFIXES):
        return True, "nominalized_candidate_for_non_noun"

    # Cùng không dấu nhưng khác dấu: dễ là biến thể dấu, không phải synonym.
    if strip_accents(cand) == strip_accents(tgt) and cand != tgt:
        return True, "same_unaccented_form"

    return False, ""


def candidate_has_pos_conflict(candidate_word: Any, row_pos: str, target_pos_index: Dict[str, set[str]]) -> bool:
    if row_pos not in SUPPORTED_RUNTIME_POS:
        return False

    cand_norm = normalize_text(candidate_word)
    known_pos = target_pos_index.get(cand_norm, set())

    if not known_pos:
        return False
    if "unknown" in known_pos or "any" in known_pos:
        return False

    return row_pos not in known_pos


def source_score(cand: Dict[str, Any]) -> float:
    sources = as_source_set(cand.get("source", []))
    score = 0.0
    for s in sources:
        score += SOURCE_PRIORITY.get(s, 0.0)
    return score


def score_candidate(
    cand: Dict[str, Any],
    row: Dict[str, Any],
    row_pos: str,
    target_pos_index: Dict[str, set[str]],
    candidate_doc_freq: Counter,
) -> Tuple[float, List[str]]:
    target = normalize_spaces(row.get("target", ""))
    word = normalize_spaces(cand.get("word", ""))
    reasons: List[str] = []

    if not is_valid_term(word):
        return -999.0, ["invalid_term"]

    bad, reason = is_bad_candidate_word(word, target, row_pos)
    if bad:
        return -999.0, [reason]

    score = 0.0

    rr = relation_rank(cand.get("relation", ""))
    if rr < 0:
        return -999.0, ["antonym_not_candidate"]
    if rr == 0:
        score -= 1.5
        reasons.append("weak_relation")
    else:
        score += rr

    src_score = source_score(cand)
    score += src_score
    if src_score <= SOURCE_PRIORITY["vn_wordnet"] and "vn_wordnet" in as_source_set(cand.get("source", [])):
        reasons.append("wordnet_only_or_weak_source")

    try:
        raw_score = float(cand.get("score", 0.0))
    except Exception:
        raw_score = 0.0
    score += max(0.0, min(raw_score, 1.0))

    if candidate_has_pos_conflict(word, row_pos, target_pos_index):
        score -= 2.5
        reasons.append("pos_conflict")

    df = candidate_doc_freq.get(normalize_text(word), 0)
    if df > 250:
        score -= 2.0
        reasons.append("too_common_candidate")
    elif df > 120:
        score -= 1.0
        reasons.append("common_candidate")

    if len(word.split()) <= 3:
        score += 0.3

    return score, reasons


def clean_candidates_for_row(
    row: Dict[str, Any],
    row_pos: str,
    target_pos_index: Dict[str, set[str]],
    candidate_doc_freq: Counter,
) -> Tuple[List[Dict[str, Any]], Counter]:
    old_candidates = safe_list(row.get("candidates", []))
    scored: List[Tuple[float, Dict[str, Any]]] = []
    removed_reasons: Counter = Counter()
    seen: set[str] = set()

    for cand in old_candidates:
        if not isinstance(cand, dict):
            removed_reasons["candidate_not_dict"] += 1
            continue

        word = normalize_spaces(cand.get("word", ""))
        word_norm = normalize_text(word)
        if not word_norm:
            removed_reasons["empty_candidate"] += 1
            continue

        if word_norm in seen:
            removed_reasons["duplicate_candidate"] += 1
            continue

        s, reasons = score_candidate(cand, row, row_pos, target_pos_index, candidate_doc_freq)
        if s <= -100:
            for r in reasons:
                removed_reasons[r] += 1
            continue

        # Ngưỡng thấp vì merge v2 đã lọc khá mạnh; clean chỉ loại phần còn bẩn.
        if s < 1.0:
            removed_reasons["low_candidate_quality"] += 1
            continue

        seen.add(word_norm)
        new_cand = deepcopy(cand)
        new_cand["word"] = word
        new_cand["clean_score"] = round(float(s), 4)
        if reasons:
            new_cand["clean_flags"] = sorted(set(reasons))
        scored.append((s, new_cand))

    scored.sort(key=lambda x: x[0], reverse=True)
    cleaned = [c for _, c in scored[:MAX_CANDIDATES_PER_ROW]]
    return cleaned, removed_reasons


# ============================================================
# ROW TIERING + INDEX
# ============================================================

def assess_row_tier(
    row: Dict[str, Any],
    row_pos: str,
    cleaned_candidates: List[Dict[str, Any]],
    pos_reason: str,
    clean_contexts: List[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    source_conf = float(row.get("source_confidence") or 0.0)
    merge_conf = float(row.get("merge_confidence") or 0.0)
    old_tier = normalize_text(row.get("kb_tier", "silver"))
    metadata = row.get("metadata") or {}
    merge_status = normalize_text(metadata.get("merge_status", ""))

    flags: List[str] = []
    if merge_status and merge_status not in {"exact", "manual", "curated", "hoang_phe_exact", "hoang_phe_no_accent_unique"}:
        flags.append(f"suspicious_merge:{merge_status}")
    if source_conf < 0.65:
        flags.append("low_source_confidence")
    if merge_conf < 0.65:
        flags.append("low_merge_confidence")
    if pos_reason not in {"original_trusted"}:
        flags.append(f"pos_inferred:{pos_reason}")
    if row_pos not in SUPPORTED_RUNTIME_POS:
        flags.append("unsupported_runtime_pos")
    if not cleaned_candidates:
        flags.append("no_clean_candidate")
    if not clean_contexts:
        flags.append("no_clean_context")

    if any(f.startswith("suspicious_merge") for f in flags):
        tier = "bronze"
    elif row_pos not in SUPPORTED_RUNTIME_POS:
        tier = "bronze"
    elif not cleaned_candidates:
        tier = "bronze"
    elif not clean_contexts:
        tier = "bronze"
    elif source_conf >= 0.90 and merge_conf >= 0.85:
        tier = "gold" if old_tier == "gold" else "silver"
    elif source_conf >= 0.70 and merge_conf >= 0.70:
        tier = "silver"
    else:
        tier = "bronze"

    return tier, flags


def build_indexes(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, set[str]], Counter]:
    target_pos_index: Dict[str, set[str]] = defaultdict(set)
    candidate_doc_freq: Counter = Counter()

    for row in rows:
        target = normalize_text(row.get("target_normalized") or row.get("target") or "")
        pos, _ = infer_pos(row)
        if target:
            target_pos_index[target].add(pos)

        local_cands: set[str] = set()
        for cand in safe_list(row.get("candidates", [])):
            if isinstance(cand, dict):
                w = normalize_text(cand.get("word", ""))
                if w:
                    local_cands.add(w)
        for w in local_cands:
            candidate_doc_freq[w] += 1

    return target_pos_index, candidate_doc_freq


# ============================================================
# CLEAN MAIN
# ============================================================

def clean_rows(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    target_pos_index, candidate_doc_freq = build_indexes(rows)

    cleaned_rows: List[Dict[str, Any]] = []
    stats: Counter = Counter()
    removed_reasons_total: Counter = Counter()
    removed_context_reasons_total: Counter = Counter()
    pos_changes: Counter = Counter()
    tier_changes: Counter = Counter()

    for i, row in enumerate(rows):
        new_row = deepcopy(row)

        old_pos = normalize_pos(row.get("pos", ""))
        new_pos, pos_reason = infer_pos(row)
        new_row["pos"] = new_pos
        new_row["pos_code"] = POS_CODE.get(new_pos, 0)

        if new_pos != old_pos:
            pos_changes[f"{old_pos}->{new_pos}"] += 1

        old_context_count = len(safe_list(row.get("good_contexts", []))) + len(safe_list(row.get("examples_source", [])))
        clean_contexts, context_removed_reasons = rebuild_good_contexts_for_row(new_row)
        removed_context_reasons_total.update(context_removed_reasons)

        new_row["good_contexts"] = clean_contexts
        new_row["examples"] = [ctx["text"] for ctx in clean_contexts]

        cleaned_candidates, removed_reasons = clean_candidates_for_row(
            new_row,
            new_pos,
            target_pos_index,
            candidate_doc_freq,
        )
        removed_reasons_total.update(removed_reasons)

        old_candidate_count = len(safe_list(row.get("candidates", [])))
        new_candidate_count = len(cleaned_candidates)

        new_row["candidates"] = cleaned_candidates
        # Antonyms are removed from candidate pool. Keep this field empty to avoid mixing
        # negative relation terms into runtime synonym candidates.
        new_row["antonyms"] = []

        old_tier = normalize_text(row.get("kb_tier", "silver"))
        new_tier, flags = assess_row_tier(new_row, new_pos, cleaned_candidates, pos_reason, clean_contexts)
        new_row["kb_tier"] = new_tier
        new_row["kb_tier_code"] = TIER_CODE.get(new_tier, 1)

        if new_tier != old_tier:
            tier_changes[f"{old_tier}->{new_tier}"] += 1

        metadata = new_row.get("metadata") or {}
        metadata["cleaning"] = {
            "version": "clean_after_merge_runtime_context_v2_fixed",
            "pos_before": old_pos,
            "pos_after": new_pos,
            "pos_reason": pos_reason,
            "candidate_count_before": old_candidate_count,
            "candidate_count_after": new_candidate_count,
            "context_count_before": old_context_count,
            "context_count_after": len(clean_contexts),
            "row_flags": flags,
        }
        new_row["metadata"] = metadata

        notes = normalize_spaces(new_row.get("notes", ""))
        if "[cleaned_after_merge]" not in notes:
            new_row["notes"] = (notes + " [cleaned_after_merge]").strip()

        cleaned_rows.append(new_row)

        stats["rows"] += 1
        stats[f"pos_{new_pos}"] += 1
        stats[f"tier_{new_tier}"] += 1
        stats["candidates_before"] += old_candidate_count
        stats["candidates_after"] += new_candidate_count
        stats["contexts_before"] += old_context_count
        stats["contexts_after"] += len(clean_contexts)
        if new_candidate_count == 0:
            stats["rows_no_candidate_after"] += 1
        if not clean_contexts:
            stats["rows_no_clean_context_after"] += 1
        if flags:
            stats["rows_with_flags"] += 1
            for flag in flags:
                stats[f"flag_{flag}"] += 1

        if (i + 1) % 5000 == 0:
            print(f"Processed {i + 1:,}/{len(rows):,} rows...")

    report = {
        "input_rows": len(rows),
        "stats": dict(stats),
        "pos_changes": dict(pos_changes),
        "tier_changes": dict(tier_changes),
        "removed_candidate_reasons": dict(removed_reasons_total),
        "removed_context_reasons": dict(removed_context_reasons_total),
    }
    return cleaned_rows, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean merged KB before assigning UID. Cleans POS, candidates, tiers and contextual examples. This step does not build synonym runtime files.")
    parser.add_argument("--input", default=DEFAULT_INPUT_KB, help="Input merged KB JSONL.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_KB, help="Output cleaned/gold KB JSONL.")
    parser.add_argument("--report", default=DEFAULT_OUTPUT_REPORT, help="Output cleaning report JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy input: {input_path}")

    print("=" * 80)
    print("CLEAN KB AFTER MERGE")
    print("=" * 80)
    print("Loading KB:", input_path)

    rows, bad_json = load_jsonl(input_path)
    print("Rows loaded:", len(rows))
    print("Bad JSON lines:", bad_json)

    print("\nCleaning rows...")
    cleaned_rows, report = clean_rows(rows)

    report["bad_json_lines"] = bad_json
    report["input_kb"] = str(input_path)
    report["output_kb"] = args.output
    print("\nSaving outputs...")
    save_jsonl(cleaned_rows, Path(args.output))
    save_json(report, Path(args.report))

    print("\nDONE.")
    print("Saved cleaned KB:", args.output)
    print("Saved report:", args.report)

    print("\nSUMMARY")
    print("-" * 80)
    print("Rows:", report["input_rows"])
    print("POS changes:", report["pos_changes"])
    print("Tier changes:", report["tier_changes"])
    print("Removed candidate reasons:", report["removed_candidate_reasons"])
    print("Removed context reasons:", report["removed_context_reasons"])


if __name__ == "__main__":
    main()