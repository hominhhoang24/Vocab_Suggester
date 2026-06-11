# build_taskB_dataset.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_GOLD_TRAIN_FILE = "data/taskA/gold_seed_train.jsonl"
DEFAULT_GOLD_DEV_FILE = "data/taskA/gold_seed_dev.jsonl"
DEFAULT_GOLD_TEST_FILE = "data/taskA/gold_seed_test.jsonl"


DEFAULT_OUT_DIR = "data/taskB"

DEFAULT_RANDOM_SEED = 42


DEFAULT_MAX_CONTEXTS_PER_ENTRY = 2
DEFAULT_MAX_POSITIVES_PER_GROUP = 5
DEFAULT_MAX_NEGATIVES_PER_GROUP = 10

DEFAULT_MIN_POSITIVES_PER_GROUP = 1
DEFAULT_MIN_NEGATIVES_PER_GROUP = 5

DEFAULT_USE_DEFINITION_AS_CONTEXT = False


MIN_CONTEXT_CHARS = 8
MIN_CONTEXT_WORDS = 4
MIN_CONTEXT_EXTRA_CHARS = 8
MAX_CONTEXT_CHARS = 360

MAX_TARGET_CHARS = 80
MAX_CANDIDATE_CHARS = 60
MAX_GLOSS_CHARS = 320
MAX_DEFINITION_CHARS = 320


BAD_WORDS = {
    "buồi", "địt", "lồn", "cặc", "đéo", "đụ", "đĩ", "dâm", "cu",
    "cứt", "ỉa", "đái", "nứng", "nứng tình", "dâm dục", "tục tĩu",
}

BAD_CANDIDATE_TERMS = {
    "là", "mà", "ở", "và", "thì", "bị", "được", "có", "không",
    "vào", "ra", "lên", "xuống", "qua", "lại", "đi", "đến", "tới",
    "này", "kia", "đó", "ấy", "gì", "nào", "sao", "vậy", "thế",
    "ờ", "ừ", "à",
}

BAD_PREFIXES = (
    "huyện ",
    "quận ",
    "tỉnh ",
    "thành phố ",
    "xã ",
    "phường ",
    "thị xã ",
    "sông ",
    "núi ",
    "làng ",
    "thôn ",
    "ấp ",
)

BAD_VERB_ADJ_PREFIXES = (
    "sự ",
    "việc ",
    "cuộc ",
    "mức độ ",
    "độ ",
    "tình trạng ",
    "trạng thái ",
)

# Các dấu hiệu OCR/scan lỗi thường gặp trong KB sau merge.
# Không sửa đoán mò; các context/candidate chứa lỗi rõ ràng sẽ bị loại.
BAD_CONTEXT_SUBSTRINGS = {
    "đpg",
    "mêm",
    "khổng",
    "phái triển",
    "trưởng hợp",
    "đánh quị",
    "sự vụ khổng",
    "kiiô",
    "kilô nữa lạng",
    "gân bằng",
    "nữa lạng",
    "nhiêu hơn",
    "cán tươi",
    "cảnh sẽ",
    "bắn chéo cảnh",
    " í!",
    "lấy:",
    "cháo góc",
    "đập chéo bỏng",
    "(tng",
    "(kng",
    "(đph",
    "(id",
    " thtục",
    " tng.",
    " kng.",
}

BAD_CANDIDATE_SUBSTRINGS = {
    "đpg",
    "mêm",
    "khổng",
    "phái triển",
    "trưởng hợp",
    "đánh quị",
    "kiiô",
    "nữa lạng",
    "cảnh sẽ",
    " í!",
    " thtục",
}

# Blocklist các record đã phát hiện sai/nghi nhiễu nặng khi preview Task B.
# Ví dụ: "tươi" sense liên quan cân/khối lượng nhưng positive lại là "sướng/phởn/...".
BAD_SOURCE_UIDS = {
    "tuoi__adj__sense_02__2406091188",
}


def log(message: str) -> None:
    print(message, flush=True)


def normalize_unicode(text: Any) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


def normalize_spaces(text: Any) -> str:
    text = normalize_unicode(text)
    text = text.replace("\ufeff", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text: Any) -> str:
    return normalize_spaces(text).lower()


def remove_vietnamese_accents(text: Any) -> str:
    text = normalize_unicode(text)
    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", text)


def compact_text(text: Any) -> str:
    text = remove_vietnamese_accents(normalize_text(text))
    return re.sub(r"[^a-z0-9]+", "", text)


def normalize_pos(pos: Any) -> str:
    p = normalize_text(pos)

    mapping = {
        "": "unknown",
        "any": "unknown",
        "unknown": "unknown",

        "n": "noun",
        "noun": "noun",
        "danh từ": "noun",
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
        "tt": "adj",
        "tt.": "adj",

        "r": "adverb",
        "adv": "adverb",
        "adverb": "adverb",
        "trạng từ": "adverb",
    }

    return mapping.get(p, p or "unknown")


def safe_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def shorten_text(text: Any, max_chars: int) -> str:
    text = normalize_spaces(text)
    return text[:max_chars].rstrip() if len(text) > max_chars else text


def split_context_candidates(text: Any) -> list[str]:
    """
    Tách context thô thành các câu/ngữ cảnh ngắn hơn.

    Nhiều trường definition_source chứa dạng:
    "Định nghĩa. Ví dụ 1. Ví dụ 2."
    Nếu giữ nguyên cả chuỗi này thì Task B học trên context giống từ điển và dễ nhiễu OCR.
    """
    text = normalize_spaces(text)

    if not text:
        return []

    # Tách theo dấu kết câu phổ biến. Giữ dấu câu để câu tự nhiên hơn.
    parts = re.split(r"(?<=[.!?…])\s+", text)

    out: list[str] = []
    seen = set()

    for part in parts:
        part = normalize_spaces(part)
        if not part:
            continue

        key = normalize_text(part)
        if key in seen:
            continue

        seen.add(key)
        out.append(part)

    return out or [text]


def has_ocr_noise(text: Any) -> bool:
    norm = normalize_text(text)

    if not norm:
        return True

    if any(bad in norm for bad in BAD_CONTEXT_SUBSTRINGS):
        return True

    # Các mẩu ký hiệu/từ điển bị cắt như "(tng..", "(kng.)".
    if re.search(r"\((?:tng|kng|đph|id)\.?\)?", norm):
        return True

    # Token lạ kiểu viết tắt OCR toàn phụ âm/ký tự rời.
    if re.search(r"\b(?:đpg|thtục)\b", norm):
        return True

    # Nhiều dấu chấm liền nhau hoặc fragment scan.
    if ".." in norm or "..." in norm:
        return True

    # Fragment OCR/ký tự rơi ở cuối câu, ví dụ: "Bắn chéo cảnh sẽ, Í!"
    if re.search(r"[,;:]\s*[a-zà-ỹ]{1,2}\s*!\s*$", norm):
        return True

    return False


def has_bad_candidate_noise(text: Any) -> bool:
    norm = normalize_text(text)

    if not norm:
        return True

    if any(bad in norm for bad in BAD_CANDIDATE_SUBSTRINGS):
        return True

    if ".." in norm or "..." in norm:
        return True

    return False


def should_skip_source_row(row: dict[str, Any]) -> bool:
    """
    Bỏ hẳn record nếu đã biết sai nặng hoặc definition/gloss chứa nhiễu nặng.
    Đây là filter bảo thủ cho Task B vì Task B học trực tiếp tính tự nhiên của câu thay thế.
    """
    uid = get_uid(row)

    if uid in BAD_SOURCE_UIDS:
        return True

    # Không loại chỉ vì definition có typo nhẹ; chỉ loại khi có dấu hiệu OCR/semantic mismatch nặng.
    combined = f"{get_gloss(row)} {get_definition(row)}"
    norm = normalize_text(combined)

    severe_markers = {
        "kiiô",
        "kilô nữa lạng",
        "gân bằng",
        "nữa lạng",
        "nhiêu hơn",
        "cán tươi",
    }

    return any(marker in norm for marker in severe_markers)


def is_weak_gloss(text: Any) -> bool:
    """
    Nhận diện gloss yếu kiểu chỉ chứa nhãn từ điển:
    '1 (thường dùng phụ sau đg.)', '(kng.)', '2 (hay đg.)'...
    """
    norm = normalize_text(text)

    if not norm:
        return True

    if len(norm.split()) <= 3:
        return True

    if re.fullmatch(r"\d+\s*\([^)]*\)\.?", norm):
        return True

    weak_markers = {
        "thường dùng phụ sau",
        "hay đg",
        "kng",
        "tng",
        "ng.",
        "đg.",
        "id.",
    }

    if any(marker in norm for marker in weak_markers) and len(norm) < 80:
        return True

    return False


def strip_dictionary_marker(sentence: Any) -> str:
    s = normalize_spaces(sentence)

    # Bỏ số thứ tự nghĩa và nhãn từ điển ở đầu câu.
    s = re.sub(r"^\d+\s*", "", s).strip()
    s = re.sub(r"^\([^)]*\)\s*", "", s).strip()
    s = re.sub(r"^[.;:,\-–—]+\s*", "", s).strip()

    return s


def build_sense_gloss(row: dict[str, Any]) -> str:
    """
    Tạo gloss dùng cho Task B.
    Nếu gloss gốc yếu, lấy câu định nghĩa đầu tiên đủ nghĩa từ definition_source.
    """
    gloss = get_gloss(row)

    if gloss and not is_weak_gloss(gloss) and not has_ocr_noise(gloss):
        return shorten_text(gloss, MAX_GLOSS_CHARS)

    definition = get_definition(row)

    for sent in split_context_candidates(definition):
        sent = strip_dictionary_marker(sent)

        if not sent:
            continue

        if is_weak_gloss(sent):
            continue

        if has_ocr_noise(sent):
            continue

        if len(normalize_text(sent).split()) < 3:
            continue

        return shorten_text(sent, MAX_GLOSS_CHARS)

    # Fallback cuối: dùng gloss gốc nếu có, còn không dùng definition đã cắt ngắn.
    return shorten_text(gloss or definition, MAX_GLOSS_CHARS)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    bad = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                bad += 1
                log(f"[WARN] Bad JSON at {path}:{line_no}: {exc}")
                continue

            if isinstance(obj, dict):
                rows.append(obj)

    if bad:
        log(f"[WARN] Bad JSON lines in {path}: {bad}")

    return rows


def load_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"JSON file must be object/dict: {path}")

    return data


def save_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_uid(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("uid") or row.get("sense_uid") or "")


def get_entry_id(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("source_entry_id") or row.get("entry_id") or "")


def get_target(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("target") or row.get("target_normalized") or "")


def get_target_norm(row: dict[str, Any]) -> str:
    return normalize_text(row.get("target_normalized") or row.get("target") or "")


def get_pos(row: dict[str, Any]) -> str:
    return normalize_pos(row.get("pos") or row.get("gold_pos") or "")


def get_gloss(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("gloss") or row.get("gold_gloss") or "")


def get_definition(row: dict[str, Any]) -> str:
    return normalize_spaces(
        row.get("definition")
        or row.get("definition_source")
        or row.get("gold_definition")
        or ""
    )


def looks_like_named_entity(text: Any) -> bool:
    raw = normalize_spaces(text)

    if not raw:
        return False

    tokens = raw.split()

    if len(tokens) >= 2:
        upper_initials = sum(1 for tok in tokens if tok and tok[0].isupper())
        if upper_initials >= 2:
            return True

    if re.fullmatch(r"[A-ZĐÂĂÊÔƠƯ]{2,}(\s+[A-ZĐÂĂÊÔƠƯ]{2,})*", raw):
        return True

    return False


def is_valid_term(term: Any, pos: str = "unknown") -> bool:
    raw = normalize_spaces(term)
    norm = normalize_text(raw)

    if not norm:
        return False

    if norm in BAD_CANDIDATE_TERMS:
        return False

    if norm in BAD_WORDS:
        return False

    if has_bad_candidate_noise(norm):
        return False

    if len(norm) < 2:
        return False

    if len(norm) > MAX_CANDIDATE_CHARS:
        return False

    if len(norm.split()) > 7:
        return False

    if re.fullmatch(r"\d+", norm):
        return False

    if re.fullmatch(r"[a-zA-Z]+", norm):
        return False

    if re.fullmatch(r"[A-Za-z]+(?:\s+[A-Za-z]+)+", raw):
        return False

    if looks_like_named_entity(raw):
        return False

    for prefix in BAD_PREFIXES:
        if norm.startswith(prefix):
            return False

    if pos in {"verb", "adj"}:
        for prefix in BAD_VERB_ADJ_PREFIXES:
            if norm.startswith(prefix):
                return False

    for token in norm.split():
        if len(token) > 18 and "-" not in token:
            return False

    return True


def context_contains_target(context: Any, target: Any) -> bool:
    context_norm = normalize_text(context)
    target_norm = normalize_text(target)

    if not context_norm or not target_norm:
        return False

    pattern = re.compile(
        r"(?<!\w)" + re.escape(target_norm) + r"(?!\w)",
        flags=re.IGNORECASE,
    )

    return bool(pattern.search(context_norm))


def clean_context(context: Any) -> str:
    text = normalize_spaces(context)

    text = re.sub(r"^[_\-\–\—•\*]+\s*", "", text).strip()

    if len(text) < MIN_CONTEXT_CHARS:
        return ""

    words = normalize_text(text).split()
    if len(words) < MIN_CONTEXT_WORDS:
        return ""

    if len(text) > MAX_CONTEXT_CHARS:
        text = text[:MAX_CONTEXT_CHARS].rstrip()

    return text


def is_context_too_close_to_target(context: Any, target: Any) -> bool:
    ctx_norm = normalize_text(context)
    target_norm = normalize_text(target)

    if not ctx_norm or not target_norm:
        return True

    if ctx_norm == target_norm:
        return True

    if compact_text(ctx_norm) == compact_text(target_norm):
        return True

    if len(ctx_norm) <= len(target_norm) + MIN_CONTEXT_EXTRA_CHARS:
        return True

    return False


def is_same_or_too_close(target: str, term: str) -> bool:
    target_norm = normalize_text(target)
    term_norm = normalize_text(term)

    if not target_norm or not term_norm:
        return True

    if target_norm == term_norm:
        return True

    if compact_text(target_norm) == compact_text(term_norm):
        return True

    return False


def extract_contexts(
    row: dict[str, Any],
    max_contexts: int,
    use_definition_as_context: bool,
) -> list[str]:
    target = get_target(row)
    target_norm = get_target_norm(row)

    raw_contexts: list[str] = []

    for item in safe_list(row.get("good_contexts")):
        if isinstance(item, dict):
            raw_contexts.append(item.get("text") or item.get("context") or "")
        else:
            raw_contexts.append(str(item))

    for item in safe_list(row.get("examples")):
        if isinstance(item, dict):
            raw_contexts.append(item.get("text") or item.get("sentence") or "")
        else:
            raw_contexts.append(str(item))

    for item in safe_list(row.get("examples_source")):
        if isinstance(item, dict):
            raw_contexts.append(item.get("text") or item.get("sentence") or "")
        else:
            raw_contexts.append(str(item))

    if use_definition_as_context:
        raw_contexts.append(get_definition(row))

    seen = set()
    contexts: list[str] = []

    for raw in raw_contexts:
        # Tách chuỗi definition/example dài thành từng câu trước khi lọc.
        for candidate_raw in split_context_candidates(raw):
            ctx = clean_context(candidate_raw)

            if not ctx:
                continue

            # Bỏ context có dấu hiệu OCR/scan lỗi rõ ràng.
            if has_ocr_noise(ctx):
                continue

            if is_context_too_close_to_target(ctx, target_norm or target):
                continue

            if not context_contains_target(ctx, target_norm) and not context_contains_target(ctx, target):
                continue

            norm = normalize_text(ctx)

            if norm in seen:
                continue

            seen.add(norm)
            contexts.append(ctx)

            if len(contexts) >= max_contexts:
                break

        if len(contexts) >= max_contexts:
            break

    return contexts


def extract_positive_terms(
    row: dict[str, Any],
    max_positives: int,
) -> list[str]:
    target = get_target(row)
    pos = get_pos(row)

    raw_terms: list[str] = []

    for term in safe_list(row.get("gold_candidates")):
        raw_terms.append(str(term))

    for item in safe_list(row.get("candidate_details")):
        if isinstance(item, dict):
            raw_terms.append(item.get("word") or item.get("candidate") or "")

    for item in safe_list(row.get("candidates")):
        if isinstance(item, dict):
            relation = normalize_text(item.get("relation", ""))
            if relation in {"synonym", "near_synonym", "similar", "đồng nghĩa", "gần nghĩa"}:
                raw_terms.append(item.get("word") or "")
        else:
            raw_terms.append(str(item))

    seen = set()
    positives: list[str] = []

    for raw in raw_terms:
        term = normalize_spaces(raw)
        norm = normalize_text(term)

        if not term or norm in seen:
            continue

        if is_same_or_too_close(target, term):
            continue

        if not is_valid_term(term, pos=pos):
            continue

        seen.add(norm)
        positives.append(term)

        if len(positives) >= max_positives:
            break

    return positives


def get_synonym_terms_for_target(
    synonym_index: dict[str, Any],
    target_norm: str,
    pos: str,
) -> list[str]:
    target_norm = normalize_text(target_norm)
    pos = normalize_pos(pos)

    pos_map = synonym_index.get(target_norm, {})

    if not isinstance(pos_map, dict):
        return []

    raw_terms: list[str] = []

    if pos in pos_map:
        raw_terms.extend(safe_list(pos_map.get(pos)))

    if pos == "adverb":
        raw_terms.extend(safe_list(pos_map.get("adv")))

    seen = set()
    terms: list[str] = []

    for raw in raw_terms:
        term = normalize_spaces(raw)
        norm = normalize_text(term)

        if not term or norm in seen:
            continue

        if is_same_or_too_close(target_norm, term):
            continue

        if not is_valid_term(term, pos=pos):
            continue

        seen.add(norm)
        terms.append(term)

    return terms


def build_all_terms_by_pos(
    seed_rows: list[dict[str, Any]],
    synonym_index: dict[str, Any],
    augment_rows: list[dict[str, Any]] | None = None,
) -> dict[str, list[str]]:
    by_pos: dict[str, set[str]] = defaultdict(set)

    for row in seed_rows:
        pos = get_pos(row)

        for term in extract_positive_terms(row, max_positives=50):
            if is_valid_term(term, pos=pos):
                by_pos[pos].add(normalize_spaces(term))

    for target_norm, pos_map in synonym_index.items():
        if not isinstance(pos_map, dict):
            continue

        for raw_pos, terms in pos_map.items():
            pos = normalize_pos(raw_pos)

            for raw in safe_list(terms):
                term = normalize_spaces(raw)

                if is_valid_term(term, pos=pos):
                    by_pos[pos].add(term)

    for row in augment_rows or []:
        pos = get_pos(row)

        if pos in {"unknown", "any", ""}:
            continue

        target = get_target(row)
        if is_valid_term(target, pos=pos):
            by_pos[pos].add(target)

        for term in extract_positive_terms(row, max_positives=50):
            if is_valid_term(term, pos=pos):
                by_pos[pos].add(normalize_spaces(term))

    return {
        pos: sorted(terms)
        for pos, terms in by_pos.items()
    }


def build_target_related_terms(
    seed_rows: list[dict[str, Any]],
    synonym_index: dict[str, Any],
) -> dict[str, set[str]]:
    related: dict[str, set[str]] = defaultdict(set)

    for row in seed_rows:
        target_norm = get_target_norm(row)

        for term in extract_positive_terms(row, max_positives=50):
            related[target_norm].add(normalize_text(term))

    for target_norm, pos_map in synonym_index.items():
        target_norm = normalize_text(target_norm)

        if not isinstance(pos_map, dict):
            continue

        for _pos, terms in pos_map.items():
            for term in safe_list(terms):
                term_norm = normalize_text(term)
                if term_norm:
                    related[target_norm].add(term_norm)

    return dict(related)


def sample_negative_terms(
    row: dict[str, Any],
    positives: list[str],
    synonym_index: dict[str, Any],
    all_terms_by_pos: dict[str, list[str]],
    target_related_terms: dict[str, set[str]],
    max_negatives: int,
    rng: random.Random,
) -> list[str]:
    target = get_target(row)
    target_norm = get_target_norm(row)
    pos = get_pos(row)

    positive_norms = {normalize_text(p) for p in positives}
    related_norms = target_related_terms.get(target_norm, set())

    candidates: list[str] = []

    for term in get_synonym_terms_for_target(synonym_index, target_norm, pos):
        candidates.append(term)

    same_pos_pool = list(all_terms_by_pos.get(pos, []))
    rng.shuffle(same_pos_pool)
    candidates.extend(same_pos_pool)

    seen = set()
    negatives: list[str] = []

    for term in candidates:
        term = normalize_spaces(term)
        norm = normalize_text(term)

        if not term or norm in seen:
            continue

        if norm in positive_norms:
            continue

        if norm in related_norms:
            continue

        if is_same_or_too_close(target, term):
            continue

        if not is_valid_term(term, pos=pos):
            continue

        seen.add(norm)
        negatives.append(term)

        if len(negatives) >= max_negatives:
            break

    return negatives


def make_group(
    group_id: str,
    row: dict[str, Any],
    context: str,
    positives: list[str],
    negatives: list[str],
    source_type: str,
) -> dict[str, Any]:
    rng = random.Random(f"{group_id}__candidate_shuffle")

    candidate_pool = []

    for term in positives:
        candidate_pool.append({
            "candidate": term,
            "label": 1,
            "source": "gold_positive",
        })

    for term in negatives:
        candidate_pool.append({
            "candidate": term,
            "label": 0,
            "source": "sampled_negative",
        })

    rng.shuffle(candidate_pool)

    uid = get_uid(row)

    group = {
        "group_id": group_id,
        "source_type": source_type,
        "source_uid": uid,
        "gold_sense_uid": uid,
        "taskA_gold_uid": uid,
        "source_entry_id": get_entry_id(row),
        "context": context,
        "target": get_target(row),
        "target_normalized": get_target_norm(row),
        "pos": get_pos(row),
        "sense_gloss": build_sense_gloss(row),
        "definition": shorten_text(get_definition(row), MAX_DEFINITION_CHARS),
        "positives": positives,
        "negatives": negatives,
        "candidate_pool": candidate_pool,
        "candidates": candidate_pool,
        "num_positives": len(positives),
        "num_negatives": len(negatives),
    }

    return group


def make_pair_rows_for_group(group: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for idx, cand in enumerate(safe_list(group.get("candidate_pool"))):
        if not isinstance(cand, dict):
            continue

        candidate = normalize_spaces(cand.get("candidate", ""))

        if not candidate:
            continue

        rows.append({
            "pair_id": f"{group['group_id']}__pair_{idx:03d}",
            "group_id": group["group_id"],
            "source_type": group.get("source_type", ""),
            "source_uid": group.get("source_uid", ""),
            "gold_sense_uid": group.get("gold_sense_uid", ""),
            "taskA_gold_uid": group.get("taskA_gold_uid", ""),
            "source_entry_id": group.get("source_entry_id", ""),
            "context": group.get("context", ""),
            "target": group.get("target", ""),
            "target_normalized": group.get("target_normalized", ""),
            "pos": group.get("pos", ""),
            "sense_gloss": group.get("sense_gloss", ""),
            "definition": group.get("definition", ""),
            "candidate": candidate,
            "label": int(cand.get("label", 0)),
            "candidate_source": cand.get("source", ""),
        })

    return rows


def stratified_split_groups(
    groups: list[dict[str, Any]],
    train_ratio: float,
    dev_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_pos: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for group in groups:
        by_pos[group.get("pos", "unknown")].append(group)

    train_groups: list[dict[str, Any]] = []
    dev_groups: list[dict[str, Any]] = []
    test_groups: list[dict[str, Any]] = []

    for _pos, items in by_pos.items():
        items = list(items)
        rng.shuffle(items)

        n = len(items)
        n_train = int(round(n * train_ratio))
        n_dev = int(round(n * dev_ratio))

        train_groups.extend(items[:n_train])
        dev_groups.extend(items[n_train:n_train + n_dev])
        test_groups.extend(items[n_train + n_dev:])

    rng.shuffle(train_groups)
    rng.shuffle(dev_groups)
    rng.shuffle(test_groups)

    return train_groups, dev_groups, test_groups


def attach_split(groups: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    out = []

    for group in groups:
        new_group = dict(group)
        new_group["split"] = split
        out.append(new_group)

    return out


def attach_pair_split(pairs: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    out = []

    for pair in pairs:
        new_pair = dict(pair)
        new_pair["split"] = split
        out.append(new_pair)

    return out


def build_groups_from_rows(
    rows: list[dict[str, Any]],
    synonym_index: dict[str, Any],
    all_terms_by_pos: dict[str, list[str]],
    target_related_terms: dict[str, set[str]],
    args: argparse.Namespace,
    rng: random.Random,
    source_type: str,
    group_prefix: str,
    skip_uids: set[str] | None = None,
    skip_targets: set[str] | None = None,
    max_groups: int = 0,
) -> tuple[list[dict[str, Any]], Counter, Counter]:
    groups: list[dict[str, Any]] = []
    skipped = Counter()
    pos_counter = Counter()

    skip_uids = skip_uids or set()
    skip_targets = skip_targets or set()

    row_indices = list(range(len(rows)))
    rng.shuffle(row_indices)

    for row_idx in row_indices:
        row = rows[row_idx]

        uid = get_uid(row)
        target = get_target(row)
        target_norm = get_target_norm(row)
        pos = get_pos(row)

        if should_skip_source_row(row):
            skipped["blocked_noisy_source_row"] += 1
            continue

        if uid and uid in skip_uids:
            skipped["duplicate_uid"] += 1
            continue

        if target_norm in skip_targets:
            skipped["dev_test_target"] += 1
            continue

        if not target_norm or not target:
            skipped["missing_target"] += 1
            continue

        if pos in {"unknown", "any", ""}:
            skipped["missing_pos"] += 1
            continue

        positives = extract_positive_terms(
            row=row,
            max_positives=args.max_positives,
        )

        if len(positives) < args.min_positives:
            skipped["not_enough_positives"] += 1
            continue

        contexts = extract_contexts(
            row=row,
            max_contexts=args.max_contexts,
            use_definition_as_context=args.use_definition_context,
        )

        if not contexts:
            skipped["missing_context"] += 1
            continue

        negatives = sample_negative_terms(
            row=row,
            positives=positives,
            synonym_index=synonym_index,
            all_terms_by_pos=all_terms_by_pos,
            target_related_terms=target_related_terms,
            max_negatives=args.max_negatives,
            rng=rng,
        )

        if len(negatives) < args.min_negatives:
            skipped["not_enough_negatives"] += 1
            continue

        for context in contexts:
            if max_groups and len(groups) >= max_groups:
                return groups, skipped, pos_counter

            group_id = f"{group_prefix}_{len(groups):06d}"

            group = make_group(
                group_id=group_id,
                row=row,
                context=context,
                positives=positives,
                negatives=negatives,
                source_type=source_type,
            )

            groups.append(group)
            pos_counter[pos] += 1

    return groups, skipped, pos_counter


def build_taskB_dataset(args: argparse.Namespace) -> dict[str, Any]:
    """
    Build Task B dataset chỉ từ 3 file gold_seed_train/dev/test.

    Bản này không dùng synonym file và không dùng augment KB.
    Gold seed là nguồn duy nhất để lấy context, nghĩa và candidate positive.
    Negative candidates được lấy từ candidate của các record khác trong gold seed.
    """
    rng = random.Random(args.seed)

    gold_train_path = Path(args.gold_train)
    gold_dev_path = Path(args.gold_dev)
    gold_test_path = Path(args.gold_test)
    out_dir = Path(args.out_dir)

    for split_name, path in [
        ("gold train", gold_train_path),
        ("gold dev", gold_dev_path),
        ("gold test", gold_test_path),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy {split_name}: {path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 80)
    log("BUILD TASK B DATASET FROM GOLD-SEED")
    log("=" * 80)
    log(f"Gold train: {gold_train_path}")
    log(f"Gold dev  : {gold_dev_path}")
    log(f"Gold test : {gold_test_path}")
    log("Synonym file: disabled")
    log("Augment KB  : disabled")
    log(f"Output dir: {out_dir}")

    train_seed_rows = load_jsonl(gold_train_path)
    dev_seed_rows = load_jsonl(gold_dev_path)
    test_seed_rows = load_jsonl(gold_test_path)
    seed_rows = train_seed_rows + dev_seed_rows + test_seed_rows

    # Không dùng synonym riêng.
    synonym_index: dict[str, Any] = {}

    log(f"Gold train rows: {len(train_seed_rows)}")
    log(f"Gold dev rows  : {len(dev_seed_rows)}")
    log(f"Gold test rows : {len(test_seed_rows)}")
    log(f"Gold total rows: {len(seed_rows)}")

    # Term pool chỉ lấy từ gold seed để tạo negative.
    all_terms_by_pos = build_all_terms_by_pos(seed_rows, synonym_index, augment_rows=None)
    target_related_terms = build_target_related_terms(seed_rows, synonym_index)

    log("Term pool by POS:")
    for pos, terms in sorted(all_terms_by_pos.items()):
        log(f"  {pos}: {len(terms)}")

    train_groups, train_skipped, train_pos_counter = build_groups_from_rows(
        rows=train_seed_rows,
        synonym_index=synonym_index,
        all_terms_by_pos=all_terms_by_pos,
        target_related_terms=target_related_terms,
        args=args,
        rng=rng,
        source_type="gold_seed_train",
        group_prefix="taskB_train",
        max_groups=0,
    )

    dev_groups, dev_skipped, dev_pos_counter = build_groups_from_rows(
        rows=dev_seed_rows,
        synonym_index=synonym_index,
        all_terms_by_pos=all_terms_by_pos,
        target_related_terms=target_related_terms,
        args=args,
        rng=rng,
        source_type="gold_seed_dev",
        group_prefix="taskB_dev",
        max_groups=0,
    )

    test_groups, test_skipped, test_pos_counter = build_groups_from_rows(
        rows=test_seed_rows,
        synonym_index=synonym_index,
        all_terms_by_pos=all_terms_by_pos,
        target_related_terms=target_related_terms,
        args=args,
        rng=rng,
        source_type="gold_seed_test",
        group_prefix="taskB_test",
        max_groups=0,
    )

    if not train_groups:
        raise ValueError("Không tạo được Task B train group nào từ gold_train.")
    if not dev_groups:
        raise ValueError("Không tạo được Task B dev group nào từ gold_dev.")
    if not test_groups:
        raise ValueError("Không tạo được Task B test group nào từ gold_test.")

    train_groups = attach_split(train_groups, "train")
    dev_groups = attach_split(dev_groups, "dev")
    test_groups = attach_split(test_groups, "test")
    all_groups = train_groups + dev_groups + test_groups

    train_pairs = attach_pair_split(
        [pair for group in train_groups for pair in make_pair_rows_for_group(group)],
        "train",
    )
    dev_pairs = attach_pair_split(
        [pair for group in dev_groups for pair in make_pair_rows_for_group(group)],
        "dev",
    )
    test_pairs = attach_pair_split(
        [pair for group in test_groups for pair in make_pair_rows_for_group(group)],
        "test",
    )
    all_pairs = train_pairs + dev_pairs + test_pairs

    save_jsonl(all_groups, out_dir / "taskB_ranking_all.jsonl")
    save_jsonl(train_groups, out_dir / "taskB_ranking_train.jsonl")
    save_jsonl(dev_groups, out_dir / "taskB_ranking_dev.jsonl")
    save_jsonl(test_groups, out_dir / "taskB_ranking_test.jsonl")

    save_jsonl(all_pairs, out_dir / "taskB_pairs_all.jsonl")
    save_jsonl(train_pairs, out_dir / "taskB_pairs_train.jsonl")
    save_jsonl(dev_pairs, out_dir / "taskB_pairs_dev.jsonl")
    save_jsonl(test_pairs, out_dir / "taskB_pairs_test.jsonl")

    pos_counter = Counter()
    for group in all_groups:
        pos_counter[group.get("pos", "unknown")] += 1

    report = {
        "task": "Task B",
        "result_type": "dataset_build_report",
        "description": (
            "Task B dataset built from gold_seed_train/dev/test. "
            "No separate synonym file and no augment KB are used."
        ),
        "config": {
            "gold_train": str(gold_train_path),
            "gold_dev": str(gold_dev_path),
            "gold_test": str(gold_test_path),
            "out_dir": str(out_dir),
            "seed": args.seed,
            "max_contexts": args.max_contexts,
            "max_positives": args.max_positives,
            "max_negatives": args.max_negatives,
            "min_positives": args.min_positives,
            "min_negatives": args.min_negatives,
            "use_definition_context": args.use_definition_context,
            "use_synonym_file": False,
            "use_augment_kb": False,
            "bad_context_substrings": sorted(BAD_CONTEXT_SUBSTRINGS),
            "bad_candidate_substrings": sorted(BAD_CANDIDATE_SUBSTRINGS),
            "bad_source_uids": sorted(BAD_SOURCE_UIDS),
            "use_weak_gloss_fallback": True,
            "min_context_words": MIN_CONTEXT_WORDS,
            "min_context_extra_chars": MIN_CONTEXT_EXTRA_CHARS,
        },
        "input_stats": {
            "gold_train_rows": len(train_seed_rows),
            "gold_dev_rows": len(dev_seed_rows),
            "gold_test_rows": len(test_seed_rows),
            "gold_total_rows": len(seed_rows),
            "term_pool_by_pos": {pos: len(terms) for pos, terms in all_terms_by_pos.items()},
            "target_related_terms": len(target_related_terms),
        },
        "split_stats": {
            "train_groups": len(train_groups),
            "dev_groups": len(dev_groups),
            "test_groups": len(test_groups),
            "train_skipped": dict(train_skipped),
            "dev_skipped": dict(dev_skipped),
            "test_skipped": dict(test_skipped),
            "train_pos_groups": dict(train_pos_counter),
            "dev_pos_groups": dict(dev_pos_counter),
            "test_pos_groups": dict(test_pos_counter),
        },
        "output_stats": {
            "ranking_groups": len(all_groups),
            "pair_rows": len(all_pairs),
            "train_groups": len(train_groups),
            "dev_groups": len(dev_groups),
            "test_groups": len(test_groups),
            "train_pairs": len(train_pairs),
            "dev_pairs": len(dev_pairs),
            "test_pairs": len(test_pairs),
            "pos_groups": dict(pos_counter),
        },
        "files": {
            "ranking_all": str(out_dir / "taskB_ranking_all.jsonl"),
            "ranking_train": str(out_dir / "taskB_ranking_train.jsonl"),
            "ranking_dev": str(out_dir / "taskB_ranking_dev.jsonl"),
            "ranking_test": str(out_dir / "taskB_ranking_test.jsonl"),
            "pairs_all": str(out_dir / "taskB_pairs_all.jsonl"),
            "pairs_train": str(out_dir / "taskB_pairs_train.jsonl"),
            "pairs_dev": str(out_dir / "taskB_pairs_dev.jsonl"),
            "pairs_test": str(out_dir / "taskB_pairs_test.jsonl"),
        },
    }

    save_json(report, out_dir / "taskB_build_report.json")

    log("\nDONE")
    log(f"Output dir: {out_dir}")
    log(f"Train groups: {len(train_groups)}")
    log(f"Dev groups: {len(dev_groups)}")
    log(f"Test groups: {len(test_groups)}")
    log(f"Pairs total: {len(all_pairs)}")
    log(f"Train pairs: {len(train_pairs)}")
    log(f"Dev pairs: {len(dev_pairs)}")
    log(f"Test pairs: {len(test_pairs)}")
    log(f"Train skipped: {dict(train_skipped)}")
    log(f"Dev skipped: {dict(dev_skipped)}")
    log(f"Test skipped: {dict(test_skipped)}")
    log(f"Report: {out_dir / 'taskB_build_report.json'}")

    log("\nPreview train:")
    for group in train_groups[:3]:
        log(json.dumps(group, ensure_ascii=False)[:1000])

    log("\nPreview test:")
    for group in test_groups[:2]:
        log(json.dumps(group, ensure_ascii=False)[:1000])

    return report

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Task B ranking/pair dataset from gold-seed."
    )

    parser.add_argument("--gold-train", default=DEFAULT_GOLD_TRAIN_FILE)
    parser.add_argument("--gold-dev", default=DEFAULT_GOLD_DEV_FILE)
    parser.add_argument("--gold-test", default=DEFAULT_GOLD_TEST_FILE)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)

    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)

    parser.add_argument("--max-contexts", type=int, default=DEFAULT_MAX_CONTEXTS_PER_ENTRY)
    parser.add_argument("--max-positives", type=int, default=DEFAULT_MAX_POSITIVES_PER_GROUP)
    parser.add_argument("--max-negatives", type=int, default=DEFAULT_MAX_NEGATIVES_PER_GROUP)

    parser.add_argument("--min-positives", type=int, default=DEFAULT_MIN_POSITIVES_PER_GROUP)
    parser.add_argument("--min-negatives", type=int, default=DEFAULT_MIN_NEGATIVES_PER_GROUP)

    parser.set_defaults(use_definition_context=DEFAULT_USE_DEFINITION_AS_CONTEXT)
    parser.add_argument(
        "--definition-context",
        dest="use_definition_context",
        action="store_true",
        help="Dùng definition làm context phụ. Không khuyến nghị cho dataset chính.",
    )

    args, unknown = parser.parse_known_args()

    if unknown:
        print("[INFO] Ignored unknown notebook args:", unknown)

    return args

def main() -> None:
    args = parse_args()
    build_taskB_dataset(args)


if __name__ == "__main__":
    main()