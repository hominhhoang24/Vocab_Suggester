from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


INPUT_KB_FILE = "data/final/kb_gold_uid.jsonl"
OUTPUT_SEED_FILE = "data/final/kb_gold_seed_final.jsonl"
REPORT_FILE = "data/final/kb_gold_seed_final_report.json"


# ============================================================
# BALANCE CONFIG
# ============================================================

RANDOM_SEED = 42

USE_ADV = False

FINAL_SEED_PER_POS = {
    "noun": 700,
    "verb": 700,
    "adj": 700,
    "adv": 0,
}


# ============================================================
# FILTER CONFIG
# ============================================================

VALID_POS = {"noun", "verb", "adj", "adv", "adverb"}

# Chỉ lấy dòng đã qua clean tốt. Bronze thường là dòng thiếu context/candidate
# hoặc bị flag sau bước clean_kb_after_merge.py.
ALLOWED_KB_TIERS = {"gold", "silver"}

# Lọc chặt hơn cho seed dùng train/evaluate.
# Các rule này nhằm loại context/gloss bị OCR hoặc còn là mảnh định nghĩa.
STRICT_SEED_QUALITY = True

BAD_OCR_CHARS_RE = re.compile(r"[¿ÿ�#ˆ§ÄäØø]")
MIXED_LETTER_DIGIT_RE = re.compile(r"[A-Za-zÀ-ỹ]+\d+|\d+[A-Za-zÀ-ỹ]+")

BAD_CONTEXT_START_PATTERNS = [
    r"^\s*(?:\d+|[ivxlcdm]+)[\s\.)]+",   # 1 ..., 2 ..., I ...
    r"^\s*[!+]+\s*",                       # ! ...
    r"^\s*\.\.\.",                       # ...mảnh bị cắt
    r"^\s*láy\s*:",
]

WEAK_GLOSS_VALUES = {
    "",
    "!",
    ".",
    "(kng.)",
    "(hoặc đ.)",
    "(hoặc d.)",
    "(id.)",
    "(iđ.)",
    "iđ.",
    "id.",
}

MIN_CONTEXT_WORDS = 5
MIN_CONTEXT_CHARS = 18
MAX_CONTEXT_CHARS = 360
MAX_CONTEXTS_PER_ROW = 3

# Đặt 1 nếu muốn seed vẫn dùng được cho Task B.
# Đặt 0 nếu chỉ muốn Task A và chấp nhận các dòng không có candidate thay thế.
MIN_GOLD_CANDIDATES = 1
MAX_GOLD_CANDIDATES = 10

MIN_CANDIDATE_CLEAN_SCORE = 1.5

BAD_CONTEXT_PATTERNS = [
    r"\bx\.\s*",               # ký hiệu từ điển "x."
    r"\bxem\s+",               # "xem ..."
    r"trái với",               # mảnh định nghĩa đối lập
    r"đồng nghĩa với",          # mảnh định nghĩa
    r"viết tắt",               # mảnh giải thích
    r"cũng như",               # hay gặp trong định nghĩa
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

BAD_CANDIDATE_TERMS = {
    "là", "mà", "ở", "và", "thì", "bị", "được", "có", "không",
    "vào", "ra", "lên", "xuống", "qua", "lại", "đi", "đến", "tới",
    "này", "kia", "đó", "ấy", "gì", "nào", "sao", "vậy", "thế",
    "để", "như", "còn", "với", "cho", "của", "các", "những", "một",
    "ờ", "ừ", "à", "ờ ờ", "ừ ừ", "à à",
}

ALLOWED_RELATIONS = {
    "",
    "synonym",
    "near_synonym",
    "similar",
    "đồng nghĩa",
    "gần nghĩa",
}


# ============================================================
# TEXT UTILS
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


def normalize_pos(pos: Any) -> str:
    pos = normalize_text(pos)

    mapping = {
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

        "r": "adv",
        "adv": "adv",
        "adverb": "adv",
        "trạng từ": "adv",

        "": "unknown",
        "unknown": "unknown",
        "any": "unknown",
    }

    return mapping.get(pos, pos or "unknown")


def remove_vietnamese_accents(text: Any) -> str:
    text = normalize_unicode(text)
    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", text)


def compact_text(text: Any) -> str:
    text = remove_vietnamese_accents(normalize_text(text))
    return re.sub(r"[^a-z0-9]+", "", text)


def tokenize(text: Any) -> list[str]:
    return re.findall(r"\w+", normalize_text(text), flags=re.UNICODE)


def has_ocr_noise(text: Any) -> bool:
    text = normalize_spaces(text)
    if not text:
        return False

    if BAD_OCR_CHARS_RE.search(text):
        return True

    # Bắt lỗi OCR kiểu 7w, A4ôn, V2... nhưng không loại số đứng riêng như "3 ngày".
    if MIXED_LETTER_DIGIT_RE.search(text):
        return True

    return False


def strip_leading_dictionary_marker(text: Any) -> str:
    text = normalize_spaces(text)
    text = re.sub(r"^\s*(?:\d+|[IVXLCDM]+)[\s\.)]+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*\([^)]{1,20}\)\s*", "", text)
    return normalize_spaces(text)


def gloss_quality_reason(gloss: Any, definition: Any = "") -> str:
    gloss_text = normalize_spaces(gloss)
    definition_text = normalize_spaces(definition)

    if not gloss_text and not definition_text:
        return "empty_gloss_definition"

    cleaned = normalize_text(strip_leading_dictionary_marker(gloss_text))
    cleaned = re.sub(r"^\([^)]{1,20}\)\s*", "", cleaned).strip()

    if cleaned in WEAK_GLOSS_VALUES:
        return "weak_gloss_marker_only"

    if has_ocr_noise(gloss_text):
        return "gloss_ocr_noise"

    # Nếu gloss quá ngắn nhưng definition vẫn rõ thì không loại quá mạnh.
    if len(tokenize(cleaned)) < 3 and len(cleaned) < 14:
        if len(tokenize(definition_text)) < 8:
            return "too_short_gloss"

    return ""


def candidate_source_score(candidate_details: list[dict[str, Any]]) -> tuple[int, float, float]:
    strong_sources = {"manual_patch", "curated", "vicon", "visim"}
    source_weight = {
        "manual_patch": 5.0,
        "curated": 5.0,
        "vicon": 4.0,
        "visim": 3.0,
        "vn_wordnet": 1.0,
        "hoang_phe": 0.5,
    }

    strong_count = 0
    total_source_score = 0.0
    clean_scores: list[float] = []

    for cand in candidate_details:
        if not isinstance(cand, dict):
            continue

        sources = cand.get("source", [])
        if isinstance(sources, str):
            sources = [sources]
        sources_norm = {normalize_text(x) for x in sources if normalize_spaces(x)}

        if sources_norm & strong_sources:
            strong_count += 1

        for source in sources_norm:
            total_source_score += source_weight.get(source, 0.0)

        try:
            clean_scores.append(float(cand.get("clean_score") or 0.0))
        except Exception:
            pass

    avg_clean_score = sum(clean_scores) / len(clean_scores) if clean_scores else 0.0
    return strong_count, total_source_score, avg_clean_score


def seed_quality_flags(
    contexts: list[dict[str, Any]],
    candidate_details: list[dict[str, Any]],
    gloss: Any,
    definition: Any,
) -> list[str]:
    flags: list[str] = []

    if gloss_quality_reason(gloss, definition):
        flags.append("weak_gloss")

    if not contexts:
        flags.append("no_context")

    if any(has_ocr_noise(ctx.get("text", "")) for ctx in contexts if isinstance(ctx, dict)):
        flags.append("context_ocr_noise")

    strong_count, source_score_value, avg_clean_score = candidate_source_score(candidate_details)
    if strong_count == 0:
        flags.append("wordnet_only_candidates")
    if avg_clean_score < 3.0:
        flags.append("low_candidate_clean_score")

    return sorted(set(flags))


def safe_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


# ============================================================
# FIELD HELPERS
# ============================================================

def get_uid(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("uid") or row.get("sense_uid") or "")


def get_entry_id(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("entry_id") or row.get("source_entry_id") or "")


def get_target(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("target") or "")


def get_target_norm(row: dict[str, Any]) -> str:
    return normalize_text(row.get("target_normalized") or row.get("target") or "")


def get_pos(row: dict[str, Any]) -> str:
    return normalize_pos(row.get("pos") or row.get("gold_pos") or "")


def get_gloss(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("gloss") or row.get("gold_gloss") or "")


def get_definition(row: dict[str, Any]) -> str:
    return normalize_spaces(
        row.get("definition_source")
        or row.get("definition")
        or row.get("gold_definition")
        or ""
    )


def get_kb_tier(row: dict[str, Any]) -> str:
    return normalize_text(row.get("kb_tier") or "")


# ============================================================
# CONTEXT FILTERING
# ============================================================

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

    if compact_text(ctx_norm) == compact_text(tgt_norm):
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

    if STRICT_SEED_QUALITY and has_ocr_noise(ctx):
        return "ocr_noise"

    if STRICT_SEED_QUALITY:
        for pattern in BAD_CONTEXT_START_PATTERNS:
            if re.search(pattern, ctx_norm, flags=re.IGNORECASE):
                return "dictionary_marker_or_fragment"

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

    if definition_norm and compact_text(ctx_norm) == compact_text(definition_norm):
        return "same_as_definition"

    if ctx_norm.endswith(BAD_CONTEXT_ENDINGS):
        return "bad_ending"

    for pattern in BAD_CONTEXT_PATTERNS:
        if re.search(pattern, ctx_norm, flags=re.IGNORECASE):
            return "dictionary_fragment"

    # Loại các mảnh định nghĩa có dấu chấm phẩy vì thường không phải câu tự nhiên.
    if ctx.count(";") >= 1:
        return "semicolon_fragment"

    return ""


def collect_raw_contexts(row: dict[str, Any]) -> list[tuple[str, str]]:
    raw_contexts: list[tuple[str, str]] = []

    for item in safe_list(row.get("good_contexts")):
        if isinstance(item, dict):
            raw_contexts.append((
                normalize_spaces(item.get("text") or item.get("context") or ""),
                "good_contexts",
            ))
        else:
            raw_contexts.append((normalize_spaces(item), "good_contexts"))

    for item in safe_list(row.get("examples_source")):
        if isinstance(item, dict):
            raw_contexts.append((
                normalize_spaces(item.get("text") or item.get("sentence") or ""),
                "examples_source",
            ))
        else:
            raw_contexts.append((normalize_spaces(item), "examples_source"))

    for item in safe_list(row.get("examples")):
        if isinstance(item, dict):
            raw_contexts.append((
                normalize_spaces(item.get("text") or item.get("sentence") or ""),
                "examples",
            ))
        else:
            raw_contexts.append((normalize_spaces(item), "examples"))

    return raw_contexts


def extract_clean_contexts(row: dict[str, Any], skipped_contexts: Counter) -> list[dict[str, Any]]:
    target = get_target_norm(row) or get_target(row)
    definition = get_definition(row)

    seen = set()
    clean_contexts: list[dict[str, Any]] = []

    for raw_text, source in collect_raw_contexts(row):
        text = normalize_spaces(raw_text)

        reason = context_quality_reason(text, target, definition)
        if reason:
            skipped_contexts[reason] += 1
            continue

        norm = normalize_text(text)
        if norm in seen:
            skipped_contexts["duplicate_context"] += 1
            continue

        seen.add(norm)
        clean_contexts.append({
            "text": text,
            "source": source,
            "quality": "clean_contextual",
        })

        if len(clean_contexts) >= MAX_CONTEXTS_PER_ROW:
            break

    return clean_contexts


# ============================================================
# CANDIDATE FILTERING
# ============================================================

def is_valid_candidate(term: Any, target: Any) -> bool:
    term = normalize_spaces(term)
    norm = normalize_text(term)
    target_norm = normalize_text(target)

    if not norm:
        return False

    if STRICT_SEED_QUALITY and has_ocr_noise(term):
        return False

    if norm == target_norm:
        return False

    if norm in BAD_CANDIDATE_TERMS:
        return False

    if len(norm) < 2 or len(norm) > 60:
        return False

    if len(norm.split()) > 5:
        return False

    if re.fullmatch(r"\d+", norm):
        return False

    if re.fullmatch(r"[A-Za-z]+(?:\s+[A-Za-z]+)*", term):
        return False

    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", term):
        return False

    if any(ch in term for ch in "\n\t:;?!()[]{}\"'"):
        return False

    return True


def extract_gold_candidates(row: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    target = get_target_norm(row) or get_target(row)

    seen = set()
    terms: list[str] = []
    details: list[dict[str, Any]] = []

    for item in safe_list(row.get("candidates")):
        if isinstance(item, dict):
            word = normalize_spaces(item.get("word") or item.get("candidate") or "")
            relation = normalize_text(item.get("relation", ""))
            clean_score = item.get("clean_score", item.get("score", 0.0))

            try:
                clean_score_float = float(clean_score or 0.0)
            except Exception:
                clean_score_float = 0.0

            if relation not in ALLOWED_RELATIONS:
                continue

            if clean_score_float < MIN_CANDIDATE_CLEAN_SCORE:
                continue

            candidate_detail = {
                "word": word,
                "relation": item.get("relation", ""),
                "score": item.get("score", None),
                "clean_score": item.get("clean_score", None),
                "source": item.get("source", []),
                "candidate_uid": item.get("candidate_uid", ""),
            }
        else:
            word = normalize_spaces(item)
            candidate_detail = {
                "word": word,
                "relation": "",
                "score": None,
                "clean_score": None,
                "source": [],
                "candidate_uid": "",
            }

        norm = normalize_text(word)
        if not norm or norm in seen:
            continue

        if not is_valid_candidate(word, target):
            continue

        seen.add(norm)
        terms.append(word)
        details.append(candidate_detail)

        if len(terms) >= MAX_GOLD_CANDIDATES:
            break

    return terms, details


# ============================================================
# OUTPUT HELPERS
# ============================================================

def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[WARN] Bad JSON at line {line_no}: {exc}")
                continue

            if isinstance(obj, dict):
                rows.append(obj)

    return rows


def save_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def make_seed_row(
    row: dict[str, Any],
    contexts: list[dict[str, Any]],
    candidates: list[str],
    candidate_details: list[dict[str, Any]],
) -> dict[str, Any]:
    uid = get_uid(row)

    return {
        "uid": uid,
        "sense_uid": normalize_spaces(row.get("sense_uid") or uid),
        "entry_id": get_entry_id(row),
        "target": get_target(row),
        "target_normalized": get_target_norm(row),
        "pos": get_pos(row),
        "sense_label": normalize_spaces(row.get("sense_label") or ""),
        "gloss": get_gloss(row),
        "definition": get_definition(row),
        "definition_source": get_definition(row),
        "good_contexts": contexts,
        "examples": [ctx["text"] for ctx in contexts],
        "gold_candidates": candidates,
        "candidate_details": candidate_details,
        "bad_contexts": [],
        "seed_quality_flags": seed_quality_flags(
            contexts=contexts,
            candidate_details=candidate_details,
            gloss=get_gloss(row),
            definition=get_definition(row),
        ),
        "seed_review_status": "auto_generated_unreviewed",
        "domain": row.get("domain", []),
        "register": row.get("register", ""),
        "source": row.get("source", []),
        "kb_tier": row.get("kb_tier", ""),
        "review_confidence": row.get("review_confidence", ""),
        "source_entry_id": get_entry_id(row),
        "notes": "contextual_seed_v2_balanced_filtered_from_kb_gold_uid",
    }


def seed_quality_score(seed_row: dict[str, Any]) -> tuple[int, int, int, str]:
    """
    Dùng để ưu tiên dòng tốt hơn khi số dòng sạch vượt quá cap/POS.
    Ưu tiên:
    1. nhiều context sạch hơn,
    2. nhiều candidate hơn,
    3. context đầu dài hơn,
    4. uid để tie-break ổn định.
    """
    contexts = seed_row.get("good_contexts", [])
    candidates = seed_row.get("gold_candidates", [])

    first_context = ""
    if contexts and isinstance(contexts[0], dict):
        first_context = normalize_spaces(contexts[0].get("text", ""))

    candidate_details = seed_row.get("candidate_details", [])
    if not isinstance(candidate_details, list):
        candidate_details = []

    strong_candidate_count, source_score_value, avg_clean_score = candidate_source_score(candidate_details)

    # Ưu tiên:
    # 1. candidate từ nguồn mạnh như manual/vicon/visim,
    # 2. tổng điểm nguồn,
    # 3. điểm clean trung bình,
    # 4. nhiều context/candidate,
    # 5. context đầu dài hơn.
    return (
        strong_candidate_count,
        round(source_score_value, 4),
        round(avg_clean_score, 4),
        len(contexts),
        len(candidates),
        len(tokenize(first_context)),
        seed_row.get("uid", ""),
    )


# ============================================================
# MAIN BUILD
# ============================================================

def build_contextual_seed() -> dict[str, Any]:
    input_path = Path(INPUT_KB_FILE)
    output_seed_path = Path(OUTPUT_SEED_FILE)
    report_path = Path(REPORT_FILE)

    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy input file: {input_path}")

    rng = random.Random(RANDOM_SEED)

    print("=" * 80)
    print("BUILD CONTEXTUAL GOLD SEED")
    print("=" * 80)
    print("Input :", input_path)
    print("Output:", output_seed_path)
    print("Report:", report_path)
    print("Use adv:", USE_ADV)
    print("Final seed per POS:", FINAL_SEED_PER_POS)
    print("Allowed KB tiers   :", sorted(ALLOWED_KB_TIERS))

    rows = load_jsonl(input_path)

    eligible_by_pos: dict[str, list[dict[str, Any]]] = defaultdict(list)

    skipped_rows = Counter()
    skipped_contexts = Counter()
    raw_pos_counter = Counter()
    eligible_pos_counter = Counter()

    for row in rows:
        target = get_target(row)
        target_norm = get_target_norm(row)
        pos = get_pos(row)
        uid = get_uid(row)

        raw_pos_counter[pos] += 1

        if not uid:
            skipped_rows["missing_uid"] += 1
            continue

        if not target or not target_norm:
            skipped_rows["missing_target"] += 1
            continue

        if pos not in VALID_POS:
            skipped_rows["invalid_pos"] += 1
            continue

        tier = get_kb_tier(row)
        if tier not in ALLOWED_KB_TIERS:
            skipped_rows["tier_not_allowed"] += 1
            continue

        if pos == "adverb":
            pos = "adv"

        if pos == "adv" and not USE_ADV:
            skipped_rows["skip_adv_for_balance"] += 1
            continue

        if pos not in FINAL_SEED_PER_POS or FINAL_SEED_PER_POS.get(pos, 0) <= 0:
            skipped_rows["pos_not_selected"] += 1
            continue

        if not get_gloss(row) and not get_definition(row):
            skipped_rows["missing_gloss_definition"] += 1
            continue

        if STRICT_SEED_QUALITY:
            gloss_reason = gloss_quality_reason(get_gloss(row), get_definition(row))
            if gloss_reason:
                skipped_rows[f"gloss_quality:{gloss_reason}"] += 1
                continue

        contexts = extract_clean_contexts(row, skipped_contexts)
        if not contexts:
            skipped_rows["no_clean_context"] += 1
            continue

        candidates, candidate_details = extract_gold_candidates(row)

        if len(candidates) < MIN_GOLD_CANDIDATES:
            skipped_rows["not_enough_gold_candidates"] += 1
            continue

        seed_row = make_seed_row(
            row=row,
            contexts=contexts,
            candidates=candidates,
            candidate_details=candidate_details,
        )

        # Chuẩn hóa lại POS trong output nếu input là adverb.
        seed_row["pos"] = pos

        eligible_by_pos[pos].append(seed_row)
        eligible_pos_counter[pos] += 1

    selected_by_pos: dict[str, list[dict[str, Any]]] = {}
    cap_skipped_by_pos: dict[str, int] = {}

    for pos, items in eligible_by_pos.items():
        items = list(items)

        # Shuffle nhẹ trước để tránh thiên lệch thứ tự file, sau đó sort theo chất lượng.
        rng.shuffle(items)
        items.sort(key=seed_quality_score, reverse=True)

        cap = FINAL_SEED_PER_POS.get(pos, 0)
        selected = items[:cap]

        selected_by_pos[pos] = selected
        cap_skipped_by_pos[pos] = max(0, len(items) - len(selected))

    out_rows: list[dict[str, Any]] = []

    for pos in ["noun", "verb", "adj", "adv"]:
        out_rows.extend(selected_by_pos.get(pos, []))

    # Shuffle cuối để file output không bị gom toàn noun rồi verb rồi adj.
    rng.shuffle(out_rows)

    pos_counter = Counter(row.get("pos", "unknown") for row in out_rows)

    for pos, skipped_count in cap_skipped_by_pos.items():
        if skipped_count:
            skipped_rows[f"cap_{pos}"] += skipped_count

    save_jsonl(out_rows, output_seed_path)

    report = {
        "input_file": str(input_path),
        "output_file": str(output_seed_path),
        "rows_before": len(rows),
        "rows_after": len(out_rows),
        "kept_ratio": round(len(out_rows) / max(1, len(rows)), 6),
        "config": {
            "random_seed": RANDOM_SEED,
            "use_adv": USE_ADV,
            "allowed_kb_tiers": sorted(ALLOWED_KB_TIERS),
            "strict_seed_quality": STRICT_SEED_QUALITY,
            "final_seed_per_pos": FINAL_SEED_PER_POS,
            "min_context_words": MIN_CONTEXT_WORDS,
            "min_context_chars": MIN_CONTEXT_CHARS,
            "max_context_chars": MAX_CONTEXT_CHARS,
            "max_contexts_per_row": MAX_CONTEXTS_PER_ROW,
            "min_gold_candidates": MIN_GOLD_CANDIDATES,
            "max_gold_candidates": MAX_GOLD_CANDIDATES,
            "min_candidate_clean_score": MIN_CANDIDATE_CLEAN_SCORE,
        },
        "raw_pos_counts": dict(raw_pos_counter),
        "eligible_pos_counts_before_cap": dict(eligible_pos_counter),
        "selected_pos_counts": dict(pos_counter),
        "cap_skipped_by_pos": cap_skipped_by_pos,
        "skipped_rows": dict(skipped_rows),
        "skipped_contexts": dict(skipped_contexts),
        "preview": out_rows[:5],
        "note": (
            "Script chỉ tạo một file gold seed cuối. "
            "Dữ liệu được lọc theo tier, context, gloss và candidate; sau đó chọn tối đa "
            "700 noun, 700 verb, 700 adj theo điểm chất lượng."
        ),
    }

    save_json(report, report_path)

    print("\nDONE")
    print("Rows:", len(rows), "->", len(out_rows))
    print("Raw POS counts:", dict(raw_pos_counter))
    print("Eligible POS before cap:", dict(eligible_pos_counter))
    print("Selected POS counts:", dict(pos_counter))
    print("Cap skipped by POS:", cap_skipped_by_pos)
    print("Skipped rows:", dict(skipped_rows))
    print("Skipped contexts:", dict(skipped_contexts))
    print("Report:", report_path)

    return report


if __name__ == "__main__":
    build_contextual_seed()