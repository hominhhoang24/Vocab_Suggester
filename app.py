from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

from flask import Flask, flash, redirect, render_template, request, url_for

try:
    from sentence_transformers.cross_encoder import CrossEncoder
except Exception:
    CrossEncoder = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None


# CONFIG
if load_dotenv is not None:
    load_dotenv()

POOL_FILE = os.getenv("KB_FILE", "data/final/kb_gold_uid.jsonl").strip()
TASKB_CANDIDATE_FILE = os.getenv(
    "TASKB_CANDIDATE_FILE",
    "data/taskB/taskB_ranking_all.jsonl",
).strip()

# Runtime KB chỉ dùng các sense đã lọc tốt hơn để đồng bộ với Task A/Task B.
ALLOWED_KB_TIERS = {"gold", "silver"}

TASK_A_MODEL_PATH = os.getenv(
    "TASK_A_MODEL_PATH",
    "models/taskA_vietnamese_reranker",
).strip()

TASK_B_MODEL_PATH = os.getenv(
    "TASK_B_MODEL_PATH",
    "models/taskB_vietnamese_reranker",
).strip()

TOP_CANDIDATES = 120
DEFAULT_TOP_N = 5
MAX_TOP_N = 20

SYNONYM_EXPAND_HOPS = 1
MAX_DIRECT_TERMS = 60
MAX_SECOND_HOP_SEEDS = 30
MAX_SECOND_HOP_TERMS_PER_SEED = 25
MAX_EXPANDED_TERMS = 200
MIN_SECOND_HOP_CONTEXT_SCORE = 0.35

MAX_LENGTH_A = 512
MAX_LENGTH_B = 512

BATCH_SIZE_A = 16
BATCH_SIZE_B = 16

RETRIEVAL_WEIGHT = 0.005

MIN_RERANKER_SCORE = 0.08
MAX_SCORE_GAP_FROM_TOP = None
MIN_RESULTS_TO_SHOW = 1

MIN_PRIMARY_CANDIDATES = 8
MAX_PRIMARY_DIRECT_TERMS = 60
MAX_FALLBACK_DIRECT_TERMS = 50
MAX_FALLBACK_OTHER_POS_TERMS = 25
MAX_RUNTIME_CANDIDATE_TERMS = 90

ENABLE_RUNTIME_2HOP = False
MIN_CANDIDATES_BEFORE_2HOP = 8
MAX_RUNTIME_2HOP_TERMS = 35

MIN_SCORE_BY_SOURCE = {
    "gold_seed_sense": 0.08,
    "gold_seed_target_pos": 0.10,
    "gold_seed_target": 0.12,
    "llm_api": -0.20,
    "unknown": 0.12,
}

RELAXED_MIN_RERANKER_SCORE = -0.20
MIN_GOOD_RESULTS_BEFORE_RELAX = DEFAULT_TOP_N

RELAXED_FILL_SOURCES = {"gold_seed_sense", "gold_seed_target_pos", "gold_seed_target", "llm_api"}

ENABLE_LLM_API_FALLBACK = os.getenv(
    "ENABLE_LLM_API_FALLBACK",
    "1",
).strip() not in {"0", "false", "False", "no", "NO"}
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_CANDIDATE_MODEL = os.getenv("GEMINI_CANDIDATE_MODEL", "gemini-2.0-flash").strip()

GEMINI_FALLBACK_MODELS = list(dict.fromkeys([
    GEMINI_CANDIDATE_MODEL,
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]))

MAX_LLM_CANDIDATES = 10
MIN_LLM_CONFIDENCE = 0.60
LLM_TRIGGER_MIN_RESULTS = DEFAULT_TOP_N
LLM_TRIGGER_TOP_SCORE = 0.25

# Gọi Gemini sớm khi candidate từ gold seed còn ít.
# Ví dụ: target có ít ứng viên trong gold seed, Gemini sẽ bổ sung ứng viên hợp ngữ cảnh hơn.
LLM_TRIGGER_CANDIDATE_POOL_SIZE = 8

LLM_RETRIEVAL_SCORE = 7.0

LLM_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "term": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["term", "confidence"],
            },
        }
    },
    "required": ["candidates"],
}

MAX_CONTEXT_CHARS = 700
MAX_GLOSS_CHARS = 500

BAD_CANDIDATE_TERMS_GLOBAL = {
    "là", "mà", "ở", "và", "thì", "bị", "được", "có", "không",
    "vào", "ra", "lên", "xuống", "qua", "lại", "đi", "đến", "tới",
    "này", "kia", "đó", "ấy", "gì", "nào", "sao", "vậy", "thế",
    "ờ", "ừ", "à", "ờ ờ", "ừ ừ", "à à",
}


# FLASK APP
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-for-local-demo")


# TEXT UTILS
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
        "d.": "noun",
        "dt.": "noun",

        "v": "verb",
        "verb": "verb",
        "động từ": "verb",
        "đgt": "verb",
        "đg": "verb",
        "đgt.": "verb",
        "đg.": "verb",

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

        "any": "any",
        "": "any",
    }

    return mapping.get(pos, pos or "any")


def shorten_text(text: Any, max_chars: int) -> str:
    text = normalize_spaces(text)

    if len(text) > max_chars:
        return text[:max_chars].rstrip()

    return text


TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: Any) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


# KB HELPERS
def get_uid(row: dict[str, Any] | None) -> str:
    return normalize_spaces((row or {}).get("uid", ""))


def get_entry_id(row: dict[str, Any] | None) -> str:
    return normalize_spaces((row or {}).get("entry_id", ""))


def get_target(row: dict[str, Any] | None) -> str:
    return normalize_spaces((row or {}).get("target", ""))


def get_target_norm(row: dict[str, Any] | None) -> str:
    row = row or {}

    return normalize_text(
        row.get("target_normalized")
        or row.get("target")
        or ""
    )


def get_pos_norm(row: dict[str, Any] | None) -> str:
    return normalize_pos((row or {}).get("pos", ""))


def get_kb_tier(row: dict[str, Any] | None) -> str:
    row = row or {}
    return normalize_text(row.get("kb_tier", "") or row.get("tier", ""))


def infer_pos_from_row_identifiers(row: dict[str, Any] | None) -> str:
    """
    Một số row trong KB có field pos bị lệch, nhưng uid/entry_id vẫn mang marker
    như *_noun_sense_*, *_verb_sense_*. Dùng marker này như lớp kiểm tra phụ
    để tránh case hay/adj bị chọn nhầm UID hay_noun_sense_...
    """
    row = row or {}
    text = normalize_text(f"{row.get('uid', '')} {row.get('entry_id', '')}")

    if "_noun_" in text or " noun " in text or "_n_" in text:
        return "noun"
    if "_verb_" in text or " verb " in text or "_v_" in text:
        return "verb"
    if "_adj_" in text or " adjective " in text or "_a_" in text:
        return "adj"
    if "_adv_" in text or " adverb " in text or "_r_" in text:
        return "adv"

    return "any"


def row_matches_requested_pos(row: dict[str, Any] | None, requested_pos: str) -> bool:
    requested_pos = normalize_pos(requested_pos)

    if requested_pos == "any":
        return True

    field_pos = get_pos_norm(row)
    id_pos = infer_pos_from_row_identifiers(row)

    if id_pos != "any" and id_pos != requested_pos:
        return False

    if field_pos == requested_pos:
        return True

    if field_pos == "any" and id_pos == requested_pos:
        return True

    return False


def get_source(row: dict[str, Any] | None) -> str:
    row = row or {}

    source = (
        row.get("sources")
        or row.get("source")
        or row.get("kb_sources")
        or row.get("origin")
        or "UNKNOWN"
    )

    if isinstance(source, list):
        return ", ".join(str(x) for x in source)

    return str(source)


def get_sense_gloss(row: dict[str, Any] | None) -> str:
    row = row or {}

    uid = get_uid(row)
    try:
        clean_gloss = TASKB_UID_TO_CLEAN_GLOSS.get(uid, "")
    except NameError:
        clean_gloss = ""

    return (
        normalize_spaces(clean_gloss)
        or normalize_spaces(row.get("sense_gloss", ""))
        or normalize_spaces(row.get("selected_gloss", ""))
        or normalize_spaces(row.get("gloss", ""))
        or normalize_spaces(row.get("definition_source", ""))
        or ""
    )


def has_vietnamese_signal(text: Any) -> bool:
    text = normalize_spaces(text)

    return bool(re.search(
        r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ"
        r"ìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
        r"ùúụủũưừứựửữỳýỵỷỹđ"
        r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄ"
        r"ÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠ"
        r"ÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]",
        text,
    ))


def is_bad_substitute_candidate(
    candidate: Any,
    target: Any,
    pos: str = "any",
) -> bool:
    cand_raw = normalize_spaces(candidate)
    cand = normalize_text(cand_raw)
    tgt = normalize_text(target)
    pos = normalize_pos(pos)

    if not cand or not tgt:
        return True

    if cand == tgt:
        return True

    if cand in BAD_CANDIDATE_TERMS_GLOBAL:
        return True

    parts = cand.split()

    if len(parts) >= 2 and all(p == tgt for p in parts):
        return True

    if cand.startswith(tgt + " ") or cand.endswith(" " + tgt):
        return True

    if len(parts) > 5:
        return True

    if len(cand) < 2:
        return True

    if re.fullmatch(r"[A-Za-z]+(?:\s+[A-Za-z]+)*", cand_raw):
        return True

    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", cand_raw):
        return True

    bad_chars = ["\n", "\t", ":", ";", "?", "!", "(", ")", "[", "]", "{", "}", '"', "'"]
    if any(ch in cand_raw for ch in bad_chars):
        return True

    if "đỉnh của" in cand or "của chóp" in cand or "của nóc" in cand:
        return True

    if cand.startswith((
        "rất ", "quá ", "cực ", "siêu ", "hơi ", "khá ",
        "vô cùng ", "cực kỳ ", "cực kì ",
    )):
        return True

    if cand.startswith(("không ", "chưa ")) and pos not in {"adj", "adv"}:
        return True

    if pos in {"verb", "adj", "adv"} and cand.startswith((
        "sự ", "việc ", "cuộc ", "mức độ ", "tình trạng ", "trạng thái "
    )):
        return True

    noisy = {
        "hây", "hảy", "hấy",
        "đệp", "xình",
        "gioi", "giọi", "giồi", "giổi", "giỗi", "giối", "giội",
        "tót", "tột", "tớt",
        "thuổng", "thướng",
        "phảng", "phạng", "thảng", "thạnh", "thặng",
        "ờ", "ờ ờ", "ừ", "ừ ừ", "à", "à à",
    }

    return cand in noisy


# JSON LOADERS
def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except Exception as e:
                print(f"[WARN] Bad JSON at {path}:{line_no}: {e}")

    return rows


def load_json(path: str | Path) -> Any:
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# TASK B GOLD-SEED CANDIDATE INDEX
def get_taskb_uid(row: dict[str, Any] | None) -> str:
    row = row or {}
    return normalize_spaces(
        row.get("selected_sense_uid", "")
        or row.get("gold_sense_uid", "")
        or row.get("taskA_gold_uid", "")
        or row.get("source_uid", "")
        or row.get("uid", "")
    )


def get_taskb_candidate_terms(row: dict[str, Any]) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()

    candidate_items = row.get("candidate_pool") or row.get("candidates") or []
    if not isinstance(candidate_items, list):
        candidate_items = []

    for item in candidate_items:
        if not isinstance(item, dict):
            continue

        try:
            label = int(item.get("label", 0))
        except Exception:
            label = 0

        if label != 1:
            continue

        term = normalize_spaces(item.get("candidate", ""))
        term_norm = normalize_text(term)

        if not term_norm or term_norm in seen:
            continue

        seen.add(term_norm)
        terms.append(term)

    # Fallback cho các phiên bản gold seed có positives riêng.
    for term in row.get("positives", []) or []:
        term = normalize_spaces(term)
        term_norm = normalize_text(term)

        if not term_norm or term_norm in seen:
            continue

        seen.add(term_norm)
        terms.append(term)

    return terms


def add_candidate_terms(
    index: dict[Any, list[str]],
    key: Any,
    terms: list[str],
) -> None:
    if key is None:
        return

    bucket = index.setdefault(key, [])
    seen = {normalize_text(x) for x in bucket}

    for term in terms:
        term = normalize_spaces(term)
        term_norm = normalize_text(term)

        if not term_norm or term_norm in seen:
            continue

        seen.add(term_norm)
        bucket.append(term)


def build_taskb_candidate_indexes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    uid_to_terms: dict[str, list[str]] = {}
    target_pos_to_terms: dict[tuple[str, str], list[str]] = {}
    target_to_terms: dict[str, list[str]] = {}
    uid_to_clean_gloss: dict[str, str] = {}
    uid_to_clean_pos: dict[str, str] = {}

    total_positive_terms = 0

    for row in rows:
        uid = get_taskb_uid(row)
        target_norm = normalize_text(row.get("target_normalized", "") or row.get("target", ""))
        pos = normalize_pos(row.get("pos", ""))
        gloss = normalize_spaces(row.get("sense_gloss", "") or row.get("selected_gloss", "") or "")
        terms = get_taskb_candidate_terms(row)

        if uid and gloss:
            uid_to_clean_gloss.setdefault(uid, gloss)

        if uid and pos:
            uid_to_clean_pos.setdefault(uid, pos)

        if not terms:
            continue

        total_positive_terms += len(terms)

        if uid:
            add_candidate_terms(uid_to_terms, uid, terms)

        if target_norm:
            add_candidate_terms(target_to_terms, target_norm, terms)

            if pos and pos != "any":
                add_candidate_terms(target_pos_to_terms, (target_norm, pos), terms)

    return {
        "uid_to_terms": uid_to_terms,
        "target_pos_to_terms": target_pos_to_terms,
        "target_to_terms": target_to_terms,
        "uid_to_clean_gloss": uid_to_clean_gloss,
        "uid_to_clean_pos": uid_to_clean_pos,
        "stats": {
            "rows": len(rows),
            "uid_count": len(uid_to_terms),
            "target_pos_count": len(target_pos_to_terms),
            "target_count": len(target_to_terms),
            "positive_term_count": total_positive_terms,
        },
    }


# LOAD KB
print("Loading lexical KB...")

if not Path(POOL_FILE).exists():
    raise FileNotFoundError(f"Không tìm thấy KB file: {POOL_FILE}")

KB_ROWS_RAW = load_jsonl(POOL_FILE)
KB_ROWS: list[dict[str, Any]] = []
KB_FILTER_STATS = Counter()

for row in KB_ROWS_RAW:
    tier = get_kb_tier(row)
    KB_FILTER_STATS["seen"] += 1

    if tier not in ALLOWED_KB_TIERS:
        KB_FILTER_STATS["tier_not_allowed"] += 1
        continue

    KB_ROWS.append(row)
    KB_FILTER_STATS["kept"] += 1

UID_TO_ROW: dict[str, dict[str, Any]] = {}
TARGET_INDEX: dict[str, list[dict[str, Any]]] = {}
POS_VALUES = set()

for row in KB_ROWS:
    uid = get_uid(row)

    if uid:
        UID_TO_ROW[uid] = row

    target_norm = get_target_norm(row)

    if target_norm:
        TARGET_INDEX.setdefault(target_norm, []).append(row)

    pos = get_pos_norm(row)

    if pos:
        POS_VALUES.add(pos)

print("KB rows raw:", len(KB_ROWS_RAW))
print("KB rows kept:", len(KB_ROWS))
print("KB filter stats:", dict(KB_FILTER_STATS))
print("UID entries:", len(UID_TO_ROW))
print("Targets:", len(TARGET_INDEX))
print("POS values:", sorted(list(POS_VALUES))[:20])


# LOAD TASK B GOLD-SEED CANDIDATES
print("Loading Task B gold-seed candidates...")

TASKB_ROWS: list[dict[str, Any]] = []
TASKB_UID_TO_TERMS: dict[str, list[str]] = {}
TASKB_TARGET_POS_TO_TERMS: dict[tuple[str, str], list[str]] = {}
TASKB_TARGET_TO_TERMS: dict[str, list[str]] = {}
TASKB_UID_TO_CLEAN_GLOSS: dict[str, str] = {}
TASKB_UID_TO_CLEAN_POS: dict[str, str] = {}
TASKB_CANDIDATE_STATS: dict[str, Any] = {}

if Path(TASKB_CANDIDATE_FILE).exists():
    TASKB_ROWS = load_jsonl(TASKB_CANDIDATE_FILE)
    taskb_indexes = build_taskb_candidate_indexes(TASKB_ROWS)

    TASKB_UID_TO_TERMS = taskb_indexes["uid_to_terms"]
    TASKB_TARGET_POS_TO_TERMS = taskb_indexes["target_pos_to_terms"]
    TASKB_TARGET_TO_TERMS = taskb_indexes["target_to_terms"]
    TASKB_UID_TO_CLEAN_GLOSS = taskb_indexes["uid_to_clean_gloss"]
    TASKB_UID_TO_CLEAN_POS = taskb_indexes["uid_to_clean_pos"]
    TASKB_CANDIDATE_STATS = taskb_indexes["stats"]

    print("TaskB candidate file:", TASKB_CANDIDATE_FILE)
    print("TaskB candidate stats:", TASKB_CANDIDATE_STATS)
else:
    print("[WARN] TaskB candidate file not found:", TASKB_CANDIDATE_FILE)


# Compatibility placeholders: app runtime không dùng synonym nữa.
SYNONYM_INDEX: dict[str, Any] = {}
PRIMARY_SYNONYM_INDEX: dict[str, Any] = {}
FALLBACK_SYNONYM_INDEX: dict[str, Any] = {}


# LOAD LLM API CLIENT
GEMINI_CLIENT = None

if ENABLE_LLM_API_FALLBACK:
    if not GEMINI_API_KEY:
        print("[WARN] ENABLE_LLM_API_FALLBACK=1 nhưng chưa có GEMINI_API_KEY. LLM fallback sẽ bị tắt.")
    elif genai is None:
        print("[WARN] Chưa cài package google-genai. Chạy: pip install google-genai python-dotenv. LLM fallback sẽ bị tắt.")
    else:
        GEMINI_CLIENT = genai.Client(api_key=GEMINI_API_KEY)
        print("Gemini LLM fallback enabled. Models:", GEMINI_FALLBACK_MODELS)


# LOAD MODELS
TASK_A_RERANKER = None
TASK_B_RERANKER = None

if CrossEncoder is None:
    print("[WARN] sentence-transformers is not installed. App will use lexical fallback.")
else:
    if Path(TASK_A_MODEL_PATH).exists():
        print("Loading Task A sense reranker...")
        TASK_A_RERANKER = CrossEncoder(
            TASK_A_MODEL_PATH,
            max_length=MAX_LENGTH_A,
        )
        TASK_A_RERANKER.tokenizer.model_max_length = MAX_LENGTH_A
        print("Task A model loaded:", TASK_A_MODEL_PATH)
    else:
        print("[WARN] Task A model not found. Sense selection uses lexical fallback.")
        print("[WARN] TASK_A_MODEL_PATH:", TASK_A_MODEL_PATH)

    if Path(TASK_B_MODEL_PATH).exists():
        print("Loading Task B substitute reranker...")
        TASK_B_RERANKER = CrossEncoder(
            TASK_B_MODEL_PATH,
            max_length=MAX_LENGTH_B,
        )
        TASK_B_RERANKER.tokenizer.model_max_length = MAX_LENGTH_B
        print("Task B model loaded:", TASK_B_MODEL_PATH)
    else:
        print("[WARN] Task B model not found. Candidate ranking uses lexical fallback.")
        print("[WARN] TASK_B_MODEL_PATH:", TASK_B_MODEL_PATH)


# TASK A - SENSE SELECTION
def lexical_score(context: Any, row: dict[str, Any]) -> float:
    query_tokens = tokenize(context)

    doc_text = (
        f"{get_target(row)} "
        f"{get_pos_norm(row)} "
        f"{get_sense_gloss(row)} "
        f"{normalize_spaces(row.get('definition_source', ''))}"
    )

    doc_tokens = tokenize(doc_text)

    if not query_tokens or not doc_tokens:
        return 0.0

    tf = Counter(doc_tokens)

    score = 0.0

    for term in query_tokens:
        freq = tf.get(term, 0)

        if freq:
            score += 1.0 + min(freq, 3) * 0.25

    return float(score)


def build_taskA_text_a(context: str, target: str) -> str:
    context = shorten_text(context, MAX_CONTEXT_CHARS)
    target = normalize_spaces(target)

    return (
        "Nhiệm vụ: chọn nghĩa đúng của từ mục tiêu trong ngữ cảnh tiếng Việt.\n"
        f"Câu: {context}\n"
        f"Từ mục tiêu: {target}\n"
        "Tiêu chí: nghĩa được chọn phải khớp với cách dùng của từ mục tiêu trong câu."
    )


def build_taskA_text_b(row: dict[str, Any]) -> str:
    return (
        f"Từ: {get_target(row)}\n"
        f"Từ loại: {get_pos_norm(row)}\n"
        f"Nghĩa ứng viên: {shorten_text(get_sense_gloss(row), MAX_GLOSS_CHARS)}"
    )


def make_runtime_default_sense(
    context: str,
    target_hint: str,
    pos_filter: str = "any",
) -> dict[str, Any]:
    """
    Sense giả dùng khi KB không có sense đúng POS cho target.

    Tránh lỗi nghiêm trọng: user chọn adj nhưng KB chỉ có noun/verb,
    Task A lại chọn nhầm nghĩa khác, ví dụ:
    - context: "Bộ phim này rất hay..."
    - target: "hay", pos_filter=adj
    - KB chọn nhầm gloss noun/verb "Biết là có điều..."

    Với lexical substitution, gloss sai làm TaskB rerank sai. Khi không có
    sense đúng POS, dùng gloss ngữ cảnh trung tính tốt hơn dùng nhầm sense.
    """
    context = shorten_text(context, MAX_CONTEXT_CHARS)
    target_hint = normalize_spaces(target_hint)
    target_norm = normalize_text(target_hint)
    pos = normalize_pos(pos_filter)

    gloss = (
        f"Từ/cụm từ '{target_hint}' được dùng trong câu: {context}. "
        "Ứng viên thay thế phải gần nghĩa với từ mục tiêu trong đúng ngữ cảnh này, "
        "cùng vai trò ngữ pháp và làm câu sau khi thay vẫn tự nhiên."
    )

    return {
        "uid": f"runtime_contextual_default__{target_norm}",
        "entry_id": f"runtime_contextual_default__{target_norm}",
        "target": target_hint,
        "target_normalized": target_norm,
        "pos": pos if pos != "any" else "",
        "sense_gloss": gloss,
        "selected_gloss": gloss,
        "gloss": gloss,
        "definition_source": gloss,
        "source": "runtime_contextual_default",
        "_taskA_score": None,
        "_is_runtime_default_sense": True,
    }


def select_source_sense(
    context: str,
    target_hint: str = "",
    pos_filter: str = "any",
) -> dict[str, Any] | None:
    context = normalize_spaces(context)
    target_hint = normalize_spaces(target_hint)
    target_hint_norm = normalize_text(target_hint)
    pos_filter = normalize_pos(pos_filter)

    if not target_hint_norm:
        return None

    source_rows = TARGET_INDEX.get(target_hint_norm, [])

    if not source_rows:
        return None

    filtered_rows = source_rows

    if pos_filter and pos_filter != "any":
        pos_filtered = [
            row for row in source_rows
            if row_matches_requested_pos(row, pos_filter)
        ]

        if not pos_filtered:
            print(
                f"[WARN] No KB sense with requested POS for target='{target_hint_norm}', "
                f"pos='{pos_filter}'. Use runtime contextual default sense."
            )
            return None

        filtered_rows = pos_filtered

    if not filtered_rows:
        return None

    if TASK_A_RERANKER is None or len(filtered_rows) == 1:
        best_row = sorted(
            filtered_rows,
            key=lambda row: lexical_score(context, row),
            reverse=True,
        )[0]
        best_row = dict(best_row)

        if pos_filter != "any" and not row_matches_requested_pos(best_row, pos_filter):
            print(
                f"[WARN] Lexical fallback selected POS-inconsistent sense for target='{target_hint_norm}', "
                f"requested_pos='{pos_filter}', uid='{get_uid(best_row)}'. Use runtime contextual default sense."
            )
            return None

        best_row["_taskA_score"] = None
        return best_row

    text_a = build_taskA_text_a(context, target_hint)

    pairs = [
        [text_a, build_taskA_text_b(row)]
        for row in filtered_rows
    ]

    scores = TASK_A_RERANKER.predict(
        pairs,
        batch_size=BATCH_SIZE_A,
        show_progress_bar=False,
    )

    ranked = sorted(
        zip(filtered_rows, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )

    best_row, best_score = ranked[0]
    best_row = dict(best_row)

    if pos_filter != "any" and not row_matches_requested_pos(best_row, pos_filter):
        print(
            f"[WARN] TaskA selected POS-inconsistent sense for target='{target_hint_norm}', "
            f"requested_pos='{pos_filter}', uid='{get_uid(best_row)}'. Use runtime contextual default sense."
        )
        return None

    best_row["_taskA_score"] = float(best_score)

    return best_row


# CANDIDATE RETRIEVAL
CandidateItem = tuple[dict[str, Any], float, str]

def get_synonym_terms_direct_from_index(
    synonym_index: dict[str, Any],
    target_norm: str,
    pos_filter: str,
    include_other_pos: bool = False,
) -> list[str]:
    """
    Lấy synonym trực tiếp từ một index.
    include_other_pos=False: chỉ lấy đúng POS nếu có.
    include_other_pos=True: lấy thêm các POS khác của cùng target.
    """
    target_norm = normalize_text(target_norm)
    pos_filter = normalize_pos(pos_filter)

    entry = synonym_index.get(target_norm)
    if not entry:
        return []

    terms: list[str] = []

    if isinstance(entry, dict):
        if pos_filter and pos_filter != "any":
            terms.extend(entry.get(pos_filter, []))

            if include_other_pos:
                for raw_pos, value in entry.items():
                    if normalize_pos(raw_pos) == pos_filter:
                        continue
                    if isinstance(value, list):
                        terms.extend(value)
        else:
            for value in entry.values():
                if isinstance(value, list):
                    terms.extend(value)
    elif isinstance(entry, list):
        terms.extend(entry)

    clean_terms: list[str] = []
    seen: set[str] = set()

    for term in terms:
        term = normalize_spaces(term)
        term_norm = normalize_text(term)

        if not term_norm:
            continue

        if term_norm in seen:
            continue

        seen.add(term_norm)
        clean_terms.append(term)

    return clean_terms


def get_synonym_terms_direct(target_norm: str, pos_filter: str) -> list[str]:
    """
    Backward-compatible helper; runtime hiện không dùng synonym.
    """
    return get_synonym_terms_direct_from_index(
        synonym_index=FALLBACK_SYNONYM_INDEX,
        target_norm=target_norm,
        pos_filter=pos_filter,
        include_other_pos=False,
    )


def term_context_score(
    term: str,
    context: str,
    source_sense: dict[str, Any] | None,
    pos_filter: str,
) -> float:
    """
    Lọc candidate 2-hop theo ngữ cảnh trước khi đưa sang Task B.
    Score này chỉ dùng để chặn mở rộng quá loãng; Task B vẫn là reranker cuối.
    """
    term = normalize_spaces(term)
    term_norm = normalize_text(term)
    context = normalize_spaces(context)
    pos_filter = normalize_pos(pos_filter)

    if not term_norm:
        return 0.0

    source_gloss = get_sense_gloss(source_sense)
    source_pos = get_pos_norm(source_sense) if source_sense else "any"

    score = 0.0

    if term_norm in normalize_text(context):
        score += 1.0

    if source_gloss and term_norm in normalize_text(source_gloss):
        score += 0.8

    kb_rows = TARGET_INDEX.get(term_norm, [])

    if kb_rows:
        best_row_score = 0.0

        for row in kb_rows:
            row_pos = get_pos_norm(row)

            if pos_filter != "any" and row_pos != pos_filter:
                continue

            row_score = 0.0
            row_score += lexical_score(context, row)

            if source_gloss:
                row_score += 0.5 * lexical_score(source_gloss, row)

            if source_pos != "any" and row_pos == source_pos:
                row_score += 0.25

            best_row_score = max(best_row_score, row_score)

        score += best_row_score
    else:
        term_tokens = set(tokenize(term))
        ctx_tokens = set(tokenize(context))
        gloss_tokens = set(tokenize(source_gloss)) if source_gloss else set()

        if term_tokens:
            overlap = len(term_tokens & (ctx_tokens | gloss_tokens)) / max(1, len(term_tokens))
            score += overlap

    return float(score)


def get_source_aware_terms(
    target_norm: str,
    pos_filter: str,
    context: str = "",
    source_sense: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """
    Runtime candidate retrieval từ gold seed đã build Task B.

    Ưu tiên:
    1. Candidate theo selected_uid do Task A chọn.
    2. Candidate theo target + POS.
    3. Candidate theo target nếu không đủ.

    Không dùng file synonym riêng.
    """
    target_norm = normalize_text(target_norm)
    pos_filter = normalize_pos(pos_filter)

    out: list[dict[str, str]] = []
    seen: set[str] = set()

    def add_terms(terms: list[str], source: str, limit: int | None = None) -> None:
        count = 0

        for term in terms:
            term = normalize_spaces(term)
            term_norm = normalize_text(term)

            if not term_norm:
                continue

            if term_norm == target_norm:
                continue

            if term_norm in seen:
                continue

            if is_bad_substitute_candidate(term, target_norm, pos_filter):
                continue

            seen.add(term_norm)
            out.append({"term": term, "source": source})
            count += 1

            if limit is not None and count >= limit:
                break

            if len(out) >= MAX_RUNTIME_CANDIDATE_TERMS:
                break

    selected_uid = get_uid(source_sense) if source_sense else ""
    selected_pos = get_pos_norm(source_sense) if source_sense else "any"

    if selected_uid:
        add_terms(
            TASKB_UID_TO_TERMS.get(selected_uid, []),
            "gold_seed_sense",
            MAX_RUNTIME_CANDIDATE_TERMS,
        )

    effective_pos = pos_filter
    if effective_pos == "any" and selected_pos != "any":
        effective_pos = selected_pos

    if len(out) < MIN_PRIMARY_CANDIDATES and target_norm and effective_pos != "any":
        add_terms(
            TASKB_TARGET_POS_TO_TERMS.get((target_norm, effective_pos), []),
            "gold_seed_target_pos",
            MAX_RUNTIME_CANDIDATE_TERMS,
        )

    if len(out) < MIN_PRIMARY_CANDIDATES and target_norm:
        add_terms(
            TASKB_TARGET_TO_TERMS.get(target_norm, []),
            "gold_seed_target",
            MAX_RUNTIME_CANDIDATE_TERMS,
        )

    return out[:MAX_RUNTIME_CANDIDATE_TERMS]


def make_candidate_row(
    term: str,
    target_hint: str,
    pos: str,
    candidate_source: str,
) -> dict[str, Any]:
    term = normalize_spaces(term)
    term_norm = normalize_text(term)
    pos = normalize_pos(pos)

    return {
        "uid": f"pseudo__{candidate_source}__{term_norm}",
        "entry_id": f"pseudo__{candidate_source}__{term_norm}",
        "target": term,
        "target_normalized": term_norm,
        "pos": pos if pos != "any" else "",
        "gloss": f"Ứng viên thay thế cho '{target_hint}' từ nguồn {candidate_source}.",
        "definition_source": (
            f"Ứng viên được lấy từ nguồn {candidate_source}; "
            f"kết quả cuối được Task B rerank theo ngữ cảnh."
        ),
        "source": candidate_source,
        "_candidate_source": candidate_source,
    }


def retrieve_candidates(
    context: str,
    target_hint: str = "",
    pos_filter: str = "any",
    limit: int = TOP_CANDIDATES,
) -> tuple[list[CandidateItem], dict[str, Any] | None]:
    context = normalize_spaces(context)
    target_hint = normalize_spaces(target_hint)

    target_hint_norm = normalize_text(target_hint)
    pos_filter = normalize_pos(pos_filter)

    if not target_hint_norm:
        return [], None

    source_sense = select_source_sense(
        context=context,
        target_hint=target_hint,
        pos_filter=pos_filter,
    )

    if source_sense is None:
        source_sense = make_runtime_default_sense(
            context=context,
            target_hint=target_hint,
            pos_filter=pos_filter,
        )

    source_pos = get_pos_norm(source_sense) if source_sense else "any"
    source_gloss = get_sense_gloss(source_sense) if source_sense else ""

    if pos_filter == "any" and source_pos != "any":
        effective_pos = source_pos
    else:
        effective_pos = pos_filter

    term_items = get_source_aware_terms(
        target_norm=target_hint_norm,
        pos_filter=effective_pos,
        context=context,
        source_sense=source_sense,
    )

    if not term_items:
        print(f"[WARN] No gold-seed candidates for: {target_hint_norm}")
        return [], source_sense

    candidates: list[CandidateItem] = []

    for item in term_items:
        term = item["term"]
        candidate_source = item["source"]
        term_norm = normalize_text(term)

        kb_rows = TARGET_INDEX.get(term_norm, [])

        if not kb_rows:
            pseudo_pos = effective_pos if effective_pos != "any" else source_pos
            pseudo_row = make_candidate_row(
                term=term,
                target_hint=target_hint,
                pos=pseudo_pos,
                candidate_source=candidate_source,
            )
            candidates.append((pseudo_row, 5.0, candidate_source))
            continue

        matched_any = False

        for row in kb_rows:
            row_pos = get_pos_norm(row)

            if (
                effective_pos != "any"
                and candidate_source in {"gold_seed_sense", "gold_seed_target_pos", "gold_seed_target"}
                and row_pos != effective_pos
            ):
                continue

            score = 5.0

            if source_pos != "any" and row_pos == source_pos:
                score += 1.0

            score += 0.5 * lexical_score(context, row)

            row = dict(row)
            row["_candidate_source"] = candidate_source
            candidates.append((row, score, candidate_source))
            matched_any = True

        if not matched_any:
            pseudo_pos = effective_pos if effective_pos != "any" else source_pos
            pseudo_row = make_candidate_row(
                term=term,
                target_hint=target_hint,
                pos=pseudo_pos,
                candidate_source=candidate_source,
            )
            candidates.append((pseudo_row, 4.5, candidate_source))

    candidates.sort(key=lambda x: x[1], reverse=True)

    dedup: dict[str, CandidateItem] = {}

    for row, score, candidate_source in candidates:
        row_target_norm = get_target_norm(row)

        if not row_target_norm:
            continue

        if row_target_norm == target_hint_norm:
            continue

        candidate_word = get_target(row)

        if is_bad_substitute_candidate(candidate_word, target_hint, effective_pos):
            continue

        priority = {
            "gold_seed_sense": 6,
            "gold_seed_target_pos": 5,
            "gold_seed_target": 4,
            "llm_api": 3,
        }.get(candidate_source, 0)

        if row_target_norm not in dedup:
            dedup[row_target_norm] = (row, score + priority * 0.01, candidate_source)
        else:
            _old_row, old_score, old_source = dedup[row_target_norm]
            old_priority = {
                "gold_seed_sense": 6,
                "gold_seed_target_pos": 5,
                "gold_seed_target": 4,
                "llm_api": 3,
            }.get(old_source, 0)

            if priority > old_priority or score > old_score:
                dedup[row_target_norm] = (row, score + priority * 0.01, candidate_source)

    final_candidates = list(dedup.values())
    final_candidates.sort(key=lambda x: x[1], reverse=True)

    source_counts = Counter(source for _row, _score, source in final_candidates)

    print("Focus:", target_hint)
    print("POS filter:", pos_filter)
    print("Effective POS:", effective_pos)
    print("Selected sense UID:", get_uid(source_sense))
    print("Selected sense field POS:", get_pos_norm(source_sense))
    print("Selected sense id POS:", infer_pos_from_row_identifiers(source_sense))
    print("Selected sense gloss:", source_gloss[:160])
    print("Candidate source counts:", dict(source_counts))
    print("Final candidate targets:", [
        f"{get_target(row)}[{source}]"
        for row, _score, source in final_candidates[:30]
    ])

    return final_candidates[:limit], source_sense


# TASK B - SUBSTITUTE RERANKING
def replace_first_occurrence(context: str, target: str, candidate: str) -> str:
    context = normalize_spaces(context)
    target = normalize_spaces(target)
    candidate = normalize_spaces(candidate)

    if not context or not target or not candidate:
        return context

    pattern = re.compile(re.escape(target), flags=re.IGNORECASE)

    return pattern.sub(candidate, context, count=1)


def build_substitute_text_a(
    context: str,
    target: str,
    pos: str,
    sense_gloss: str,
) -> str:
    context = shorten_text(context, MAX_CONTEXT_CHARS)
    target = normalize_spaces(target)
    pos = normalize_pos(pos)
    sense_gloss = shorten_text(sense_gloss, MAX_GLOSS_CHARS)

    return (
        "Nhiệm vụ: đánh giá ứng viên có thể thay thế từ mục tiêu trong câu tiếng Việt hay không.\n"
        f"Câu gốc: {context}\n"
        f"Từ cần thay: {target}\n"
        f"Từ loại: {pos}\n"
        f"Nghĩa của từ cần thay trong ngữ cảnh: {sense_gloss}\n"
        "Tiêu chí: ứng viên phải gần nghĩa, đúng từ loại, hợp ngữ cảnh và làm câu sau khi thay vẫn tự nhiên."
    )


def build_substitute_text_b(
    context: str,
    target: str,
    candidate: str,
) -> str:
    replaced_sentence = replace_first_occurrence(
        context=context,
        target=target,
        candidate=candidate,
    )

    return (
        f"Ứng viên thay thế: {candidate}\n"
        f"Câu sau khi thay: {replaced_sentence}"
    )


def rerank_candidates(
    context: str,
    target_hint: str,
    pos_filter: str,
    candidates: list[CandidateItem],
    source_sense: dict[str, Any] | None = None,
    top_n: int = DEFAULT_TOP_N,
) -> list[dict[str, Any]]:
    context = normalize_spaces(context)
    target_hint = normalize_spaces(target_hint)
    pos_filter = normalize_pos(pos_filter)

    if not candidates:
        return []

    selected_sense_gloss = get_sense_gloss(source_sense)

    if not selected_sense_gloss:
        selected_sense_gloss = f"Từ/cụm từ cần thay là '{target_hint}' trong ngữ cảnh câu."

    selected_pos = get_pos_norm(source_sense) if source_sense else pos_filter

    if selected_pos == "any":
        selected_pos = pos_filter

    if TASK_B_RERANKER is None:
        rows = []

        sorted_candidates = sorted(
            candidates,
            key=lambda x: x[1],
            reverse=True,
        )

        for rank, item in enumerate(sorted_candidates[:top_n], start=1):
            row, retrieval_score, candidate_source = item
            candidate_word = get_target(row)

            rows.append({
                "rank": rank,
                "target": candidate_word,
                "word": candidate_word,
                "pos": row.get("pos", ""),
                "gloss": get_sense_gloss(row),
                "definition": row.get("definition_source", ""),
                "score": round(float(retrieval_score), 4),
                "reranker_score": None,
                "lexical_score": round(float(retrieval_score), 4),
                "uid": get_uid(row),
                "entry_id": get_entry_id(row),
                "source": candidate_source,
                "candidate_source": candidate_source,
                "ranker": "Lexical fallback",
            })

        return rows

    text_a = build_substitute_text_a(
        context=context,
        target=target_hint,
        pos=selected_pos,
        sense_gloss=selected_sense_gloss,
    )

    pairs = []
    packed = []

    for row, retrieval_score, candidate_source in candidates:
        candidate_word = get_target(row)

        if not candidate_word:
            continue

        if is_bad_substitute_candidate(candidate_word, target_hint, selected_pos):
            continue

        text_b = build_substitute_text_b(
            context=context,
            target=target_hint,
            candidate=candidate_word,
        )

        pairs.append([text_a, text_b])
        packed.append((row, retrieval_score, candidate_word, candidate_source))

    if not pairs:
        return []

    scores = TASK_B_RERANKER.predict(
        pairs,
        batch_size=BATCH_SIZE_B,
        show_progress_bar=False,
    )

    if len(scores) != len(packed):
        print(f"[WARN] TaskB score count mismatch: scores={len(scores)}, packed={len(packed)}")

    ranked = []

    for (row, retrieval_score, candidate_word, candidate_source), model_score in zip(packed, scores):
        final_score = (
            float(model_score)
            + RETRIEVAL_WEIGHT * float(retrieval_score)
        )

        ranked.append({
            "row": row,
            "candidate_word": candidate_word,
            "candidate_source": candidate_source,
            "model_score": float(model_score),
            "retrieval_score": float(retrieval_score),
            "final_score": final_score,
        })

    ranked.sort(key=lambda x: x["final_score"], reverse=True)

    print("TaskB all ranked candidates:", [
        {
            "word": item["candidate_word"],
            "model_score": round(float(item["model_score"]), 4),
            "retrieval_score": round(float(item["retrieval_score"]), 4),
            "final_score": round(float(item["final_score"]), 4),
            "source": item["candidate_source"],
        }
        for item in ranked[:40]
    ])

    if ranked:
        confident_ranked = []

        for item in ranked:
            source = item["candidate_source"]
            threshold = MIN_SCORE_BY_SOURCE.get(source, MIN_SCORE_BY_SOURCE["unknown"])

            if item["model_score"] >= threshold:
                confident_ranked.append(item)

        if len(confident_ranked) < min(top_n, MIN_GOOD_RESULTS_BEFORE_RELAX):
            seen = {normalize_text(item["candidate_word"]) for item in confident_ranked}

            for item in ranked:
                source = item["candidate_source"]
                norm = normalize_text(item["candidate_word"])

                if norm in seen:
                    continue

                if source not in RELAXED_FILL_SOURCES:
                    continue

                if source == "llm_api":
                    min_fill_score = MIN_SCORE_BY_SOURCE.get("llm_api", RELAXED_MIN_RERANKER_SCORE)
                else:
                    min_fill_score = RELAXED_MIN_RERANKER_SCORE

                if item["model_score"] < min_fill_score:
                    continue

                confident_ranked.append(item)
                seen.add(norm)

                if len(confident_ranked) >= min(top_n, MIN_GOOD_RESULTS_BEFORE_RELAX):
                    break

        if len(confident_ranked) < MIN_RESULTS_TO_SHOW:
            confident_ranked = ranked[:MIN_RESULTS_TO_SHOW]
    else:
        confident_ranked = []

    rows = []

    for rank, item in enumerate(confident_ranked[:top_n], start=1):
        row = item["row"]
        candidate_word = item["candidate_word"]
        candidate_source = item["candidate_source"]

        rows.append({
            "rank": rank,
            "target": candidate_word,
            "word": candidate_word,
            "pos": row.get("pos", ""),
            "gloss": get_sense_gloss(row),
            "definition": row.get("definition_source", ""),
            "score": round(float(item["final_score"]), 4),
            "reranker_score": round(float(item["model_score"]), 4),
            "lexical_score": round(float(item["retrieval_score"]), 4),
            "uid": get_uid(row),
            "entry_id": get_entry_id(row),
            "source": candidate_source,
            "candidate_source": candidate_source,
            "ranker": "Task A + Task B substitute reranker",
        })

    print("TaskB ranked top:", [
        {
            "word": row["word"],
            "score": row["reranker_score"],
            "source": row["candidate_source"],
        }
        for row in rows[:10]
    ])

    return rows


# OPTIONAL LLM/API CANDIDATE GENERATION
def make_masked_sentence(context: str, target: str) -> str:
    context = normalize_spaces(context)
    target = normalize_spaces(target)

    if not context or not target:
        return context

    pattern = re.compile(re.escape(target), flags=re.IGNORECASE)
    return pattern.sub("[MASK]", context, count=1)


def should_call_llm_fallback(results: list[dict[str, Any]]) -> bool:
    """
    LLM chỉ được gọi như fallback thật.

    Nguồn chính của app là gold seed / taskB_ranking_all.jsonl.
    Gemini chỉ được gọi khi:
    - không có kết quả sau rerank, hoặc
    - số kết quả mạnh quá ít, hoặc
    - điểm tốt nhất quá thấp.

    Không gọi Gemini chỉ vì candidate pool từ gold seed ít.
    """
    if not ENABLE_LLM_API_FALLBACK:
        return False

    if GEMINI_CLIENT is None:
        return False

    if not results:
        return True

    scores = [float(row.get("reranker_score") or 0.0) for row in results]
    best_score = max(scores) if scores else 0.0

    strong_results = []
    for row in results:
        source = normalize_text(row.get("candidate_source") or row.get("source") or "unknown")
        score = float(row.get("reranker_score") or 0.0)

        threshold = MIN_SCORE_BY_SOURCE.get(source, MIN_SCORE_BY_SOURCE["unknown"])
        if score >= threshold:
            strong_results.append(row)

    print(
        "LLM fallback check:",
        {
            "displayed_results": len(results),
            "strong_results": len(strong_results),
            "best_score": round(best_score, 4),
            "trigger_min_results": LLM_TRIGGER_MIN_RESULTS,
            "trigger_top_score": LLM_TRIGGER_TOP_SCORE,
        },
    )

    if len(strong_results) < LLM_TRIGGER_MIN_RESULTS:
        return True

    if best_score < LLM_TRIGGER_TOP_SCORE:
        return True

    return False


def parse_llm_json_output(text: str) -> dict[str, Any]:
    text = str(text or "").strip()

    if not text:
        return {}

    text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list):
            return {"candidates": obj}
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            pass

    match = re.search(r"\[[\s\S]*\]", text)
    if match:
        try:
            obj = json.loads(match.group(0))
            return {"candidates": obj} if isinstance(obj, list) else {}
        except Exception:
            pass

    return {}


def get_gemini_response_text(response: Any) -> str:
    if response is None:
        return ""

    try:
        text = getattr(response, "text", "")
        if text:
            return str(text).strip()
    except Exception:
        pass

    try:
        candidates = getattr(response, "candidates", []) or []
        texts = []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", []) if content is not None else []
            for part in parts:
                value = getattr(part, "text", "")
                if value:
                    texts.append(str(value))
        return "\n".join(texts).strip()
    except Exception:
        return ""


def call_llm_candidate_api(
    context: str,
    target: str,
    pos: str,
    sense_gloss: str,
    existing_terms: list[str],
    max_new: int = MAX_LLM_CANDIDATES,
) -> list[str]:
    """
    Gọi Gemini API để sinh thêm candidate khi synonym pool thiếu.
    LLM output KHÔNG hiển thị trực tiếp; kết quả sẽ được TaskB rerank lại.
    """
    if GEMINI_CLIENT is None:
        return []

    context = normalize_spaces(context)
    target = normalize_spaces(target)
    pos = normalize_pos(pos)
    sense_gloss = normalize_spaces(sense_gloss)
    existing_terms = existing_terms or []

    if not context or not target:
        return []

    masked_sentence = make_masked_sentence(context, target)

    prompt = f"""
Bạn là module sinh ứng viên thay thế từ vựng tiếng Việt cho bài toán Lexical Substitution.

Nhiệm vụ:
Sinh tối đa {max_new} từ/cụm từ tiếng Việt có thể thay trực tiếp vào [MASK] trong câu.

Dữ liệu:
- Câu gốc: {context}
- Câu cần điền: {masked_sentence}
- Từ cần thay: {target}
- Từ loại yêu cầu: {pos}
- Nghĩa/ngữ cảnh đã chọn: {sense_gloss}
- Ứng viên đã có: {json.dumps(existing_terms[:80], ensure_ascii=False)}

Quy tắc bắt buộc:
- Candidate phải thay trực tiếp được vào [MASK].
- Candidate phải gần nghĩa với target trong đúng ngữ cảnh câu gốc.
- Candidate phải cùng vai trò ngữ pháp với target.
- Không lặp target.
- Không lặp ứng viên đã có.
- Không sinh câu hoàn chỉnh.
- Không sinh giải thích.
- Nếu không chắc, trả ít candidate.

Chỉ trả JSON hợp lệ dạng:
{{"candidates":[{{"term":"...","confidence":0.0}}]}}
""".strip()

    system_instruction = (
        "Bạn là hệ thống sinh candidate lexical substitution tiếng Việt. "
        "Chỉ trả JSON hợp lệ theo đúng schema. Không markdown, không giải thích."
    )

    full_prompt = f"{system_instruction}\n\n{prompt}"

    data: dict[str, Any] = {}

    for model_name in GEMINI_FALLBACK_MODELS:
        for attempt in range(2):
            raw_text = ""

            try:
                try:
                    if types is not None:
                        config = types.GenerateContentConfig(
                            temperature=0.2,
                            max_output_tokens=500,
                            response_mime_type="application/json",
                            response_schema=LLM_RESPONSE_SCHEMA,
                        )
                    else:
                        config = {
                            "temperature": 0.2,
                            "max_output_tokens": 500,
                            "response_mime_type": "application/json",
                            "response_schema": LLM_RESPONSE_SCHEMA,
                        }

                    response = GEMINI_CLIENT.models.generate_content(
                        model=model_name,
                        contents=full_prompt,
                        config=config,
                    )

                except TypeError:
                    config = {
                        "temperature": 0.2,
                        "max_output_tokens": 500,
                        "response_mime_type": "application/json",
                    }
                    response = GEMINI_CLIENT.models.generate_content(
                        model=model_name,
                        contents=full_prompt,
                        config=config,
                    )

                raw_text = get_gemini_response_text(response)
                data = parse_llm_json_output(raw_text)

                if data and isinstance(data.get("candidates", []), list):
                    print("Gemini fallback model used:", model_name)
                    print("Gemini raw JSON preview:", raw_text[:300])
                    break

                print(f"[WARN] Gemini returned empty/invalid JSON with model={model_name}, attempt={attempt + 1}")
                print("Gemini raw preview:", raw_text[:300])

            except Exception as exc:
                msg = str(exc)

                if (
                    "503" in msg
                    or "UNAVAILABLE" in msg
                    or "overloaded" in msg.lower()
                    or "high demand" in msg.lower()
                    or "429" in msg
                    or "RESOURCE_EXHAUSTED" in msg
                ):
                    wait_s = 2 + attempt * 3
                    print(f"[WARN] Gemini busy/rate-limited: {model_name}, attempt={attempt + 1}. Wait {wait_s}s...")
                    time.sleep(wait_s)
                    continue

                print("[WARN] LLM API candidate generation failed:", repr(exc))
                return []

        if data and isinstance(data.get("candidates", []), list):
            break

    if not data:
        print("[WARN] LLM API candidate generation failed: all Gemini fallback models returned no usable JSON.")
        return []

    existing_norms = {normalize_text(x) for x in existing_terms}
    target_norm = normalize_text(target)
    seen = set(existing_norms)
    out: list[str] = []

    for item in data.get("candidates", []):
        if isinstance(item, str):
            term = normalize_spaces(item)
            conf = 1.0
        elif isinstance(item, dict):
            term = normalize_spaces(item.get("term", ""))
            try:
                conf = float(item.get("confidence", 0.0))
            except Exception:
                conf = 0.0
        else:
            continue

        term_norm = normalize_text(term)

        if conf < MIN_LLM_CONFIDENCE:
            continue

        if not term_norm or term_norm == target_norm:
            continue

        if term_norm in seen:
            continue

        if is_bad_substitute_candidate(term, target, pos):
            continue

        seen.add(term_norm)
        out.append(term)

        if len(out) >= max_new:
            break

    return out


def build_llm_candidate_items(
    context: str,
    target_hint: str,
    pos_filter: str,
    source_sense: dict[str, Any] | None,
    existing_candidates: list[CandidateItem],
) -> list[CandidateItem]:
    existing_terms = [get_target(row) for row, _score, _source in existing_candidates]
    sense_gloss = get_sense_gloss(source_sense)
    selected_pos = get_pos_norm(source_sense) if source_sense else normalize_pos(pos_filter)

    if selected_pos == "any":
        selected_pos = normalize_pos(pos_filter)

    llm_terms = call_llm_candidate_api(
        context=context,
        target=target_hint,
        pos=selected_pos,
        sense_gloss=sense_gloss,
        existing_terms=existing_terms,
        max_new=MAX_LLM_CANDIDATES,
    )

    items: list[CandidateItem] = []
    for term in llm_terms:
        row = make_candidate_row(
            term=term,
            target_hint=target_hint,
            pos=selected_pos,
            candidate_source="llm_api",
        )
        items.append((row, LLM_RETRIEVAL_SCORE, "llm_api"))

    if items:
        print("LLM API candidates:", [get_target(row) for row, _score, _source in items])

    return items


def merge_candidate_items(
    base_candidates: list[CandidateItem],
    extra_candidates: list[CandidateItem],
) -> list[CandidateItem]:
    priority = {
        "gold_seed_sense": 6,
        "gold_seed_target_pos": 5,
        "gold_seed_target": 4,
        "llm_api": 3,
    }

    merged: dict[str, CandidateItem] = {}

    for item in base_candidates + extra_candidates:
        row, score, source = item
        norm = get_target_norm(row)
        if not norm:
            continue

        if norm not in merged:
            merged[norm] = item
            continue

        old_row, old_score, old_source = merged[norm]
        if priority.get(source, 0) > priority.get(old_source, 0) or score > old_score:
            merged[norm] = item

    out = list(merged.values())
    out.sort(key=lambda x: x[1], reverse=True)
    return out[:TOP_CANDIDATES]


# ROUTES
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/suggest", methods=["POST"])
def suggest():
    context = request.form.get("sentence", "").strip()
    focus = request.form.get("focus_word", "").strip()
    pos_filter = request.form.get("pos_filter", "any").strip()

    try:
        top_n = int(request.form.get("top_n", DEFAULT_TOP_N))
    except ValueError:
        top_n = DEFAULT_TOP_N

    top_n = max(1, min(top_n, MAX_TOP_N))

    if not context:
        flash("Vui lòng nhập ngữ cảnh tiếng Việt.", "warning")
        return redirect(url_for("index"))

    if not focus:
        flash("Vui lòng nhập từ/cụm từ cần thay thế.", "warning")
        return redirect(url_for("index"))

    started = time.time()
    normalized_pos = normalize_pos(pos_filter)

    candidates, source_sense = retrieve_candidates(
        context=context,
        target_hint=focus,
        pos_filter=normalized_pos,
        limit=TOP_CANDIDATES,
    )

    llm_used = False

    if not candidates:
        print("[INFO] No gold-seed candidates found. Trying Gemini fallback.")

        if source_sense is None:
            source_sense = make_runtime_default_sense(
                context=context,
                target_hint=focus,
                pos_filter=normalized_pos,
            )

        llm_candidates = build_llm_candidate_items(
            context=context,
            target_hint=focus,
            pos_filter=normalized_pos,
            source_sense=source_sense,
            existing_candidates=[],
        )

        if llm_candidates:
            candidates = llm_candidates
            llm_used = True
        else:
            if ENABLE_LLM_API_FALLBACK and GEMINI_CLIENT is None:
                flash(
                    f"Không tìm thấy ứng viên trong gold seed cho '{focus}'. "
                    "Gemini fallback đang bật nhưng chưa sẵn sàng. "
                    "Vui lòng kiểm tra GEMINI_API_KEY hoặc package google-genai.",
                    "warning",
                )
            else:
                flash(
                    f"Không tìm thấy từ/cụm từ thay thế cho '{focus}' trong gold seed. "
                    "Thử chọn từ loại khác, chọn 'Bất kỳ', hoặc kiểm tra API Gemini.",
                    "warning",
                )

            return redirect(url_for("index"))

    # Không gọi Gemini sớm chỉ vì candidate gold seed ít.
    # LLM chỉ đóng vai trò fallback thật:
    # - gold seed không có candidate, hoặc
    # - kết quả sau Task B rerank quá ít/quá yếu.
    results = rerank_candidates(
        context=context,
        target_hint=focus,
        pos_filter=normalized_pos,
        candidates=candidates,
        source_sense=source_sense,
        top_n=top_n,
    )

    if should_call_llm_fallback(results):
        print("[INFO] Calling LLM API fallback because current results are too few/weak.")
        llm_candidates = build_llm_candidate_items(
            context=context,
            target_hint=focus,
            pos_filter=normalized_pos,
            source_sense=source_sense,
            existing_candidates=candidates,
        )

        if llm_candidates:
            candidates = merge_candidate_items(candidates, llm_candidates)
            llm_used = True
            results = rerank_candidates(
                context=context,
                target_hint=focus,
                pos_filter=normalized_pos,
                candidates=candidates,
                source_sense=source_sense,
                top_n=top_n,
            )

    elapsed = round(time.time() - started, 3)

    if not results:
        flash("Không tìm thấy gợi ý phù hợp sau reranking.", "warning")
        return redirect(url_for("index"))

    selected_sense = None

    if source_sense:
        selected_sense = {
            "uid": get_uid(source_sense),
            "entry_id": get_entry_id(source_sense),
            "pos": get_pos_norm(source_sense),
            "gloss": get_sense_gloss(source_sense),
            "taskA_score": source_sense.get("_taskA_score", None),
        }

    return render_template(
        "result.html",
        sentence=context,
        focus=focus,
        pos_filter=normalized_pos,
        df=results,
        candidate_count=len(candidates),
        top_n=top_n,
        llm_used=llm_used,
        elapsed=elapsed,
        model_name=TASK_B_MODEL_PATH if TASK_B_RERANKER else "lexical_fallback",
        taskA_model_name=TASK_A_MODEL_PATH if TASK_A_RERANKER else "lexical_fallback",
        candidate_source_name="Gold seed / taskB_ranking_all.jsonl",
        candidate_source_file=TASKB_CANDIDATE_FILE,
        selected_sense=selected_sense,
    )


@app.route("/health", methods=["GET"])
def health():
    return {
        "ok": True,
        "kb_rows_raw": len(KB_ROWS_RAW),
        "kb_rows": len(KB_ROWS),
        "kb_filter_stats": dict(KB_FILTER_STATS),
        "allowed_kb_tiers": sorted(ALLOWED_KB_TIERS),
        "uid_entries": len(UID_TO_ROW),
        "targets": len(TARGET_INDEX),
        "taskb_candidate_file": TASKB_CANDIDATE_FILE,
        "taskb_candidate_stats": TASKB_CANDIDATE_STATS,
        "enable_runtime_2hop": ENABLE_RUNTIME_2HOP,
        "llm_api_fallback_enabled": ENABLE_LLM_API_FALLBACK and GEMINI_CLIENT is not None,
        "gemini_candidate_model": GEMINI_CANDIDATE_MODEL,
        "gemini_fallback_models": GEMINI_FALLBACK_MODELS,
        "min_score_by_source": MIN_SCORE_BY_SOURCE,
        "taskA_loaded": TASK_A_RERANKER is not None,
        "taskA_model_path": TASK_A_MODEL_PATH,
        "taskB_loaded": TASK_B_RERANKER is not None,
        "taskB_model_path": TASK_B_MODEL_PATH,
    }


# MAIN
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )