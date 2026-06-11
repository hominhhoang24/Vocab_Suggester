# -*- coding: utf-8 -*-
# parse_all_sources.py
from __future__ import annotations

import argparse
import json
import re
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ============================================================
# Common utilities
# ============================================================

POS_VALUES = {"noun", "verb", "adj", "adv", "particle", "interjection", "conj", "prep", "pron", "any", "unknown"}


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


def normalize_spaces(text: str) -> str:
    text = normalize_unicode(text)
    text = text.replace("\ufeff", "")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_accents(text: str) -> str:
    text = normalize_unicode(text)
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_target(text: str) -> str:
    text = normalize_spaces(text).lower()
    return re.sub(r"\s+", " ", text).strip()


def normalize_target_no_accent(text: str) -> str:
    return normalize_target(strip_accents(text))


def slugify(text: str) -> str:
    text = normalize_target_no_accent(text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "x"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def save_jsonl(records: Iterable[Dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def normalize_pos(raw: Any) -> str:
    """
    Chuẩn hóa nhãn từ loại.

    Nguyên tắc quan trọng:
    - Không ép mặc định về noun.
    - Nếu không chắc thì trả unknown.
    - Khi ghi KB cuối, unknown có thể chuyển sang any ở bước merge/clean.
    """
    text = unicodedata.normalize("NFC", str(raw or "")).strip().lower()
    text = re.sub(r"\s+", " ", text)
    if not text:
        return "unknown"

    # Sửa một số lỗi OCR hay gặp trong Hoàng Phê/VV.
    text = (
        text.replace("đẹ.", "đg.")
            .replace("đạ.", "đg.")
            .replace("đø.", "đg.")
            .replace("đg,", "đg.")
            .replace("d,", "d.")
            .replace("t,", "t.")
    )

    short_map = {
        "v": "verb", "verb": "verb", "động từ": "verb", "đg": "verb", "đg.": "verb", "đgt": "verb", "đgt.": "verb",
        "n": "noun", "noun": "noun", "danh từ": "noun", "d": "noun", "d.": "noun", "dt": "noun", "dt.": "noun",
        "a": "adj", "adj": "adj", "adjective": "adj", "tính từ": "adj", "t": "adj", "t.": "adj", "tt": "adj", "tt.": "adj",
        "adv": "adv", "adverb": "adv", "trạng từ": "adv", "phó từ": "adv", "ph": "adv", "ph.": "adv", "tr": "adv", "tr.": "adv", "trgt": "adv", "trgt.": "adv",
        "prep": "prep", "preposition": "prep", "giới từ": "prep",
        "conj": "conj", "conjunction": "conj", "liên từ": "conj",
        "pron": "pron", "pronoun": "pron", "đại từ": "pron",
        "c": "interjection", "c.": "interjection", "interj": "interjection", "interjection": "interjection", "thán từ": "interjection",
        "p": "particle", "p.": "particle", "k": "particle", "k.": "particle", "particle": "particle",
        "any": "any", "unknown": "unknown",
    }
    if text in short_map:
        return short_map[text]

    # Nếu raw là đoạn text dài, bắt marker ở đầu hoặc sau dấu xuống dòng/khoảng trắng.
    # Ví dụ: "đgt. Đưa vào vận dụng...", "d. Điều dự đoán..."
    marker_patterns = [
        (r"(^|[\s\n])(?:đg|đgt|v|verb)\.?\s", "verb"),
        (r"(^|[\s\n])(?:d|dt|n|noun)\.?\s", "noun"),
        (r"(^|[\s\n])(?:t|tt|adj|adjective)\.?\s", "adj"),
        (r"(^|[\s\n])(?:ph|trgt|adv|adverb)\.?\s", "adv"),
    ]
    for pattern, mapped in marker_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return mapped

    return "unknown"


def has_vietnamese_diacritic(text: str) -> bool:
    return bool(re.search(
        r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệ"
        r"íìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
        normalize_target(text),
    ))


# ============================================================
# underthesea_words
# ============================================================

def parse_underthesea_words(words_txt: Path, output_jsonl: Path) -> int:
    seen = set()
    records: List[Dict[str, Any]] = []

    with words_txt.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            word = ""
            sources: List[str] = []

            if line.startswith("{") and line.endswith("}"):
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        word = normalize_spaces(str(obj.get("text", "")))
                        raw_sources = obj.get("source", [])
                        if isinstance(raw_sources, list):
                            sources = [normalize_spaces(str(x)) for x in raw_sources if normalize_spaces(str(x))]
                except Exception:
                    word = ""
            else:
                word = normalize_spaces(line)

            if not word:
                continue

            norm = normalize_target(word)
            if norm in seen:
                continue
            seen.add(norm)

            records.append({
                "source_name": "underthesea_words",
                "raw_target": word,
                "target_normalized": norm,
                "target_no_accent": normalize_target_no_accent(word),
                "metadata": {"raw_sources": sources},
            })

    return save_jsonl(records, output_jsonl)



# ============================================================
# ViData: ViCon / ViSim
# ============================================================

def find_vidata_root(zip_or_dir: Path, temp_dir: Path) -> Path:
    if zip_or_dir.is_dir():
        return zip_or_dir
    if zip_or_dir.suffix.lower() == ".zip":
        ensure_dir(temp_dir)
        with zipfile.ZipFile(zip_or_dir, "r") as zf:
            zf.extractall(temp_dir)
        return temp_dir
    raise ValueError(f"Unsupported ViData input: {zip_or_dir}")


def parse_vicon_pos_from_filename(name: str) -> str:
    lower = name.lower()
    if "noun" in lower:
        return "noun"
    if "verb" in lower:
        return "verb"
    if "adj" in lower:
        return "adj"
    return "unknown"


def normalize_vicon_relation(rel: str) -> str:
    rel = normalize_target(rel)
    if rel == "syn":
        return "synonym"
    if rel == "ant":
        return "antonym"
    return rel or "related"


def parse_vidata(vidata_input: Path, vicon_output: Path, visim_output: Path, work_dir: Path) -> Tuple[int, int]:
    root = find_vidata_root(vidata_input, work_dir / "vidata_extracted")

    vicon_records: List[Dict[str, Any]] = []
    visim_records: List[Dict[str, Any]] = []

    for p in root.rglob("*.txt"):
        path_str = str(p).replace("\\", "/").lower()
        if "vicon" not in path_str or p.name.lower() == "readme.txt":
            continue

        pos = parse_vicon_pos_from_filename(p.name)
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if i == 0 and "word1" in line.lower():
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                w1 = normalize_spaces(parts[0]).replace("_", " ")
                w2 = normalize_spaces(parts[1]).replace("_", " ")
                rel = normalize_vicon_relation(parts[2])
                if not w1 or not w2:
                    continue
                vicon_records.append({
                    "source_name": "vicon",
                    "word1": w1,
                    "word2": w2,
                    "relation": rel,
                    "pos": pos,
                })

    for p in root.rglob("*.txt"):
        path_str = str(p).replace("\\", "/").lower()
        if "visim-400" not in path_str or p.name.lower() == "readme.txt":
            continue

        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if i == 0 and "word1" in line.lower():
                    continue
                parts = line.split("\t")
                if len(parts) < 6:
                    continue
                word1, word2, pos_raw, sim1, sim2, std = parts[:6]
                word1 = normalize_spaces(word1).replace("_", " ")
                word2 = normalize_spaces(word2).replace("_", " ")
                pos_map = {"N": "noun", "V": "verb", "A": "adj"}
                try:
                    sim1_f = float(sim1)
                    sim2_f = float(sim2)
                    std_f = float(std)
                    score = round((sim1_f + sim2_f) / 2.0, 4)
                except Exception:
                    continue
                visim_records.append({
                    "source_name": "visim",
                    "word1": word1,
                    "word2": word2,
                    "pos": pos_map.get(pos_raw.strip().upper(), normalize_pos(pos_raw)),
                    "similarity_score": score,
                    "std": std_f,
                })

    return save_jsonl(vicon_records, vicon_output), save_jsonl(visim_records, visim_output)


# ============================================================
# VN WordNet
# ============================================================

# Bạn đã xóa các file VN WordNet không dùng, nên parser sẽ đọc toàn bộ *.csv còn lại.
# Đoạn dưới chỉ thêm "lưới an toàn" để nếu còn sót file adv/conj/prep/pron/interj
# hoặc dòng quá nhiễu thì không đưa vào source_vn_wordnet.jsonl.
SUPPORTED_VN_WORDNET_POS = {"noun", "verb", "adj"}

NOMINALIZED_PREFIXES = (
    "sự ",
    "việc ",
    "cuộc ",
    "lời ",
    "mức độ ",
    "tình trạng ",
    "trạng thái ",
)


def find_vn_wordnet_root(zip_or_dir: Path, temp_dir: Path) -> Path:
    if zip_or_dir.is_dir():
        return zip_or_dir
    if zip_or_dir.suffix.lower() == ".zip":
        ensure_dir(temp_dir)
        with zipfile.ZipFile(zip_or_dir, "r") as zf:
            zf.extractall(temp_dir)
        return temp_dir
    raise ValueError(f"Unsupported vn_wordnet input: {zip_or_dir}")


def infer_pos_and_domain_from_csv_name(name: str) -> Tuple[str, Optional[str]]:
    stem = Path(name).stem.lower()
    parts = stem.split(".")
    pos = "any"
    domain_hint = None

    if parts and parts[0] in {"noun", "verb", "adj", "adv", "conj", "interj", "prep", "pron"}:
        pos = "interjection" if parts[0] == "interj" else parts[0]

    if len(parts) > 1:
        domain_hint = parts[1]

    return pos, domain_hint


def is_bad_vn_wordnet_term(term: str) -> bool:
    norm = normalize_target(term)

    if not norm:
        return True

    compact = norm.replace(" ", "")

    # Bỏ ký hiệu, số, hoặc mảnh OCR.
    if len(compact) <= 1:
        return True

    if len(norm) > 50:
        return True

    if len(norm.split()) > 5:
        return True

    if re.fullmatch(r"[\W\d_]+", norm, flags=re.UNICODE):
        return True

    if re.search(r"[<>+=_|`~{}\[\]\\]", norm):
        return True

    return False


def is_bad_vn_wordnet_pair(target: str, candidate: str, pos: str) -> bool:
    target_norm = normalize_target(target)
    candidate_norm = normalize_target(candidate)

    if is_bad_vn_wordnet_term(target_norm) or is_bad_vn_wordnet_term(candidate_norm):
        return True

    if target_norm == candidate_norm:
        return True

    target_parts = target_norm.split()
    candidate_parts = candidate_norm.split()

    # Loại lỗi kiểu: áp dụng -> áp, dự đoán -> dự / đoán.
    if len(target_parts) >= 2 and len(candidate_parts) == 1 and candidate_parts[0] in target_parts:
        return True

    # Nếu file là verb/adj thì không lấy cụm danh hóa làm ứng viên.
    # Ví dụ: dự đoán -> lời dự báo, áp dụng -> sự áp dụng.
    if pos in {"verb", "adj"} and candidate_norm.startswith(NOMINALIZED_PREFIXES):
        return True

    return False


def parse_vn_wordnet(vn_wordnet_input: Path, output_jsonl: Path, work_dir: Path) -> int:
    root = find_vn_wordnet_root(vn_wordnet_input, work_dir / "vn_wordnet_extracted")
    records: List[Dict[str, Any]] = []
    seen = set()

    parsed_files = 0
    skipped_files = 0
    skipped_pairs = 0

    for csv_path in sorted(root.rglob("*.csv")):
        pos, domain_hint = infer_pos_and_domain_from_csv_name(csv_path.name.lower())

        # Không dùng trạng từ, hư từ trong runtime chính.
        # Nếu bạn đã xóa các file này rồi thì nhánh này gần như không chạy.
        if pos not in SUPPORTED_VN_WORDNET_POS:
            skipped_files += 1
            continue

        parsed_files += 1

        with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                line = normalize_spaces(raw_line)
                if not line:
                    continue

                words = [normalize_spaces(x) for x in line.split(",") if normalize_spaces(x)]
                words = [w for w in words if not is_bad_vn_wordnet_term(w)]

                if len(words) < 2:
                    continue

                for i, target in enumerate(words):
                    for j, candidate in enumerate(words):
                        if i == j:
                            continue

                        if is_bad_vn_wordnet_pair(target, candidate, pos):
                            skipped_pairs += 1
                            continue

                        key = (
                            normalize_target(target),
                            normalize_target(candidate),
                            pos,
                            domain_hint,
                            csv_path.name.lower(),
                        )
                        if key in seen:
                            continue
                        seen.add(key)

                        records.append({
                            "source_name": "vn_wordnet",
                            "source_file": csv_path.name,
                            "target": target,
                            "target_normalized": normalize_target(target),
                            "target_no_accent": normalize_target_no_accent(target),
                            "candidate_word": candidate,
                            "candidate_normalized": normalize_target(candidate),
                            "relation": "near_synonym",
                            "score": 0.7,
                            "pos": pos,
                            "domain_hint": domain_hint,
                            "metadata": {
                                "parser": "vn_wordnet_pruned_files_v2",
                                "source_file": csv_path.name,
                            },
                        })

    n = save_jsonl(records, output_jsonl)
    print(
        "vn_wordnet files: "
        f"parsed={parsed_files}, skipped={skipped_files}, "
        f"rows={n}, skipped_pairs={skipped_pairs}"
    )
    return n


# ============================================================
# Hoàng Phê
# ============================================================

# Marker OCR: đẹ./đạ./đø. thường là đg.; "(." thường là t. bị OCR lỗi.
HOANG_PHE_POS_MAP = {
    "d.": "noun", "dt.": "noun",
    "đg.": "verb", "đgt.": "verb", "đẹ.": "verb", "đạ.": "verb", "đø.": "verb",
    "t.": "adj", "tt.": "adj", "(.": "adj", "4.": "adj",
    "ph.": "adv", "tr.": "adv",
    "p.": "particle", "k.": "particle",
    "c.": "interjection",
}

# Dạng cho từng dòng, dùng scanner dòng để tránh regex chậm trên file 6MB.
HOANG_PHE_MARKER_LINE = r"d[\.,]|dt[\.,]|đg[\.,]|đgt[\.,]|đẹ[\.,]|đạ[\.,]|đø[\.,]|t[\.,]|tt[\.,]|\(\.|4\.|ph[\.,]|tr[\.,]|p[\.,]|k[\.,]|c[\.,]"
HOANG_PHE_LINE_RE = re.compile(
    rf"^\s*([A-Za-zÀ-ỹ\"“”'().,/;:!? \-]{{1,80}}?)\s+"
    rf"(?:(?:[IVXLCDM]+|[0-9]+|[ïíìlI]+)\s+)?"
    rf"({HOANG_PHE_MARKER_LINE})\s+",
    flags=re.IGNORECASE,
)

# Dùng cho remove prefix trong entry_text.
HOANG_PHE_MARKER_PREFIX = HOANG_PHE_MARKER_LINE

HOANG_PHE_BAD_HEADWORDS = {
    "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii",
    "im", "lm", "m", "h", "n", "a i", "ä i", "1", "2", "3", "!",
}

HOANG_PHE_DOMAIN_KEEP = {
    "áp dụng", "ứng dụng", "hiển thị", "dự đoán", "dự báo", "ước lượng", "phân tích",
    "tính toán", "mô hình", "dữ liệu", "thuật toán", "công thức", "kết quả",
    "ngữ cảnh", "từ loại", "đồng nghĩa", "thay thế", "ứng viên", "xếp hạng",
}

HOANG_PHE_ONE_CHAR_KEEP = {"ở"}

HOANG_PHE_ENGLISH_OR_TECH_HINTS = {
    "a priori", "a posteriori", "algorithm", "aceton", "acetylen", "acid", "alpha", "ampere", "aminoacid", "ammoniac",
}

HOANG_PHE_SPECIALIZED_HINTS = {
    "hoá học", "hóa học", "sinh học", "thực vật học", "động vật học", "y học", "dược học",
    "vật lý", "vật lí", "triết học",
}


def normalize_hoang_phe_marker(marker: str) -> str:
    marker = normalize_target(marker).replace(",", ".")
    marker = (
        marker.replace("đẹ.", "đg.")
              .replace("đạ.", "đg.")
              .replace("đø.", "đg.")
    )
    return marker


def clean_hoang_phe_headword(text: str) -> str:
    text = normalize_spaces(text)
    text = text.replace("“", "").replace("”", "").replace('"', "")
    # Dấu phẩy/chấm phẩy trong headword thường là OCR hoặc biến thể, runtime không cần giữ.
    text = text.replace(",", " ").replace(";", " ").replace(":", " ")
    text = re.sub(r"\s+", " ", text).strip(" .,-_/\n\t")
    return text


def is_parser_artifact_headword(text: str) -> bool:
    t = normalize_target(text)
    if not t:
        return True
    if t in HOANG_PHE_BAD_HEADWORDS:
        return True
    if re.fullmatch(r"[ivxlcdm]+", t):
        return True
    if re.fullmatch(r"[\W\d_]+", t, flags=re.UNICODE):
        return True
    if re.search(r"[<>+=_|`~{}\[\]\\]", t):
        return True
    return False


def looks_like_hoang_phe_headword(text: str) -> bool:
    text = normalize_spaces(text)
    norm = normalize_target(text)
    if is_parser_artifact_headword(norm):
        return False
    if len(norm) > 60:
        return False
    if len(norm.split()) > 5:
        return False
    return True


def is_too_long_or_suspicious_hoang_phe(target: str, definition: str) -> bool:
    target_n = normalize_target(target)
    definition_n = normalize_target(definition)
    if len(target_n) > 60:
        return True
    if len(target_n.split()) > 5:
        return True
    # Dài quá thường là parser bị dính nhiều mục. Dùng ngưỡng mềm; bản clean mới bỏ.
    if len(definition_n) > 1200:
        return True
    return False


def is_too_short_for_hoang_phe_runtime(target: str) -> bool:
    t = normalize_target(target)
    if t in HOANG_PHE_DOMAIN_KEEP or t in HOANG_PHE_ONE_CHAR_KEEP:
        return False
    compact = t.replace(" ", "")
    return len(compact) <= 1


def is_english_or_cross_reference_for_runtime(raw_target: str, definition: str) -> bool:
    t = normalize_target(raw_target)
    d = normalize_target(definition)
    if any(x in t for x in HOANG_PHE_ENGLISH_OR_TECH_HINTS):
        return True
    # cv./cn. chủ yếu là chỉ dẫn tham chiếu, không hữu ích cho runtime app.
    if " cv. " in f" {d} " or " cn. " in f" {d} ":
        return True
    if not has_vietnamese_diacritic(t):
        # Không bỏ tất cả ASCII vì nhiều từ Việt không dấu trong OCR có thể vẫn hợp lệ.
        if len(t) >= 7 or any(x in t for x in ["tion", "ism", "acid", "log"]):
            return True
    return False


def is_too_specialized_for_runtime(definition: str) -> bool:
    d = normalize_target(definition)
    return any(hint in d for hint in HOANG_PHE_SPECIALIZED_HINTS)


def split_hoang_phe_entries(raw_text: str) -> List[Tuple[str, str, str, str]]:
    """
    Tách entry Hoàng Phê bằng scanner theo dòng.
    Cách này nhanh hơn regex toàn văn bản và tránh nhiều lỗi dính mục.
    """
    raw_text = normalize_unicode(raw_text).replace("\r", "\n")
    candidates: List[Tuple[int, str, str]] = []
    offset = 0
    for line in raw_text.splitlines(keepends=True):
        m = HOANG_PHE_LINE_RE.match(line)
        if m:
            headword_raw = m.group(1)
            marker = normalize_hoang_phe_marker(m.group(2))
            candidates.append((offset + m.start(1), headword_raw, marker))
        offset += len(line)

    entries: List[Tuple[str, str, str, str]] = []
    for i, (start, headword_raw, marker) in enumerate(candidates):
        end = candidates[i + 1][0] if i + 1 < len(candidates) else len(raw_text)
        pos = HOANG_PHE_POS_MAP.get(marker, "unknown")
        entry_text = raw_text[start:end].strip()
        entries.append((headword_raw, marker, pos, entry_text))
    return entries


def remove_hoang_phe_entry_prefix(entry_text: str, headword_raw: str) -> str:
    cleaned = normalize_unicode(entry_text).replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
    if not cleaned:
        return ""

    prefix_re = (
        rf"^\s*{re.escape(headword_raw)}\s+"
        rf"(?:(?:[IVXLCDM]+|[0-9]+|[ïíìlI]+)\s+)?"
        rf"(?:{HOANG_PHE_MARKER_PREFIX})\s*"
    )
    cleaned = re.sub(prefix_re, "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def build_hoang_phe_record(headword_raw: str, marker: str, pos: str, entry_text: str) -> Optional[Dict[str, Any]]:
    headword = clean_hoang_phe_headword(headword_raw)
    if not looks_like_hoang_phe_headword(headword):
        return None

    cleaned = remove_hoang_phe_entry_prefix(entry_text, headword_raw=headword_raw)
    if not cleaned:
        return None

    units = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    units = [normalize_spaces(u) for u in units if normalize_spaces(u)]
    if not units:
        return None

    gloss = units[0]
    examples = units[1:3] if len(units) > 1 else []
    definition = " ".join(units)

    if is_too_long_or_suspicious_hoang_phe(headword, definition):
        return None

    weak_entry = False
    gloss_norm = normalize_target(gloss)
    if gloss_norm in {"x.", "id.", "x", "id", "cn.", "cv."}:
        weak_entry = True

    if len(gloss) > 300:
        gloss = gloss[:300].rstrip()

    return {
        "source_name": "hoang_phe",
        "raw_target": headword,
        "target_normalized": normalize_target(headword),
        "target_no_accent": normalize_target_no_accent(headword),
        "pos": pos if pos != "unknown" else "any",
        "gloss": gloss,
        "definition": definition,
        "examples": examples,
        "metadata": {
            "parser": "hoang_phe_line_span_parser_v2",
            "raw_marker": marker,
            "weak_entry": weak_entry,
        },
    }


def keep_hoang_phe_for_runtime(rec: Dict[str, Any]) -> bool:
    target = normalize_target(rec.get("target_normalized") or rec.get("raw_target") or "")
    definition = str(rec.get("definition") or "")

    if target in HOANG_PHE_DOMAIN_KEEP:
        return True
    if is_too_short_for_hoang_phe_runtime(target):
        return False
    if is_english_or_cross_reference_for_runtime(target, definition):
        return False
    if is_too_specialized_for_runtime(definition):
        return False
    return True


def parse_hoang_phe(
    hoang_phe_txt: Path,
    output_jsonl: Path,
    runtime_output_jsonl: Optional[Path] = None,
) -> Tuple[int, int]:
    """
    Parse nguồn Hoàng Phê thành 2 bản:

    1. source_hoang_phe.jsonl
       - Bản đã parse và đã loại lỗi rõ ràng trong build_hoang_phe_record().
       - Dùng để kiểm tra/truy vết.

    2. source_hoang_phe_runtime.jsonl
       - Bản rút gọn để merge vào app.
       - Lược bớt từ quá ngắn, mục Anh-Việt/tham chiếu và một số mục chuyên ngành quá sâu.

    Không tạo source_hoang_phe_clean.jsonl vì bản clean trước đó gần như trùng với bản raw.
    """
    raw_text = load_text(hoang_phe_txt)
    entries = split_hoang_phe_entries(raw_text)

    raw_records: List[Dict[str, Any]] = []
    runtime_records: List[Dict[str, Any]] = []
    seen = set()

    for headword_raw, marker, pos, entry_text in entries:
        rec = build_hoang_phe_record(headword_raw, marker, pos, entry_text)
        if rec is None:
            continue

        key = (rec["target_normalized"], rec["pos"], rec["definition"][:160])
        if key in seen:
            continue
        seen.add(key)

        raw_records.append(rec)

        # Bản runtime: lược bớt từ quá ngắn, Anh-Việt, chuyên ngành quá sâu.
        if keep_hoang_phe_for_runtime(rec):
            runtime_records.append(rec)

    n_raw = save_jsonl(raw_records, output_jsonl)
    n_runtime = save_jsonl(runtime_records, runtime_output_jsonl) if runtime_output_jsonl else 0
    return n_raw, n_runtime


# ============================================================
# Main
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse Vietnamese KB sources into intermediate JSONL files. Ho Ngoc Duc/VV is intentionally excluded.")
    parser.add_argument("--underthesea-words", required=True, help="Path to words.txt")
    parser.add_argument("--vidata", required=True, help="Path to ViData.zip or ViData folder")
    parser.add_argument("--vn-wordnet", required=True, help="Path to vi-wordnet.zip or extracted folder")
    parser.add_argument("--hoang-phe", required=True, help="Path to word-hoangphe.txt")
    parser.add_argument("--out-dir", required=True, help="Output directory for intermediate files")
    parser.add_argument("--work-dir", default="data/_tmp_parse", help="Temp extraction directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    ensure_dir(out_dir)
    ensure_dir(work_dir)

    print("Parsing underthesea_words ...")
    n1 = parse_underthesea_words(Path(args.underthesea_words), out_dir / "source_underthesea_words.jsonl")
    print(f"underthesea_words: {n1} records")


    print("Parsing vicon / visim from ViData ...")
    n3a, n3b = parse_vidata(Path(args.vidata), out_dir / "vicon_pairs.jsonl", out_dir / "visim_pairs.jsonl", work_dir)
    print(f"vicon: {n3a} pairs")
    print(f"visim: {n3b} pairs")

    print("Parsing vn_wordnet ...")
    n4 = parse_vn_wordnet(Path(args.vn_wordnet), out_dir / "source_vn_wordnet.jsonl", work_dir)
    print(f"vn_wordnet: {n4} relation rows")

    print("Parsing hoang_phe ...")
    n5_raw, n5_runtime = parse_hoang_phe(
        Path(args.hoang_phe),
        out_dir / "source_hoang_phe.jsonl",
        out_dir / "source_hoang_phe_runtime.jsonl",
    )
    print(f"hoang_phe raw: {n5_raw} records")
    print(f"hoang_phe runtime: {n5_runtime} records")

    print("\nOutputs:")
    for name in [
        "source_underthesea_words.jsonl",
        "vicon_pairs.jsonl",
        "visim_pairs.jsonl",
        "source_vn_wordnet.jsonl",
        "source_hoang_phe.jsonl",
        "source_hoang_phe_runtime.jsonl",
    ]:
        print(f"  - {out_dir / name}")


if __name__ == "__main__":
    main()