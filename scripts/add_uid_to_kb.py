# add_uid_to_kb.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


DEFAULT_INPUT = "data/final/kb_gold_cleaned.jsonl"
DEFAULT_OUTPUT = "data/final/kb_gold_uid.jsonl"


def normalize_unicode(text: Any) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


def normalize_spaces(text: Any) -> str:
    text = normalize_unicode(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text: Any) -> str:
    return normalize_spaces(text).lower()


def strip_accents(text: Any) -> str:
    text = normalize_unicode(text)
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def slugify(text: Any) -> str:
    text = normalize_text(strip_accents(text))
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text or "x"


def short_hash(text: str, length: int = 10) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def make_uid(row: dict) -> str:
    """
    Tạo UID ổn định theo nội dung entry.
    Không phụ thuộc vào thứ tự dòng.
    """
    entry_id = normalize_spaces(row.get("entry_id", ""))
    target = normalize_spaces(row.get("target_normalized") or row.get("target", ""))
    pos = normalize_spaces(row.get("pos", "unknown"))
    sense_label = normalize_spaces(row.get("sense_label", "sense"))
    gloss = normalize_spaces(row.get("gloss", ""))

    base = "|".join([
        entry_id,
        target,
        pos,
        sense_label,
        gloss[:160],
    ])

    prefix_parts = [
        slugify(target),
        slugify(pos),
        slugify(sense_label),
    ]

    prefix = "__".join([p for p in prefix_parts if p])
    return f"{prefix}__{short_hash(base)}"


def make_candidate_uid(entry_uid: str, cand: dict, cand_idx: int) -> str:
    word = normalize_spaces(cand.get("word", ""))
    relation = normalize_spaces(cand.get("relation", "near_synonym"))
    source = cand.get("source", [])

    if isinstance(source, list):
        source_text = ",".join(sorted(normalize_text(x) for x in source))
    else:
        source_text = normalize_text(source)

    base = "|".join([
        entry_uid,
        word,
        relation,
        source_text,
        str(cand_idx),
    ])

    return f"{entry_uid}__cand__{slugify(word)}__{short_hash(base, 8)}"


def refresh_candidate_uids(row: dict) -> dict:
    uid = row.get("uid", "")
    candidates = row.get("candidates", [])

    if not isinstance(candidates, list):
        return row

    new_candidates = []
    for cand_idx, cand in enumerate(candidates, start=1):
        if not isinstance(cand, dict):
            continue

        new_cand = dict(cand)
        new_cand["linked_uid"] = uid
        new_cand["linked_entry_uid"] = uid
        new_cand["candidate_uid"] = make_candidate_uid(uid, new_cand, cand_idx)
        new_candidates.append(new_cand)

    row["candidates"] = new_candidates
    return row


def add_uid_to_row(row: dict, line_idx: int) -> dict:
    new_row = dict(row)

    uid = make_uid(new_row)

    old_uid = new_row.get("uid")
    if old_uid and old_uid != uid:
        metadata = new_row.get("metadata") or {}
        metadata["previous_uid"] = old_uid
        new_row["metadata"] = metadata

    new_row["uid"] = uid
    new_row["sense_uid"] = uid

    candidates = new_row.get("candidates", [])
    if isinstance(candidates, list):
        new_candidates = []
        for cand_idx, cand in enumerate(candidates, start=1):
            if not isinstance(cand, dict):
                continue

            new_cand = dict(cand)
            new_cand["linked_uid"] = uid
            new_cand["linked_entry_uid"] = uid

            new_cand["candidate_uid"] = make_candidate_uid(uid, new_cand, cand_idx)

            new_candidates.append(new_cand)

        new_row["candidates"] = new_candidates

    metadata = new_row.get("metadata") or {}
    metadata["uid_generation"] = {
        "version": "stable_content_uid_v1",
        "line_index_at_generation": line_idx,
        "uid_fields": [
            "entry_id",
            "target_normalized/target",
            "pos",
            "sense_label",
            "gloss",
        ],
    }
    new_row["metadata"] = metadata

    return new_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add stable UID to cleaned KB JSONL.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Input cleaned KB JSONL.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output UID KB JSONL.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy input: {input_path}")

    count = 0
    bad_json = 0
    seen_uid = set()
    duplicated_uid = 0

    with input_path.open("r", encoding="utf-8") as fin, \
         output_path.open("w", encoding="utf-8") as fout:

        for line_idx, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                continue

            if not isinstance(row, dict):
                continue

            row = add_uid_to_row(row, line_idx)

            uid = row.get("uid")
            if uid in seen_uid:
                duplicated_uid += 1
                row["uid"] = f"{uid}__dup_{line_idx}"
                row["sense_uid"] = row["uid"]
                row = refresh_candidate_uids(row)

            seen_uid.add(row["uid"])

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1

    print("DONE")
    print("Input:", input_path)
    print("Output:", output_path)
    print("Rows:", count)
    print("Bad JSON lines:", bad_json)
    print("Duplicated UID fixed:", duplicated_uid)


if __name__ == "__main__":
    main()