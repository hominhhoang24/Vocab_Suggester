# add_bad_contexts_to_gold_seed.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


INPUT_FILE = "data/final/kb_gold_seed_final.jsonl"
OUTPUT_FILE = "data/final/kb_gold_seed_final_all.jsonl"
REPORT_FILE = "data/final/kb_gold_seed_all_report.json"

MAX_BAD_CONTEXTS = 5


def norm_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def save_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_context_texts(row: dict[str, Any]) -> list[str]:
    contexts = row.get("good_contexts", [])
    out = []

    for item in contexts:
        if isinstance(item, dict):
            text = item.get("text", "")
        else:
            text = str(item)

        text = re.sub(r"\s+", " ", text).strip()
        if text:
            out.append(text)

    return out


def main() -> None:
    rows = load_jsonl(INPUT_FILE)

    by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        target_norm = norm_text(row.get("target_normalized") or row.get("target"))
        if target_norm:
            by_target[target_norm].append(row)

    out_rows = []
    rows_with_bad = 0
    total_bad = 0

    for row in rows:
        new_row = dict(row)

        uid = row.get("uid")
        target_norm = norm_text(row.get("target_normalized") or row.get("target"))
        current_gloss = norm_text(row.get("gloss"))
        current_pos = norm_text(row.get("pos"))

        bad_contexts = []
        seen = set()

        for other in by_target.get(target_norm, []):
            if other.get("uid") == uid:
                continue

            other_gloss = norm_text(other.get("gloss"))
            other_pos = norm_text(other.get("pos"))

            # Ưu tiên context từ nghĩa thật sự khác.
            if other_gloss == current_gloss and other_pos == current_pos:
                continue

            for text in extract_context_texts(other):
                key = norm_text(text)
                if not key or key in seen:
                    continue

                seen.add(key)
                bad_contexts.append(text)

                if len(bad_contexts) >= MAX_BAD_CONTEXTS:
                    break

            if len(bad_contexts) >= MAX_BAD_CONTEXTS:
                break

        new_row["bad_contexts"] = bad_contexts

        if bad_contexts:
            rows_with_bad += 1
            total_bad += len(bad_contexts)

        out_rows.append(new_row)

    save_jsonl(out_rows, OUTPUT_FILE)

    report = {
        "input_file": INPUT_FILE,
        "output_file": OUTPUT_FILE,
        "rows": len(rows),
        "rows_with_bad_contexts": rows_with_bad,
        "total_bad_contexts": total_bad,
        "max_bad_contexts_per_row": MAX_BAD_CONTEXTS,
    }

    Path(REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("DONE")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()