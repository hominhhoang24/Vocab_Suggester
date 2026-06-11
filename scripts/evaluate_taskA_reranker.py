# evaluate_taskA_reranker.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from sentence_transformers.cross_encoder import CrossEncoder


# ============================================================
# DEFAULT CONFIG - TASK A EVALUATION
# ============================================================

DEFAULT_TEST_FILE = "data/taskA/taskA_test.jsonl"
DEFAULT_POOL_FILE = "data/final/kb_gold_uid.jsonl"
DEFAULT_MODEL_PATH = "models/taskA_vietnamese_reranker"

DEFAULT_RESULT_DIR = "results/taskA_vietnamese_reranker"

DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 16
DEFAULT_TOP_K_LIMIT = 0  # 0 nghĩa là không giới hạn.

MAX_CONTEXT_CHARS = 700
MAX_TARGET_CHARS = 80
MAX_POS_CHARS = 30
MAX_GLOSS_CHARS = 320
MAX_DEFINITION_CHARS = 260


# ============================================================
# LOG / IO / NORMALIZATION
# ============================================================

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


def normalize_pos(pos: Any) -> str:
    p = normalize_text(pos)

    mapping = {
        "": "unknown",
        "any": "any",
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

        "r": "adv",
        "adv": "adv",
        "adverb": "adv",
        "trạng từ": "adv",
    }

    return mapping.get(p, p or "unknown")


def shorten_text(text: Any, max_chars: int) -> str:
    text = normalize_spaces(text)
    return text[:max_chars].rstrip() if len(text) > max_chars else text


def safe_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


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
                raise ValueError(
                    f"JSONL lỗi ở file {path}, dòng {line_no}: {exc}"
                ) from exc

            if isinstance(obj, dict):
                rows.append(obj)

    return rows


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ============================================================
# FIELD HELPERS
# ============================================================

def get_uid(row: dict[str, Any] | None) -> str:
    row = row or {}
    return normalize_spaces(row.get("uid") or row.get("sense_uid") or "")


def get_target(row: dict[str, Any] | None) -> str:
    row = row or {}
    return normalize_spaces(
        row.get("target")
        or row.get("target_normalized")
        or ""
    )


def get_pos(row: dict[str, Any] | None) -> str:
    row = row or {}
    return normalize_pos(row.get("pos") or row.get("gold_pos") or "")


def get_gloss(row: dict[str, Any] | None) -> str:
    row = row or {}
    return normalize_spaces(
        row.get("gloss")
        or row.get("sense_gloss")
        or row.get("selected_gloss")
        or row.get("gold_gloss")
        or ""
    )


def get_definition(row: dict[str, Any] | None) -> str:
    row = row or {}
    return normalize_spaces(
        row.get("definition")
        or row.get("definition_source")
        or row.get("gold_definition")
        or ""
    )


# ============================================================
# TEXT BUILDERS
# ============================================================

def build_entry_text(row: dict[str, Any]) -> str:
    target = shorten_text(get_target(row), MAX_TARGET_CHARS)
    pos = shorten_text(get_pos(row), MAX_POS_CHARS)
    gloss = shorten_text(get_gloss(row), MAX_GLOSS_CHARS)
    definition = shorten_text(get_definition(row), MAX_DEFINITION_CHARS)

    parts = [
        f"Từ mục tiêu: {target}",
        f"Từ loại: {pos}",
    ]

    if gloss:
        parts.append(f"Nghĩa ngắn: {gloss}")

    if definition:
        parts.append(f"Định nghĩa: {definition}")

    return " [SEP] ".join(parts)


def build_context_text(sample: dict[str, Any]) -> str:
    context = shorten_text(sample.get("context", ""), MAX_CONTEXT_CHARS)
    target = shorten_text(sample.get("target", ""), MAX_TARGET_CHARS)
    target_norm = shorten_text(sample.get("target_normalized", ""), MAX_TARGET_CHARS)
    pos = shorten_text(sample.get("pos") or sample.get("gold_pos", ""), MAX_POS_CHARS)

    parts = [
        "Nhiệm vụ: chọn nghĩa đúng của từ mục tiêu trong ngữ cảnh tiếng Việt.",
        f"Câu ngữ cảnh: {context}",
    ]

    if target:
        parts.append(f"Từ cần xét: {target}")

    if target_norm and target_norm != normalize_text(target):
        parts.append(f"Từ chuẩn hóa: {target_norm}")

    if pos:
        parts.append(f"Từ loại: {normalize_pos(pos)}")

    return " [SEP] ".join(parts)


# ============================================================
# POOL / CANDIDATE
# ============================================================

def build_entry_map(pool_rows: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, dict[str, Any]], dict[str, int]]:
    entry_text_by_uid: dict[str, str] = {}
    entry_row_by_uid: dict[str, dict[str, Any]] = {}

    missing_uid = 0
    duplicate_uid = 0

    for row in pool_rows:
        uid = get_uid(row)

        if not uid:
            missing_uid += 1
            continue

        if uid in entry_text_by_uid:
            duplicate_uid += 1

        entry_text_by_uid[uid] = build_entry_text(row)
        entry_row_by_uid[uid] = row

    stats = {
        "pool_rows": len(pool_rows),
        "pool_entries": len(entry_text_by_uid),
        "pool_missing_uid": missing_uid,
        "pool_duplicate_uid": duplicate_uid,
    }

    return entry_text_by_uid, entry_row_by_uid, stats


def get_candidate_uids(
    sample: dict[str, Any],
    pool_field: str,
    top_k_limit: int = 0,
) -> list[str]:
    out = []
    seen = set()

    for uid in safe_list(sample.get(pool_field, [])):
        uid = normalize_spaces(uid)

        if not uid or uid in seen:
            continue

        seen.add(uid)
        out.append(uid)

    if top_k_limit and top_k_limit > 0:
        return out[:top_k_limit]

    return out


# ============================================================
# EVALUATION
# ============================================================

def evaluate_pool(
    model: CrossEncoder,
    task_rows: list[dict[str, Any]],
    entry_text_by_uid: dict[str, str],
    entry_row_by_uid: dict[str, dict[str, Any]],
    pool_field: str,
    pool_name: str,
    batch_size: int,
    top_k_limit: int,
    save_details: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    total = 0
    hit1 = 0
    hit3 = 0
    hit5 = 0
    mrr_sum = 0.0

    gold_missing = 0
    no_candidate = 0
    prediction_errors = 0

    predictions: list[dict[str, Any]] = []
    error_cases: list[dict[str, Any]] = []

    start = time.time()

    for i, sample in enumerate(task_rows, start=1):
        sample_id = sample.get("sample_id", i)
        context_text = build_context_text(sample)
        gold_uid = normalize_spaces(sample.get("gold_uid", ""))

        candidate_uids = get_candidate_uids(
            sample=sample,
            pool_field=pool_field,
            top_k_limit=top_k_limit,
        )

        candidate_uids = [
            uid for uid in candidate_uids
            if uid in entry_text_by_uid
        ]

        if not candidate_uids:
            no_candidate += 1
            continue

        if gold_uid not in candidate_uids:
            gold_missing += 1

            # Để đánh giá ranking không bị mất gold nếu pool thiếu do lỗi dữ liệu.
            if gold_uid in entry_text_by_uid:
                candidate_uids.append(gold_uid)

        pairs = [
            [context_text, entry_text_by_uid[uid]]
            for uid in candidate_uids
            if uid in entry_text_by_uid
        ]

        valid_uids = [
            uid for uid in candidate_uids
            if uid in entry_text_by_uid
        ]

        if not pairs:
            no_candidate += 1
            continue

        try:
            scores = model.predict(
                pairs,
                batch_size=batch_size,
                show_progress_bar=False,
            )
        except Exception as exc:
            prediction_errors += 1
            error_cases.append({
                "sample_id": sample_id,
                "pool": pool_name,
                "error": str(exc),
                "context": sample.get("context", ""),
                "target": sample.get("target", ""),
                "gold_uid": gold_uid,
                "candidate_pool_size": len(candidate_uids),
            })
            continue

        ranked = sorted(
            zip(valid_uids, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )

        ranked_ids = [uid for uid, _score in ranked]
        ranked_scores = [float(score) for _uid, score in ranked]

        total += 1

        rank_pos = None
        reciprocal_rank = 0.0
        is_top1_correct = False

        if gold_uid in ranked_ids:
            rank_pos = ranked_ids.index(gold_uid) + 1
            reciprocal_rank = 1.0 / rank_pos
            mrr_sum += reciprocal_rank

            if rank_pos <= 1:
                hit1 += 1
                is_top1_correct = True
            if rank_pos <= 3:
                hit3 += 1
            if rank_pos <= 5:
                hit5 += 1

        pred_uid = ranked_ids[0] if ranked_ids else ""
        pred_score = ranked_scores[0] if ranked_scores else None

        if save_details:
            pred_row = {
                "sample_id": sample_id,
                "pool": pool_name,
                "target": sample.get("target", ""),
                "target_normalized": sample.get("target_normalized", ""),
                "pos": sample.get("pos") or sample.get("gold_pos", ""),
                "context": sample.get("context", ""),
                "gold_uid": gold_uid,
                "pred_uid": pred_uid,
                "is_top1_correct": is_top1_correct,
                "gold_rank": rank_pos,
                "reciprocal_rank": reciprocal_rank,
                "candidate_pool_size": len(ranked_ids),
                "top5_predictions": ranked_ids[:5],
                "top5_scores": ranked_scores[:5],
            }
            predictions.append(pred_row)

            if not is_top1_correct:
                error_cases.append({
                    **pred_row,
                    "gold_text": entry_text_by_uid.get(gold_uid, ""),
                    "pred_text": entry_text_by_uid.get(pred_uid, ""),
                    "gold_entry": entry_row_by_uid.get(gold_uid, {}),
                    "pred_entry": entry_row_by_uid.get(pred_uid, {}),
                    "pred_score": pred_score,
                })

        if i % 50 == 0 or i == len(task_rows):
            current_mrr = round(mrr_sum / total, 4) if total else 0.0
            current_top1 = round(hit1 / total, 4) if total else 0.0
            log(
                f"[{pool_name}] [{i}/{len(task_rows)}] "
                f"Top1={current_top1} MRR={current_mrr}"
            )

    elapsed = round(time.time() - start, 2)

    metrics = {
        "total": total,
        "top1": round(hit1 / total, 4) if total else 0.0,
        "top3": round(hit3 / total, 4) if total else 0.0,
        "top5": round(hit5 / total, 4) if total else 0.0,
        "mrr": round(mrr_sum / total, 4) if total else 0.0,
        "gold_missing": gold_missing,
        "no_candidate": no_candidate,
        "prediction_errors": prediction_errors,
        "time_seconds": elapsed,
    }

    return metrics, predictions, error_cases


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Task A CrossEncoder sense reranker on hard_pool only."
    )

    parser.add_argument("--test-file", default=DEFAULT_TEST_FILE)
    parser.add_argument("--pool-file", default=DEFAULT_POOL_FILE)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--result-dir", default=DEFAULT_RESULT_DIR)

    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--top-k-limit", type=int, default=DEFAULT_TOP_K_LIMIT)

    parser.set_defaults(save_details=True)
    parser.add_argument(
        "--no-save-details",
        dest="save_details",
        action="store_false",
        help="Không lưu predictions.jsonl và error_cases.jsonl.",
    )

    args, unknown = parser.parse_known_args()

    if unknown:
        print("[INFO] Ignored unknown notebook args:", unknown)

    return args


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    args = parse_args()

    log("=" * 80)
    log("EVALUATE TASK A SENSE RERANKER - HARD POOL ONLY")
    log("=" * 80)

    test_path = Path(args.test_file)
    pool_path = Path(args.pool_file)
    model_path = Path(args.model_path)
    result_dir = Path(args.result_dir)

    for path in [test_path, pool_path, model_path]:
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file/folder: {path}")

    result_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if torch.cuda.is_available():
        log(f"CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        log("CUDA not available. Evaluation will run on CPU.")

    log("\nConfig")
    log("-" * 80)
    log(f"TEST_FILE: {test_path}")
    log(f"POOL_FILE: {pool_path}")
    log(f"MODEL_PATH: {model_path}")
    log(f"RESULT_DIR: {result_dir}")
    log(f"MAX_LENGTH: {args.max_length}")
    log(f"BATCH_SIZE: {args.batch_size}")
    log(f"TOP_K_LIMIT: {args.top_k_limit}")
    log(f"SAVE_DETAILS: {args.save_details}")
    log("EVALUATED_POOL: hard_pool / candidate_uid_pool")
    log(f"DEVICE: {device}")

    log("\nLoading test set...")
    test_rows = load_jsonl(test_path)
    log(f"Test samples: {len(test_rows)}")

    log("\nLoading pool...")
    pool_rows = load_jsonl(pool_path)

    log("\nBuilding entry map...")
    entry_text_by_uid, entry_row_by_uid, pool_stats = build_entry_map(pool_rows)
    for key, value in pool_stats.items():
        log(f"{key}: {value}")

    if pool_stats["pool_entries"] == 0:
        raise ValueError(
            "Pool không có UID hợp lệ. Hãy dùng file kb_gold_uid.jsonl, không dùng kb_gold_cleaned.jsonl."
        )

    log("\nLoading reranker model...")
    model = CrossEncoder(
        str(model_path),
        num_labels=1,
        max_length=args.max_length,
        device=device,
    )
    model.tokenizer.model_max_length = args.max_length
    log("Model loaded.")

    log("\nEvaluating hard pool only...")
    hard_metrics, predictions, error_cases = evaluate_pool(
        model=model,
        task_rows=test_rows,
        entry_text_by_uid=entry_text_by_uid,
        entry_row_by_uid=entry_row_by_uid,
        pool_field="candidate_uid_pool",
        pool_name="hard_pool",
        batch_size=args.batch_size,
        top_k_limit=args.top_k_limit,
        save_details=args.save_details,
    )

    metrics = {
        "task": "Task A",
        "method": "crossencoder",
        "result_type": "model_evaluation",
        "description": (
            "Task A CrossEncoder sense reranker evaluated on hard_pool only "
            "by Top-k Accuracy and MRR."
        ),
        "config": {
            "test_file": str(test_path),
            "pool_file": str(pool_path),
            "model_path": str(model_path),
            "result_dir": str(result_dir),
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "top_k_limit": args.top_k_limit,
            "save_details": args.save_details,
            "device": device,
            "evaluated_pool": "hard_pool",
            "pool_field": "candidate_uid_pool",
        },
        "pool_stats": pool_stats,
        "results": hard_metrics,
    }

    save_json(metrics, result_dir / "metrics.json")

    if args.save_details:
        save_jsonl(predictions, result_dir / "predictions.jsonl")
        save_jsonl(error_cases, result_dir / "error_cases.jsonl")

    log("\n" + "=" * 80)
    log("TASK A RERANKER RESULTS - HARD POOL")
    log("=" * 80)
    log(f"[METRICS] {hard_metrics}")
    log(f"Saved metrics: {result_dir / 'metrics.json'}")

    if args.save_details:
        log(f"Saved predictions: {result_dir / 'predictions.jsonl'}")
        log(f"Saved error cases: {result_dir / 'error_cases.jsonl'}")

    log("=" * 80)


if __name__ == "__main__":
    main()