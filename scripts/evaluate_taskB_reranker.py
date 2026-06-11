# evaluate_taskB_reranker.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from sentence_transformers.cross_encoder import CrossEncoder


DEFAULT_TEST_FILE = "data/taskB/taskB_ranking_test.jsonl"
DEFAULT_MODEL_PATH = "models/taskB_vietnamese_reranker"
DEFAULT_OUT_DIR = "results/taskB_vietnamese_reranker"

DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 16
DEFAULT_TOP_ERROR_LIMIT = 200


def log(message: str) -> None:
    print(message, flush=True)


def normalize_spaces(text: Any) -> str:
    text = str(text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text: Any) -> str:
    return normalize_spaces(text).lower()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    rows: list[dict[str, Any]] = []
    bad_lines = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except Exception as exc:
                bad_lines += 1
                log(f"[WARN] Bad JSON at {path}:{line_no}: {exc}")
                continue

            if isinstance(obj, dict):
                rows.append(obj)

    if bad_lines:
        log(f"[WARN] Bad JSON lines in {path}: {bad_lines}")

    return rows


def save_json(obj: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def replace_first_occurrence(context: str, target: str, candidate: str) -> str:
    context = normalize_spaces(context)
    target = normalize_spaces(target)
    candidate = normalize_spaces(candidate)

    if not context or not target or not candidate:
        return context

    pattern = re.compile(re.escape(target), flags=re.IGNORECASE)
    return pattern.sub(candidate, context, count=1)


def build_text_a(group: dict[str, Any]) -> str:
    context = normalize_spaces(group.get("context", ""))
    target = normalize_spaces(group.get("target", ""))
    pos = normalize_spaces(group.get("pos", ""))
    sense_gloss = normalize_spaces(
        group.get("sense_gloss", "")
        or group.get("selected_gloss", "")
        or group.get("definition", "")
    )

    return (
        "Nhiệm vụ: đánh giá ứng viên có thể thay thế từ mục tiêu trong câu tiếng Việt hay không.\n"
        f"Câu gốc: {context}\n"
        f"Từ cần thay: {target}\n"
        f"Từ loại: {pos}\n"
        f"Nghĩa của từ cần thay trong ngữ cảnh: {sense_gloss}\n"
        "Tiêu chí: ứng viên phải gần nghĩa, đúng từ loại, hợp ngữ cảnh và làm câu sau khi thay vẫn tự nhiên."
    )


def build_text_b(candidate: str, group: dict[str, Any]) -> str:
    candidate = normalize_spaces(candidate)
    context = normalize_spaces(group.get("context", ""))
    target = normalize_spaces(group.get("target", ""))

    replaced_sentence = replace_first_occurrence(
        context=context,
        target=target,
        candidate=candidate,
    )

    return (
        f"Ứng viên thay thế: {candidate}\n"
        f"Câu sau khi thay: {replaced_sentence}"
    )


def get_candidate_items(group: dict[str, Any]) -> list[dict[str, Any]]:
    items = group.get("candidate_pool") or group.get("candidates") or []

    if not isinstance(items, list):
        return []

    return [item for item in items if isinstance(item, dict)]


def get_gold_candidates(group: dict[str, Any]) -> tuple[set[str], dict[str, str]]:
    gold_norms: set[str] = set()
    gold_display_by_norm: dict[str, str] = {}

    for item in get_candidate_items(group):
        candidate = normalize_spaces(item.get("candidate", ""))
        if not candidate:
            continue

        try:
            label = int(item.get("label", 0))
        except Exception:
            label = 0

        if label == 1:
            cand_norm = normalize_text(candidate)
            gold_norms.add(cand_norm)
            gold_display_by_norm[cand_norm] = candidate

    return gold_norms, gold_display_by_norm


def get_candidate_names(group: dict[str, Any]) -> list[str]:
    candidate_names: list[str] = []
    seen_norms: set[str] = set()

    for item in get_candidate_items(group):
        candidate = normalize_spaces(item.get("candidate", ""))
        if not candidate:
            continue

        cand_norm = normalize_text(candidate)
        if not cand_norm or cand_norm in seen_norms:
            continue

        seen_norms.add(cand_norm)
        candidate_names.append(candidate)

    return candidate_names


def reciprocal_rank(ranked_candidates: list[dict[str, Any]], gold_norms: set[str]) -> float:
    for idx, item in enumerate(ranked_candidates, start=1):
        if normalize_text(item["candidate"]) in gold_norms:
            return 1.0 / idx

    return 0.0


def hit_at_k(
    ranked_candidates: list[dict[str, Any]],
    gold_norms: set[str],
    k: int,
) -> int:
    for item in ranked_candidates[:k]:
        if normalize_text(item["candidate"]) in gold_norms:
            return 1

    return 0


def evaluate(args: argparse.Namespace) -> None:
    log("=" * 80)
    log("EVALUATE TASK B SUBSTITUTE RERANKER")
    log("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    log(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"CUDA device: {torch.cuda.get_device_name(0)}")

    test_path = Path(args.test_file)
    model_path = Path(args.model_path)
    out_dir = Path(args.out_dir)

    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found: {test_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    log("\nConfig")
    log("-" * 80)
    log(f"TEST_FILE: {test_path}")
    log(f"MODEL_PATH: {model_path}")
    log(f"OUT_DIR: {out_dir}")
    log(f"MAX_LENGTH: {args.max_length}")
    log(f"BATCH_SIZE: {args.batch_size}")
    log(f"TOP_ERROR_LIMIT: {args.top_error_limit}")
    log(f"DEVICE: {device}")

    log("\nLoading test set...")
    test_groups = load_jsonl(test_path)
    log(f"Test groups: {len(test_groups)}")

    log("\nLoading model...")
    model = CrossEncoder(
        str(model_path),
        max_length=args.max_length,
        device=device,
    )
    model.tokenizer.model_max_length = args.max_length
    log("Model loaded.")

    total = 0
    top1 = 0
    top3 = 0
    top5 = 0
    mrr_sum = 0.0

    empty_gold = 0
    empty_candidates = 0
    prediction_errors = 0

    predictions: list[dict[str, Any]] = []
    error_cases: list[dict[str, Any]] = []

    start = time.time()

    log("\nEvaluating...\n")

    for idx, group in enumerate(test_groups, start=1):
        group_id = group.get("group_id", f"group_{idx}")
        gold_norms, gold_display_by_norm = get_gold_candidates(group)

        if not gold_norms:
            empty_gold += 1
            continue

        candidate_names = get_candidate_names(group)

        if not candidate_names:
            empty_candidates += 1
            continue

        text_a = build_text_a(group)
        pairs = [
            [
                text_a,
                build_text_b(candidate, group),
            ]
            for candidate in candidate_names
        ]

        try:
            scores = model.predict(
                pairs,
                batch_size=args.batch_size,
                show_progress_bar=False,
            )
        except Exception as exc:
            prediction_errors += 1
            log(f"[WARN] Prediction error at group {group_id}: {exc}")
            continue

        ranked = sorted(
            [
                {
                    "candidate": candidate,
                    "score": float(score),
                    "label": 1 if normalize_text(candidate) in gold_norms else 0,
                }
                for candidate, score in zip(candidate_names, scores)
            ],
            key=lambda x: x["score"],
            reverse=True,
        )

        total += 1

        h1 = hit_at_k(ranked, gold_norms, 1)
        h3 = hit_at_k(ranked, gold_norms, 3)
        h5 = hit_at_k(ranked, gold_norms, 5)
        rr = reciprocal_rank(ranked, gold_norms)

        top1 += h1
        top3 += h3
        top5 += h5
        mrr_sum += rr

        pred_row = {
            "group_id": group_id,
            "source_type": group.get("source_type", ""),
            "source_uid": group.get("source_uid", ""),
            "gold_sense_uid": group.get("gold_sense_uid", ""),
            "taskA_gold_uid": group.get("taskA_gold_uid", ""),
            "context": group.get("context", ""),
            "target": group.get("target", ""),
            "target_normalized": group.get("target_normalized", ""),
            "pos": group.get("pos", ""),
            "sense_gloss": group.get("sense_gloss", ""),
            "definition": group.get("definition", ""),
            "gold": sorted(gold_display_by_norm.values()),
            "candidate_count": len(candidate_names),
            "top_predictions": ranked[:10],
            "top1_hit": h1,
            "top3_hit": h3,
            "top5_hit": h5,
            "rr": rr,
        }
        predictions.append(pred_row)

        if h1 == 0:
            error_cases.append(pred_row)

        if idx % 50 == 0 or idx == len(test_groups):
            cur_top1 = round(top1 / total, 4) if total else 0.0
            cur_top3 = round(top3 / total, 4) if total else 0.0
            cur_top5 = round(top5 / total, 4) if total else 0.0
            cur_mrr = round(mrr_sum / total, 4) if total else 0.0

            log(
                f"[{idx}/{len(test_groups)}] "
                f"Top1={cur_top1} Top3={cur_top3} Top5={cur_top5} MRR={cur_mrr}"
            )

    elapsed = time.time() - start

    metrics = {
        "task": "Task B",
        "method": "crossencoder_v1",
        "result_type": "model_evaluation",
        "description": "Task B CrossEncoder substitute reranker evaluated by Top-k Accuracy and MRR on ranking groups.",
        "config": {
            "test_file": str(test_path),
            "model_path": str(model_path),
            "out_dir": str(out_dir),
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "top_error_limit": args.top_error_limit,
            "device": device,
        },
        "results": {
            "ranking_test": {
                "total": total,
                "top1": round(top1 / total, 6) if total else 0.0,
                "top3": round(top3 / total, 6) if total else 0.0,
                "top5": round(top5 / total, 6) if total else 0.0,
                "mrr": round(mrr_sum / total, 6) if total else 0.0,
                "empty_gold": empty_gold,
                "empty_candidates": empty_candidates,
                "prediction_errors": prediction_errors,
                "time_seconds": round(elapsed, 2),
            }
        },
    }

    save_json(metrics, out_dir / "metrics.json")
    save_jsonl(predictions, out_dir / "predictions.jsonl")
    save_jsonl(error_cases[:args.top_error_limit], out_dir / "error_cases.jsonl")

    log("\n" + "=" * 80)
    log("TASK B RERANKER RESULTS")
    log("=" * 80)

    result = metrics["results"]["ranking_test"]
    log(f"Total: {result['total']}")
    log(f"Top1 : {result['top1']}")
    log(f"Top3 : {result['top3']}")
    log(f"Top5 : {result['top5']}")
    log(f"MRR  : {result['mrr']}")
    log(f"Empty gold: {empty_gold}")
    log(f"Empty candidates: {empty_candidates}")
    log(f"Prediction errors: {prediction_errors}")
    log(f"Time: {round(elapsed, 2)} seconds")

    log(f"\nSaved metrics: {out_dir / 'metrics.json'}")
    log(f"Saved predictions: {out_dir / 'predictions.jsonl'}")
    log(f"Saved errors: {out_dir / 'error_cases.jsonl'}")
    log("=" * 80)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Task B CrossEncoder substitute reranker."
    )

    parser.add_argument("--test-file", default=DEFAULT_TEST_FILE)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)

    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--top-error-limit", type=int, default=DEFAULT_TOP_ERROR_LIMIT)

    args, unknown = parser.parse_known_args()

    if unknown:
        print("[INFO] Ignored unknown notebook args:", unknown)

    return args


def main() -> None:
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()