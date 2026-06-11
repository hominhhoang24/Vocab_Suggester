# evaluate_taskAB_pipeline_clean.py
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


# ============================================================
# DEFAULT CONFIG - TASK A -> TASK B PIPELINE EVALUATION
# ============================================================
# Lưu ý: metric chính của pipeline phải tính trên TaskB TEST set.
# taskB_all chỉ dùng để tạo map UID -> gloss/POS sạch, không dùng để tính Top-k/MRR.

DEFAULT_TEST_FILE = "data/taskB/taskB_ranking_test.jsonl"

DEFAULT_TASKB_ALL_FILE = "data/taskB/taskB_ranking_all.jsonl"
DEFAULT_TASKB_TRAIN_FILE = "data/taskB/taskB_ranking_train.jsonl"
DEFAULT_TASKB_DEV_FILE = "data/taskB/taskB_ranking_dev.jsonl"
DEFAULT_TASKB_TEST_FILE = DEFAULT_TEST_FILE

DEFAULT_KB_FILE = "data/final/kb_gold_uid.jsonl"

DEFAULT_TASK_A_MODEL_PATH = "models/taskA_vietnamese_reranker"
DEFAULT_TASK_B_MODEL_PATH = "models/taskB_vietnamese_reranker"

DEFAULT_OUT_DIR = "results/taskAB_pipeline"

DEFAULT_MAX_LENGTH_A = 512
DEFAULT_MAX_LENGTH_B = 512

DEFAULT_BATCH_SIZE_A = 16
DEFAULT_BATCH_SIZE_B = 16

DEFAULT_TOP_ERROR_LIMIT = 200

# Task A lúc build/evaluate dùng pool đã lọc gold/silver.
# Pipeline cũng lọc KB như vậy để tránh sense bronze/nhiễu làm sai bước chọn nghĩa.
ALLOWED_KB_TIERS = {"gold", "silver"}


# ============================================================
# UTILS
# ============================================================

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


# ============================================================
# KB INDEX
# ============================================================

def get_uid(row: dict[str, Any]) -> str:
    return normalize_spaces(
        row.get("uid", "")
        or row.get("sense_uid", "")
        or row.get("source_uid", "")
        or row.get("gold_sense_uid", "")
        or row.get("taskA_gold_uid", "")
    )


def get_entry_id(row: dict[str, Any]) -> str:
    return normalize_spaces(
        row.get("source_entry_id", "")
        or row.get("entry_id", "")
        or row.get("selected_entry_id", "")
    )


def get_target(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("target", "") or row.get("target_normalized", ""))


def get_target_norm(row: dict[str, Any]) -> str:
    return normalize_text(row.get("target_normalized", "") or row.get("target", ""))


def get_pos(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("pos", "") or row.get("gold_pos", "") or row.get("selected_pos", ""))


def get_kb_tier(row: dict[str, Any]) -> str:
    return normalize_text(row.get("kb_tier", "") or row.get("tier", ""))


def get_row_gloss(row: dict[str, Any]) -> str:
    return normalize_spaces(
        row.get("sense_gloss", "")
        or row.get("selected_gloss", "")
        or row.get("gloss", "")
        or row.get("gold_gloss", "")
        or row.get("definition", "")
        or row.get("definition_source", "")
        or row.get("gold_definition", "")
    )


def build_kb_index(
    kb_rows: list[dict[str, Any]],
    allowed_tiers: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """
    Build index target -> candidate sense rows cho Task A trong pipeline.

    Nếu KB có trường kb_tier/tier thì chỉ giữ các dòng thuộc allowed_tiers.
    Dòng không có tier hoặc tier không thuộc allowed_tiers bị bỏ để đồng bộ với
    tập Task A đã build từ pool gold/silver.
    """
    allowed_tiers = allowed_tiers or set()

    target_to_rows: dict[str, list[dict[str, Any]]] = {}
    seen_uid_by_target: dict[str, set[str]] = {}

    stats = {
        "kb_rows_seen": 0,
        "kb_rows_kept": 0,
        "missing_uid": 0,
        "missing_target": 0,
        "missing_gloss": 0,
        "tier_not_allowed": 0,
        "duplicate_uid_for_target": 0,
        "allowed_tiers": sorted(allowed_tiers),
    }

    for row in kb_rows:
        stats["kb_rows_seen"] += 1

        tier = get_kb_tier(row)
        if allowed_tiers and tier not in allowed_tiers:
            stats["tier_not_allowed"] += 1
            continue

        target_norm = get_target_norm(row)
        uid = get_uid(row)
        gloss = get_row_gloss(row)

        if not target_norm:
            stats["missing_target"] += 1
            continue

        if not uid:
            stats["missing_uid"] += 1
            continue

        if not gloss:
            stats["missing_gloss"] += 1
            continue

        seen_uid_by_target.setdefault(target_norm, set())

        if uid in seen_uid_by_target[target_norm]:
            stats["duplicate_uid_for_target"] += 1
            continue

        seen_uid_by_target[target_norm].add(uid)
        target_to_rows.setdefault(target_norm, []).append(row)
        stats["kb_rows_kept"] += 1

    stats["target_count"] = len(target_to_rows)

    return target_to_rows, stats


# ============================================================
# TASK B CLEAN GLOSS MAP
# ============================================================

def get_taskb_uid(row: dict[str, Any]) -> str:
    return normalize_spaces(
        row.get("selected_sense_uid", "")
        or row.get("gold_sense_uid", "")
        or row.get("taskA_gold_uid", "")
        or row.get("source_uid", "")
        or row.get("uid", "")
    )


def get_taskb_clean_gloss(row: dict[str, Any]) -> str:
    return normalize_spaces(
        row.get("sense_gloss", "")
        or row.get("selected_gloss", "")
        or row.get("definition", "")
    )


def get_taskb_clean_pos(row: dict[str, Any]) -> str:
    return normalize_spaces(row.get("pos", "") or row.get("selected_pos", ""))


def build_clean_gloss_map(taskb_rows: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, str]]:
    uid_to_gloss: dict[str, str] = {}
    uid_to_pos: dict[str, str] = {}

    for row in taskb_rows:
        uid = get_taskb_uid(row)
        gloss = get_taskb_clean_gloss(row)
        pos = get_taskb_clean_pos(row)

        if uid and gloss:
            uid_to_gloss.setdefault(uid, gloss)

        if uid and pos:
            uid_to_pos.setdefault(uid, pos)

    return uid_to_gloss, uid_to_pos


def load_taskb_clean_gloss_sources(args: argparse.Namespace) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    all_path = Path(args.taskb_all_file)
    source_files: list[str] = []
    rows: list[dict[str, Any]] = []

    if all_path.exists():
        log(f"Loading TaskB clean gloss file: {all_path}")
        rows = load_jsonl(all_path)
        source_files.append(str(all_path))
    else:
        log("TaskB all file not found, fallback to train/dev/test clean gloss files.")

        for path_str in [args.taskb_train_file, args.taskb_dev_file, args.taskb_test_file]:
            path = Path(path_str)

            if path.exists():
                log(f"Loading TaskB clean gloss file: {path}")
                rows.extend(load_jsonl(path))
                source_files.append(str(path))
            else:
                log(f"[WARN] TaskB clean gloss file not found: {path}")

    uid_to_gloss, uid_to_pos = build_clean_gloss_map(rows)

    report = {
        "clean_gloss_source_files": source_files,
        "clean_gloss_rows": len(rows),
        "clean_gloss_uid_count": len(uid_to_gloss),
        "clean_pos_uid_count": len(uid_to_pos),
    }

    return uid_to_gloss, uid_to_pos, report


# ============================================================
# TASK A FORMAT
# ============================================================

def build_taskA_text_a(context: str, target: str) -> str:
    return (
        "Nhiệm vụ: chọn nghĩa đúng của từ mục tiêu trong ngữ cảnh tiếng Việt.\n"
        f"Câu: {context}\n"
        f"Từ mục tiêu: {target}\n"
        "Tiêu chí: nghĩa được chọn phải khớp với cách dùng của từ mục tiêu trong câu."
    )


def build_taskA_text_b(row: dict[str, Any]) -> str:
    target = get_target(row)
    pos = get_pos(row)
    gloss = get_row_gloss(row)

    return (
        f"Từ: {target}\n"
        f"Từ loại: {pos}\n"
        f"Nghĩa ứng viên: {gloss}"
    )


def select_sense_with_taskA(
    taskA_model: CrossEncoder,
    target_to_rows: dict[str, list[dict[str, Any]]],
    context: str,
    target: str,
    batch_size: int,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    target_norm = normalize_text(target)
    sense_rows = target_to_rows.get(target_norm, [])

    if not sense_rows:
        return None, []

    text_a = build_taskA_text_a(context, target)
    pairs = [[text_a, build_taskA_text_b(row)] for row in sense_rows]

    scores = taskA_model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )

    ranked = []

    for row, score in zip(sense_rows, scores):
        ranked.append({
            "uid": get_uid(row),
            "entry_id": get_entry_id(row),
            "target": get_target(row),
            "pos": get_pos(row),
            "gloss": get_row_gloss(row),
            "score": float(score),
            "row": row,
        })

    ranked.sort(key=lambda x: x["score"], reverse=True)

    best = ranked[0]

    selected = {
        "selected_sense_uid": best["uid"],
        "selected_entry_id": best["entry_id"],
        "selected_gloss": best["gloss"],
        "selected_pos": best["pos"],
        "taskA_score": best["score"],
        "row": best["row"],
    }

    return selected, ranked


# ============================================================
# TASK B FORMAT
# ============================================================

def build_taskB_text_a(
    context: str,
    target: str,
    pos: str,
    selected_gloss: str,
) -> str:
    return (
        "Nhiệm vụ: đánh giá ứng viên có thể thay thế từ mục tiêu trong câu tiếng Việt hay không.\n"
        f"Câu gốc: {context}\n"
        f"Từ cần thay: {target}\n"
        f"Từ loại: {pos}\n"
        f"Nghĩa của từ cần thay trong ngữ cảnh: {selected_gloss}\n"
        "Tiêu chí: ứng viên phải gần nghĩa, đúng từ loại, hợp ngữ cảnh và làm câu sau khi thay vẫn tự nhiên."
    )


def build_taskB_text_b(candidate: str, context: str, target: str) -> str:
    candidate = normalize_spaces(candidate)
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
    names: list[str] = []
    seen_norms: set[str] = set()

    for item in get_candidate_items(group):
        candidate = normalize_spaces(item.get("candidate", ""))

        if not candidate:
            continue

        cand_norm = normalize_text(candidate)

        if not cand_norm or cand_norm in seen_norms:
            continue

        seen_norms.add(cand_norm)
        names.append(candidate)

    return names


def rank_candidates_with_taskB(
    taskB_model: CrossEncoder,
    context: str,
    target: str,
    pos: str,
    selected_gloss: str,
    candidates: list[str],
    gold_norms: set[str],
    batch_size: int,
) -> list[dict[str, Any]]:
    text_a = build_taskB_text_a(
        context=context,
        target=target,
        pos=pos,
        selected_gloss=selected_gloss,
    )

    pairs = [
        [
            text_a,
            build_taskB_text_b(candidate, context, target),
        ]
        for candidate in candidates
    ]

    scores = taskB_model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )

    ranked = []

    for candidate, score in zip(candidates, scores):
        ranked.append({
            "candidate": candidate,
            "score": float(score),
            "label": 1 if normalize_text(candidate) in gold_norms else 0,
        })

    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked


# ============================================================
# METRICS
# ============================================================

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


# ============================================================
# EVALUATE PIPELINE
# ============================================================

def get_group_gold_uid(group: dict[str, Any]) -> str:
    return normalize_spaces(
        group.get("gold_sense_uid", "")
        or group.get("taskA_gold_uid", "")
        or group.get("source_uid", "")
        or group.get("selected_sense_uid", "")
        or group.get("uid", "")
    )


def evaluate(args: argparse.Namespace) -> None:
    log("=" * 80)
    log("EVALUATE TASK A -> TASK B PIPELINE")
    log("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    log(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"CUDA device: {torch.cuda.get_device_name(0)}")

    test_path = Path(args.test_file)
    kb_path = Path(args.kb_file)
    taskA_model_path = Path(args.taskA_model_path)
    taskB_model_path = Path(args.taskB_model_path)
    out_dir = Path(args.out_dir)

    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found: {test_path}")

    if not kb_path.exists():
        raise FileNotFoundError(f"KB file not found: {kb_path}")

    if not taskA_model_path.exists():
        raise FileNotFoundError(f"Task A model path not found: {taskA_model_path}")

    if not taskB_model_path.exists():
        raise FileNotFoundError(f"Task B model path not found: {taskB_model_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    log("\nConfig")
    log("-" * 80)
    log(f"TEST_FILE: {test_path}")
    log(f"TASKB_ALL_FILE: {args.taskb_all_file}")
    log(f"TASKB_TRAIN_FILE: {args.taskb_train_file}")
    log(f"TASKB_DEV_FILE: {args.taskb_dev_file}")
    log(f"TASKB_TEST_FILE: {args.taskb_test_file}")
    log(f"KB_FILE: {kb_path}")
    log(f"TASK_A_MODEL_PATH: {taskA_model_path}")
    log(f"TASK_B_MODEL_PATH: {taskB_model_path}")
    log(f"OUT_DIR: {out_dir}")
    log(f"MAX_LENGTH_A: {args.max_length_a}")
    log(f"MAX_LENGTH_B: {args.max_length_b}")
    log(f"BATCH_SIZE_A: {args.batch_size_a}")
    log(f"BATCH_SIZE_B: {args.batch_size_b}")
    log(f"DEVICE: {device}")

    log("\nLoading test groups...")
    test_groups = load_jsonl(test_path)
    log(f"Test groups: {len(test_groups)}")

    log("\nLoading KB...")
    kb_rows = load_jsonl(kb_path)
    log(f"KB rows: {len(kb_rows)}")

    log("Building KB target index...")
    target_to_rows, kb_index_report = build_kb_index(
        kb_rows,
        allowed_tiers=ALLOWED_KB_TIERS,
    )
    log(f"KB index stats: {kb_index_report}")
    log(f"Targets in KB index: {len(target_to_rows)}")

    log("\nLoading TaskB clean gloss mapping...")
    uid_to_clean_gloss, uid_to_clean_pos, clean_gloss_report = load_taskb_clean_gloss_sources(args)
    log(f"Clean gloss source files: {clean_gloss_report.get('clean_gloss_source_files', [])}")
    log(f"Clean gloss rows: {clean_gloss_report.get('clean_gloss_rows', 0)}")
    log(f"Clean gloss UID map: {len(uid_to_clean_gloss)}")
    log(f"Clean POS UID map: {len(uid_to_clean_pos)}")

    log("\nLoading Task A model...")
    taskA_model = CrossEncoder(
        str(taskA_model_path),
        max_length=args.max_length_a,
        device=device,
    )
    taskA_model.tokenizer.model_max_length = args.max_length_a
    log("Task A model loaded.")

    log("\nLoading Task B model...")
    taskB_model = CrossEncoder(
        str(taskB_model_path),
        max_length=args.max_length_b,
        device=device,
    )
    taskB_model.tokenizer.model_max_length = args.max_length_b
    log("Task B model loaded.")

    total = 0
    top1 = 0
    top3 = 0
    top5 = 0
    mrr_sum = 0.0

    no_sense = 0
    empty_gold = 0
    empty_candidates = 0
    prediction_errors = 0
    skipped_missing_context_target = 0

    taskA_gold_uid_hit = 0
    taskA_gold_uid_total = 0

    clean_gloss_used = 0
    raw_gloss_used = 0

    predictions: list[dict[str, Any]] = []
    error_cases: list[dict[str, Any]] = []

    start = time.time()

    log("\nEvaluating pipeline...\n")

    for idx, group in enumerate(test_groups, start=1):
        context = normalize_spaces(group.get("context", ""))
        target = normalize_spaces(group.get("target", ""))
        gold_uid = get_group_gold_uid(group)

        if not context or not target:
            skipped_missing_context_target += 1
            continue

        gold_norms, gold_display_by_norm = get_gold_candidates(group)

        if not gold_norms:
            empty_gold += 1
            continue

        candidate_names = get_candidate_names(group)

        if not candidate_names:
            empty_candidates += 1
            continue

        try:
            selected_sense, ranked_senses = select_sense_with_taskA(
                taskA_model=taskA_model,
                target_to_rows=target_to_rows,
                context=context,
                target=target,
                batch_size=args.batch_size_a,
            )

            if selected_sense is None:
                no_sense += 1
                continue

            selected_uid = selected_sense["selected_sense_uid"]
            raw_selected_gloss = selected_sense["selected_gloss"]

            # Không dùng gold_uid/gold_group_gloss để chọn input cho Task B.
            # Trong runtime thật, hệ thống chỉ biết selected_uid do Task A chọn.
            # Vì vậy gloss/POS phải lấy theo selected_uid hoặc fallback từ KB.
            gold_group_pos = normalize_spaces(group.get("pos", ""))

            selected_gloss = uid_to_clean_gloss.get(selected_uid)
            gloss_source = "taskb_clean_uid_map"

            if selected_gloss:
                clean_gloss_used += 1
            else:
                selected_gloss = raw_selected_gloss
                gloss_source = "raw_kb_fallback"
                raw_gloss_used += 1

            selected_pos = (
                uid_to_clean_pos.get(selected_uid)
                or selected_sense.get("selected_pos", "")
                or gold_group_pos
            )

            if gold_uid:
                taskA_gold_uid_total += 1
                if selected_uid == gold_uid:
                    taskA_gold_uid_hit += 1

            ranked_candidates = rank_candidates_with_taskB(
                taskB_model=taskB_model,
                context=context,
                target=target,
                pos=selected_pos,
                selected_gloss=selected_gloss,
                candidates=candidate_names,
                gold_norms=gold_norms,
                batch_size=args.batch_size_b,
            )

        except Exception as exc:
            prediction_errors += 1
            log(f"[WARN] Error at group {group.get('group_id')}: {exc}")
            continue

        total += 1

        h1 = hit_at_k(ranked_candidates, gold_norms, 1)
        h3 = hit_at_k(ranked_candidates, gold_norms, 3)
        h5 = hit_at_k(ranked_candidates, gold_norms, 5)
        rr = reciprocal_rank(ranked_candidates, gold_norms)

        top1 += h1
        top3 += h3
        top5 += h5
        mrr_sum += rr

        pred_row = {
            "group_id": group.get("group_id", ""),
            "source_type": group.get("source_type", ""),
            "context": context,
            "target": target,
            "target_normalized": group.get("target_normalized", ""),
            "pos": group.get("pos", ""),
            "gold_sense_uid": gold_uid,
            "taskA_selected_sense_uid": selected_uid,
            "taskA_selected_entry_id": selected_sense["selected_entry_id"],
            "taskA_selected_gloss": selected_gloss,
            "taskA_raw_selected_gloss": raw_selected_gloss,
            "taskA_gloss_source": gloss_source,
            "taskA_score": selected_sense["taskA_score"],
            "gold_gloss": group.get("sense_gloss", "") or group.get("selected_gloss", "") or group.get("definition", ""),
            "gold_candidates": sorted(gold_display_by_norm.values()),
            "candidate_count": len(candidate_names),
            "top_senses": [
                {
                    "uid": x["uid"],
                    "entry_id": x["entry_id"],
                    "gloss": x["gloss"],
                    "score": x["score"],
                }
                for x in ranked_senses[:5]
            ],
            "top_predictions": ranked_candidates[:10],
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
            taskA_acc = round(taskA_gold_uid_hit / taskA_gold_uid_total, 4) if taskA_gold_uid_total else 0.0

            log(
                f"[{idx}/{len(test_groups)}] "
                f"Pipeline Top1={cur_top1} Top3={cur_top3} Top5={cur_top5} "
                f"MRR={cur_mrr} TaskA_uid_acc={taskA_acc}"
            )

    elapsed = time.time() - start

    metrics = {
        "task": "Task A -> Task B",
        "method": "pipeline_taskA_taskB",
        "result_type": "pipeline_evaluation",
        "description": (
            "Task A selects sense from gold/silver KB, then Task B reranks substitute candidates "
            "from the test ranking group. Gold UID is used only for metrics, not for choosing Task B input."
        ),
        "config": {
            "test_file": str(test_path),
            "kb_file": str(kb_path),
            "allowed_kb_tiers": sorted(ALLOWED_KB_TIERS),
            "taskA_model_path": str(taskA_model_path),
            "taskB_model_path": str(taskB_model_path),
            "taskb_all_file": args.taskb_all_file,
            "taskb_train_file": args.taskb_train_file,
            "taskb_dev_file": args.taskb_dev_file,
            "taskb_test_file": args.taskb_test_file,
            "out_dir": str(out_dir),
            "max_length_a": args.max_length_a,
            "max_length_b": args.max_length_b,
            "batch_size_a": args.batch_size_a,
            "batch_size_b": args.batch_size_b,
            "device": device,
        },
        "clean_gloss_report": clean_gloss_report,
        "kb_index_report": kb_index_report,
        "gloss_usage": {
            "clean_gloss_used": clean_gloss_used,
            "raw_gloss_used": raw_gloss_used,
            "note": "Gloss/POS for Task B is selected only from Task A selected_uid, never from gold_uid.",
        },
        "results": {
            "pipeline_test": {
                "total": total,
                "top1": round(top1 / total, 6) if total else 0.0,
                "top3": round(top3 / total, 6) if total else 0.0,
                "top5": round(top5 / total, 6) if total else 0.0,
                "mrr": round(mrr_sum / total, 6) if total else 0.0,
                "taskA_gold_uid_total": taskA_gold_uid_total,
                "taskA_gold_uid_hit": taskA_gold_uid_hit,
                "taskA_gold_uid_acc": round(taskA_gold_uid_hit / taskA_gold_uid_total, 6)
                if taskA_gold_uid_total else 0.0,
                "no_sense": no_sense,
                "empty_gold": empty_gold,
                "empty_candidates": empty_candidates,
                "prediction_errors": prediction_errors,
                "skipped_missing_context_target": skipped_missing_context_target,
                "time_seconds": round(elapsed, 2),
            }
        },
    }

    save_json(metrics, out_dir / "metrics.json")
    save_jsonl(predictions, out_dir / "predictions.jsonl")
    save_jsonl(error_cases[:args.top_error_limit], out_dir / "error_cases.jsonl")

    log("\n" + "=" * 80)
    log("TASK A -> TASK B PIPELINE RESULTS")
    log("=" * 80)

    result = metrics["results"]["pipeline_test"]
    log(f"Total: {result['total']}")
    log(f"Pipeline Top1: {result['top1']}")
    log(f"Pipeline Top3: {result['top3']}")
    log(f"Pipeline Top5: {result['top5']}")
    log(f"Pipeline MRR : {result['mrr']}")
    log(f"TaskA UID Acc: {result['taskA_gold_uid_acc']}")
    log(f"Clean gloss used: {clean_gloss_used}")
    log(f"Raw gloss fallback: {raw_gloss_used}")
    log(f"No sense: {no_sense}")
    log(f"Empty gold: {empty_gold}")
    log(f"Empty candidates: {empty_candidates}")
    log(f"Prediction errors: {prediction_errors}")
    log(f"Skipped missing context/target: {skipped_missing_context_target}")
    log(f"Time: {round(elapsed, 2)} seconds")

    log(f"\nSaved metrics: {out_dir / 'metrics.json'}")
    log(f"Saved predictions: {out_dir / 'predictions.jsonl'}")
    log(f"Saved errors: {out_dir / 'error_cases.jsonl'}")
    log("=" * 80)


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Task A -> Task B pipeline."
    )

    parser.add_argument("--test-file", default=DEFAULT_TEST_FILE)

    parser.add_argument("--taskb-all-file", default=DEFAULT_TASKB_ALL_FILE)
    parser.add_argument("--taskb-train-file", default=DEFAULT_TASKB_TRAIN_FILE)
    parser.add_argument("--taskb-dev-file", default=DEFAULT_TASKB_DEV_FILE)
    parser.add_argument("--taskb-test-file", default=DEFAULT_TASKB_TEST_FILE)

    parser.add_argument("--kb-file", default=DEFAULT_KB_FILE)

    parser.add_argument("--taskA-model-path", default=DEFAULT_TASK_A_MODEL_PATH)
    parser.add_argument("--taskB-model-path", default=DEFAULT_TASK_B_MODEL_PATH)

    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)

    parser.add_argument("--max-length-a", type=int, default=DEFAULT_MAX_LENGTH_A)
    parser.add_argument("--max-length-b", type=int, default=DEFAULT_MAX_LENGTH_B)

    parser.add_argument("--batch-size-a", type=int, default=DEFAULT_BATCH_SIZE_A)
    parser.add_argument("--batch-size-b", type=int, default=DEFAULT_BATCH_SIZE_B)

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