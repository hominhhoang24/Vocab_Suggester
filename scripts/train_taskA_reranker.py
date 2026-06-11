# train_taskA_reranker.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from sentence_transformers import InputExample
from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers.cross_encoder.evaluation import CrossEncoderClassificationEvaluator


# ============================================================
# DEFAULT CONFIG - TASK A TRAIN
# ============================================================

DEFAULT_TRAIN_FILE = "data/taskA/taskA_train.jsonl"
DEFAULT_DEV_FILE = "data/taskA/taskA_dev.jsonl"
DEFAULT_POOL_FILE = "data/final/kb_gold_uid.jsonl"

DEFAULT_MODEL_NAME = "thanhtantran/Vietnamese_Reranker"
DEFAULT_OUT_DIR = "models/taskA_vietnamese_reranker"

DEFAULT_EPOCHS = 2
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_NEGATIVES = 6
DEFAULT_MAX_LENGTH = 512

DEFAULT_LEARNING_RATE = 1e-5
DEFAULT_WARMUP_RATIO = 0.1
DEFAULT_EVALUATION_STEPS = 100
DEFAULT_SEED = 42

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
# POOL MAP
# ============================================================

def build_entry_map(
    pool_rows: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, int]]:
    entry_text_by_uid: dict[str, str] = {}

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

    stats = {
        "pool_rows": len(pool_rows),
        "pool_entries": len(entry_text_by_uid),
        "pool_missing_uid": missing_uid,
        "pool_duplicate_uid": duplicate_uid,
    }

    return entry_text_by_uid, stats


# ============================================================
# TRAIN / DEV PAIR BUILDING
# ============================================================

def get_candidate_uids(
    sample: dict[str, Any],
    pool_field: str = "candidate_uid_pool",
) -> list[str]:
    out = []
    seen = set()

    for uid in safe_list(sample.get(pool_field, [])):
        uid = normalize_spaces(uid)

        if not uid or uid in seen:
            continue

        seen.add(uid)
        out.append(uid)

    return out


def build_pair_examples(
    task_rows: list[dict[str, Any]],
    entry_text_by_uid: dict[str, str],
    max_negatives: int,
    seed: int,
) -> tuple[list[InputExample], dict[str, int]]:
    rng = random.Random(seed)
    examples: list[InputExample] = []

    stats = {
        "task_samples": len(task_rows),
        "pairs": 0,
        "positive_pairs": 0,
        "negative_pairs": 0,
        "missing_positive": 0,
        "empty_candidate_pool": 0,
        "samples_without_negative": 0,
    }

    for sample in task_rows:
        context = build_context_text(sample)
        gold_uid = normalize_spaces(sample.get("gold_uid", ""))
        candidate_pool = get_candidate_uids(sample, "candidate_uid_pool")

        if not candidate_pool:
            stats["empty_candidate_pool"] += 1

        if gold_uid not in entry_text_by_uid:
            stats["missing_positive"] += 1
            continue

        examples.append(
            InputExample(
                texts=[context, entry_text_by_uid[gold_uid]],
                label=1.0,
            )
        )
        stats["positive_pairs"] += 1

        neg_uids = [
            uid
            for uid in candidate_pool
            if uid != gold_uid and uid in entry_text_by_uid
        ]

        rng.shuffle(neg_uids)
        neg_uids = neg_uids[:max_negatives]

        if not neg_uids:
            stats["samples_without_negative"] += 1

        for neg_uid in neg_uids:
            examples.append(
                InputExample(
                    texts=[context, entry_text_by_uid[neg_uid]],
                    label=0.0,
                )
            )
            stats["negative_pairs"] += 1

    stats["pairs"] = len(examples)

    return examples, stats


def build_classification_evaluator(
    dev_rows: list[dict[str, Any]],
    entry_text_by_uid: dict[str, str],
    max_negatives: int,
    seed: int,
) -> tuple[CrossEncoderClassificationEvaluator, dict[str, int]]:
    examples, stats = build_pair_examples(
        task_rows=dev_rows,
        entry_text_by_uid=entry_text_by_uid,
        max_negatives=max_negatives,
        seed=seed,
    )

    sentence_pairs = [example.texts for example in examples]
    labels = [int(example.label) for example in examples]

    evaluator = CrossEncoderClassificationEvaluator(
        sentence_pairs=sentence_pairs,
        labels=labels,
        name="taskA_dev_pair_classification",
    )

    stats = dict(stats)
    stats["dev_pairs"] = len(labels)

    return evaluator, stats


# ============================================================
# DEVICE / SEED
# ============================================================

def setup_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_device_info() -> str:
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        log(f"CUDA available: {device_name}")
        return "cuda"

    log("CUDA not available. Training will run on CPU.")
    return "cpu"


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Task A CrossEncoder sense reranker."
    )

    parser.add_argument("--train-file", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--dev-file", default=DEFAULT_DEV_FILE)
    parser.add_argument("--pool-file", default=DEFAULT_POOL_FILE)

    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)

    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-negatives", type=int, default=DEFAULT_MAX_NEGATIVES)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)

    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--warmup-ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    parser.add_argument("--evaluation-steps", type=int, default=DEFAULT_EVALUATION_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Tắt mixed precision. Mặc định dùng AMP nếu có CUDA.",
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
    setup_seed(args.seed)

    log("=" * 80)
    log("TRAIN TASK A SENSE RERANKER")
    log("=" * 80)

    device = print_device_info()
    use_amp = (device == "cuda") and (not args.no_amp)

    train_path = Path(args.train_file)
    dev_path = Path(args.dev_file)
    pool_path = Path(args.pool_file)
    out_dir = Path(args.out_dir)

    for path in [train_path, dev_path, pool_path]:
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    log("\nConfig")
    log("-" * 80)
    log(f"TRAIN_FILE: {train_path}")
    log(f"DEV_FILE: {dev_path}")
    log(f"POOL_FILE: {pool_path}")
    log(f"MODEL_NAME: {args.model_name}")
    log(f"OUT_DIR: {out_dir}")
    log(f"EPOCHS: {args.epochs}")
    log(f"BATCH_SIZE: {args.batch_size}")
    log(f"MAX_NEGATIVES: {args.max_negatives}")
    log(f"MAX_LENGTH: {args.max_length}")
    log(f"LEARNING_RATE: {args.learning_rate}")
    log(f"WARMUP_RATIO: {args.warmup_ratio}")
    log(f"EVALUATION_STEPS: {args.evaluation_steps}")
    log(f"DEVICE: {device}")
    log(f"USE_AMP: {use_amp}")

    log("\nLoading pool...")
    pool_rows = load_jsonl(pool_path)
    entry_text_by_uid, pool_stats = build_entry_map(pool_rows)

    for key, value in pool_stats.items():
        log(f"{key}: {value}")

    if pool_stats["pool_entries"] == 0:
        raise ValueError(
            "Pool không có UID hợp lệ. Hãy dùng file kb_gold_uid.jsonl, không dùng kb_gold_cleaned.jsonl."
        )

    log("\nLoading taskA train/dev datasets...")
    train_rows = load_jsonl(train_path)
    dev_rows = load_jsonl(dev_path)

    log(f"Train samples: {len(train_rows)}")
    log(f"Dev samples: {len(dev_rows)}")

    log("\nBuilding train pairs...")
    train_examples, train_stats = build_pair_examples(
        task_rows=train_rows,
        entry_text_by_uid=entry_text_by_uid,
        max_negatives=args.max_negatives,
        seed=args.seed,
    )

    for key, value in train_stats.items():
        log(f"train_{key}: {value}")

    if not train_examples:
        raise ValueError("Không có training pair nào. Kiểm tra lại Task A dataset.")

    log("\nBuilding dev evaluator...")
    evaluator, dev_pair_stats = build_classification_evaluator(
        dev_rows=dev_rows,
        entry_text_by_uid=entry_text_by_uid,
        max_negatives=args.max_negatives,
        seed=args.seed + 1,
    )

    for key, value in dev_pair_stats.items():
        log(f"dev_{key}: {value}")

    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=args.batch_size,
        num_workers=0,
    )

    total_steps = len(train_dataloader) * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    log("\nDataloader")
    log("-" * 80)
    log(f"Batches per epoch: {len(train_dataloader)}")
    log(f"Total steps: {total_steps}")
    log(f"Warmup steps: {warmup_steps}")

    log("\nLoading CrossEncoder model...")
    model = CrossEncoder(
        args.model_name,
        num_labels=1,
        max_length=args.max_length,
        device=device,
    )
    model.tokenizer.model_max_length = args.max_length

    log("\nTraining...")
    fit_kwargs = dict(
        train_dataloader=train_dataloader,
        evaluator=evaluator,
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        evaluation_steps=args.evaluation_steps,
        output_path=str(out_dir),
        save_best_model=True,
        show_progress_bar=True,
        optimizer_params={"lr": args.learning_rate},
    )

    try:
        model.fit(**fit_kwargs, use_amp=use_amp)
    except TypeError:
        if use_amp:
            log("[WARN] Phiên bản sentence-transformers không hỗ trợ use_amp, train lại không AMP.")
        model.fit(**fit_kwargs)

    log("\nBest model was saved during training.")

    training_report = {
        "task": "Task A",
        "result_type": "training_report",
        "description": "Training report. Final Top-k/MRR evaluation is done by evaluate_taskA_reranker.py.",
        "train_file": str(train_path),
        "dev_file": str(dev_path),
        "pool_file": str(pool_path),
        "model_name": args.model_name,
        "out_dir": str(out_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_negatives": args.max_negatives,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "evaluation_steps": args.evaluation_steps,
        "seed": args.seed,
        "device": device,
        "use_amp": use_amp,
        "pool_stats": pool_stats,
        "train_stats": train_stats,
        "dev_pair_stats": dev_pair_stats,
    }

    save_json(training_report, out_dir / "training_report.json")

    log("\nDONE.")
    log(f"Saved model to: {out_dir}")
    log(f"Saved training report to: {out_dir / 'training_report.json'}")


if __name__ == "__main__":
    main()