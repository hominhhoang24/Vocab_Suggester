# train_taskB_reranker.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from sentence_transformers import InputExample
from sentence_transformers.cross_encoder import CrossEncoder

try:
    from sentence_transformers.cross_encoder.evaluation import CEBinaryClassificationEvaluator
except Exception:
    CEBinaryClassificationEvaluator = None


# ============================================================
# DEFAULT CONFIG - TASK B TRAIN
# ============================================================

DEFAULT_TRAIN_FILE = "data/taskB/taskB_ranking_train.jsonl"
DEFAULT_DEV_FILE = "data/taskB/taskB_ranking_dev.jsonl"

DEFAULT_BASE_MODEL = "thanhtantran/Vietnamese_Reranker"
DEFAULT_OUTPUT_DIR = "models/taskB_vietnamese_reranker"

DEFAULT_EPOCHS = 2
DEFAULT_BATCH_SIZE = 4
DEFAULT_MAX_LENGTH = 512
DEFAULT_LEARNING_RATE = 1e-5
DEFAULT_WARMUP_RATIO = 0.1
DEFAULT_WEIGHT_DECAY = 0.01

# 0 nghĩa là dùng toàn bộ groups.
DEFAULT_MAX_TRAIN_GROUPS = 0
DEFAULT_MAX_DEV_GROUPS = 0

# Dataset build có thể có 10 negatives/group; khi train lấy tối đa 5 để cân bằng và nhẹ VRAM hơn.
DEFAULT_MAX_NEGATIVES_PER_GROUP = 5

DEFAULT_SEED = 42
DEFAULT_USE_EVALUATOR = True
DEFAULT_USE_AMP = True

# Evaluate khoảng 2 lần/epoch, nhưng không quá dày.
DEFAULT_MIN_EVALUATION_STEPS = 300


# ============================================================
# IO / NORMALIZATION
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
                log(f"[WARN] JSON error at {path}:{line_no}: {exc}")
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


# ============================================================
# TEXT FORMAT
# ============================================================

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


def build_text_b(candidate: str, group: dict[str, Any] | None = None) -> str:
    candidate = normalize_spaces(candidate)

    if group is None:
        return f"Ứng viên thay thế: {candidate}"

    context = normalize_spaces(group.get("context", ""))
    target = normalize_spaces(group.get("target", ""))
    replaced_sentence = replace_first_occurrence(context, target, candidate)

    return (
        f"Ứng viên thay thế: {candidate}\n"
        f"Câu sau khi thay: {replaced_sentence}"
    )


# ============================================================
# SAMPLE BUILDING
# ============================================================

def is_curated(group: dict[str, Any]) -> bool:
    return str(group.get("case_type", "")).startswith("curated")


def extract_candidates(group: dict[str, Any]) -> tuple[list[str], list[str]]:
    positives: list[str] = []
    negatives: list[str] = []
    seen_pos: set[str] = set()
    seen_neg: set[str] = set()

    candidate_items = (
        group.get("candidate_pool")
        or group.get("candidates")
        or []
    )

    for item in candidate_items:
        if not isinstance(item, dict):
            continue

        candidate = normalize_spaces(item.get("candidate", ""))
        if not candidate:
            continue

        try:
            label = int(item.get("label", 0))
        except Exception:
            label = 0

        cand_norm = normalize_text(candidate)
        target_norm = normalize_text(group.get("target", ""))

        if not cand_norm or cand_norm == target_norm:
            continue

        if label == 1:
            if cand_norm not in seen_pos:
                seen_pos.add(cand_norm)
                positives.append(candidate)
        else:
            if cand_norm not in seen_neg and cand_norm not in seen_pos:
                seen_neg.add(cand_norm)
                negatives.append(candidate)

    return positives, negatives


def select_groups(
    groups: list[dict[str, Any]],
    max_groups: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    curated_groups = [g for g in groups if is_curated(g)]
    auto_groups = [g for g in groups if not is_curated(g)]

    if max_groups and max_groups > 0:
        remain = max(0, max_groups - len(curated_groups))
        if len(auto_groups) > remain:
            auto_groups = rng.sample(auto_groups, remain)

    selected = curated_groups + auto_groups
    rng.shuffle(selected)
    return selected


def build_train_samples(
    groups: list[dict[str, Any]],
    max_groups: int,
    max_negatives_per_group: int,
    rng: random.Random,
) -> tuple[list[InputExample], Counter, int]:
    selected_groups = select_groups(groups, max_groups=max_groups, rng=rng)

    samples: list[InputExample] = []
    stat = Counter()

    for group in selected_groups:
        text_a = build_text_a(group)
        source_type = group.get("source_type", "unknown")

        positives, negatives = extract_candidates(group)
        if not positives or not negatives:
            stat["skipped_no_positive_or_negative"] += 1
            continue

        rng.shuffle(negatives)
        negatives = negatives[:max_negatives_per_group]

        selected_candidates = [(p, 1) for p in positives] + [(n, 0) for n in negatives]

        for candidate, label in selected_candidates:
            samples.append(
                InputExample(
                    texts=[text_a, build_text_b(candidate, group)],
                    label=float(label),
                )
            )
            stat[f"label_{label}"] += 1
            stat[f"source_{source_type}"] += 1

    rng.shuffle(samples)
    return samples, stat, len(selected_groups)


def build_dev_evaluator(
    groups: list[dict[str, Any]],
    max_groups: int,
    max_negatives_per_group: int,
    rng: random.Random,
    use_evaluator: bool,
) -> tuple[Any | None, int]:
    if not use_evaluator or CEBinaryClassificationEvaluator is None:
        return None, 0

    selected_groups = select_groups(groups, max_groups=max_groups, rng=rng)

    sentence_pairs: list[list[str]] = []
    labels: list[int] = []

    for group in selected_groups:
        text_a = build_text_a(group)
        positives, negatives = extract_candidates(group)

        if not positives or not negatives:
            continue

        rng.shuffle(negatives)
        negatives = negatives[:max_negatives_per_group]

        selected_candidates = [(p, 1) for p in positives] + [(n, 0) for n in negatives]

        for candidate, label in selected_candidates:
            sentence_pairs.append([text_a, build_text_b(candidate, group)])
            labels.append(label)

    if not labels:
        return None, 0

    try:
        evaluator = CEBinaryClassificationEvaluator(
            sentence_pairs=sentence_pairs,
            labels=labels,
            name="taskB-dev",
        )
    except TypeError:
        sentences1 = [pair[0] for pair in sentence_pairs]
        sentences2 = [pair[1] for pair in sentence_pairs]
        evaluator = CEBinaryClassificationEvaluator(
            sentences1,
            sentences2,
            labels,
            name="taskB-dev",
        )

    return evaluator, len(labels)


# ============================================================
# DEVICE / CLI
# ============================================================

def setup_seed(seed: int) -> random.Random:
    rng = random.Random(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    return rng


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Task B contextual substitute CrossEncoder reranker."
    )

    parser.add_argument("--train-file", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--dev-file", default=DEFAULT_DEV_FILE)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)

    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--warmup-ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)

    parser.add_argument("--max-train-groups", type=int, default=DEFAULT_MAX_TRAIN_GROUPS)
    parser.add_argument("--max-dev-groups", type=int, default=DEFAULT_MAX_DEV_GROUPS)
    parser.add_argument("--max-negatives-per-group", type=int, default=DEFAULT_MAX_NEGATIVES_PER_GROUP)

    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-evaluation-steps", type=int, default=DEFAULT_MIN_EVALUATION_STEPS)

    parser.set_defaults(use_evaluator=DEFAULT_USE_EVALUATOR)
    parser.add_argument(
        "--no-evaluator",
        dest="use_evaluator",
        action="store_false",
        help="Tắt dev evaluator trong lúc train.",
    )

    parser.set_defaults(use_amp=DEFAULT_USE_AMP)
    parser.add_argument(
        "--no-amp",
        dest="use_amp",
        action="store_false",
        help="Tắt mixed precision.",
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
    rng = setup_seed(args.seed)

    log("=" * 80)
    log("TRAIN TASK B - CONTEXTUAL SUBSTITUTE RERANKER")
    log("=" * 80)

    use_amp = bool(args.use_amp and torch.cuda.is_available())

    log(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"CUDA device: {torch.cuda.get_device_name(0)}")

    log("\nCONFIG")
    log("-" * 80)
    log(f"Train file: {args.train_file}")
    log(f"Dev file: {args.dev_file}")
    log(f"Base model: {args.base_model}")
    log(f"Output dir: {args.output_dir}")
    log(f"Epochs: {args.epochs}")
    log(f"Batch size: {args.batch_size}")
    log(f"Max length: {args.max_length}")
    log(f"Learning rate: {args.learning_rate}")
    log(f"Weight decay: {args.weight_decay}")
    log(f"Max train groups: {args.max_train_groups}")
    log(f"Max dev groups: {args.max_dev_groups}")
    log(f"Max negatives/group: {args.max_negatives_per_group}")
    log(f"Use evaluator: {args.use_evaluator}")
    log(f"Use AMP: {use_amp}")

    log("\nLoading train groups...")
    train_groups = load_jsonl(args.train_file)
    log(f"Train groups: {len(train_groups)}")

    log("\nLoading dev groups...")
    dev_groups = load_jsonl(args.dev_file)
    log(f"Dev groups: {len(dev_groups)}")

    log("\nBuilding train samples...")
    train_samples, train_stat, selected_train_groups = build_train_samples(
        groups=train_groups,
        max_groups=args.max_train_groups,
        max_negatives_per_group=args.max_negatives_per_group,
        rng=rng,
    )

    log(f"Selected train groups: {selected_train_groups}")
    log(f"Train samples: {len(train_samples)}")
    log(f"Train label stat: {{'label_1': {train_stat.get('label_1', 0)}, 'label_0': {train_stat.get('label_0', 0)}}}")
    log(f"Top train stats: {dict(train_stat.most_common(20))}")

    if not train_samples:
        raise RuntimeError("No train samples were created. Check Task B data.")

    train_dataloader = DataLoader(
        train_samples,
        shuffle=True,
        batch_size=args.batch_size,
        drop_last=False,
    )

    evaluator = None
    dev_eval_samples = 0

    if args.use_evaluator:
        log("\nBuilding dev evaluator...")
        evaluator, dev_eval_samples = build_dev_evaluator(
            groups=dev_groups,
            max_groups=args.max_dev_groups,
            max_negatives_per_group=args.max_negatives_per_group,
            rng=rng,
            use_evaluator=args.use_evaluator,
        )
        log(f"Dev evaluator samples: {dev_eval_samples}")

    warmup_steps = max(1, int(len(train_dataloader) * args.epochs * args.warmup_ratio))

    evaluation_steps = 0
    save_best_model = False

    if evaluator is not None:
        evaluation_steps = max(args.min_evaluation_steps, len(train_dataloader) // 2)
        save_best_model = True

    log(f"Warmup steps: {warmup_steps}")
    log(f"Evaluation steps: {evaluation_steps}")
    log(f"Save best model: {save_best_model}")

    log("\nLoading CrossEncoder...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(
        args.base_model,
        num_labels=1,
        max_length=args.max_length,
        device=device,
    )
    model.tokenizer.model_max_length = args.max_length
    log(f"Model device: {device}")

    log("\nTraining...")
    fit_kwargs = dict(
        train_dataloader=train_dataloader,
        evaluator=evaluator,
        epochs=args.epochs,
        evaluation_steps=evaluation_steps,
        warmup_steps=warmup_steps,
        output_path=args.output_dir,
        optimizer_params={"lr": args.learning_rate},
        weight_decay=args.weight_decay,
        save_best_model=save_best_model,
        show_progress_bar=True,
        use_amp=use_amp,
    )

    try:
        model.fit(**fit_kwargs)
    except TypeError:
        fit_kwargs.pop("weight_decay", None)
        fit_kwargs.pop("use_amp", None)
        model.fit(**fit_kwargs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not save_best_model:
        model.save(str(output_dir))
        saved_model_note = "Final model saved because no dev evaluator was used."
    else:
        saved_model_note = "Best model was saved during training by dev evaluator."

    training_report = {
        "task": "Task B",
        "result_type": "training_report",
        "description": "Training report. Final Top-k/MRR ranking evaluation should be done by evaluate_taskB_reranker.py.",
        "train_file": args.train_file,
        "dev_file": args.dev_file,
        "base_model": args.base_model,
        "output_dir": args.output_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "evaluation_steps": evaluation_steps,
        "max_train_groups": args.max_train_groups,
        "selected_train_groups": selected_train_groups,
        "max_dev_groups": args.max_dev_groups,
        "dev_eval_samples": dev_eval_samples,
        "max_negatives_per_group": args.max_negatives_per_group,
        "train_samples": len(train_samples),
        "train_stat": dict(train_stat),
        "use_evaluator": args.use_evaluator,
        "use_amp": use_amp,
        "device": device,
        "seed": args.seed,
        "saved_model_note": saved_model_note,
        "input_format": {
            "text_a": "task instruction + original sentence + target + POS + sense_gloss + criteria",
            "text_b": "candidate substitute + sentence after replacement",
        },
    }

    save_json(training_report, output_dir / "training_report.json")

    log("\nDONE.")
    log(f"Saved model to: {output_dir}")
    log(f"Saved training report to: {output_dir / 'training_report.json'}")
    log(saved_model_note)


if __name__ == "__main__":
    main()