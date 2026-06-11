from __future__ import annotations

import argparse
import json
import random
import re
import sys
import traceback
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


# ============================================================
# DEFAULT CONFIG
# ============================================================

DEFAULT_GOLD_SEED = "data/final/kb_gold_seed_final_all.jsonl"
DEFAULT_POOL_FILE = "data/final/kb_gold_uid.jsonl"

# Chỉ dùng các sense đã qua clean tốt trong KB pool để giảm nhiễu khi tạo candidate pool.
ALLOWED_POOL_TIERS = {"gold", "silver"}

# Lưu dataset/split chi tiết
DEFAULT_OUT_DIR = "data/taskA"

# Lưu kết quả đánh giá gọn
DEFAULT_NUM_NEGATIVES = 20
DEFAULT_SEED = 42

DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_DEV_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15



# ============================================================
# LOG / NORMALIZE / IO
# ============================================================

def log(msg: str) -> None:
    print(msg, flush=True)


def normalize_unicode(text: Any) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


def normalize_spaces(text: Any) -> str:
    text = normalize_unicode(text)
    text = text.replace("\ufeff", "")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", normalize_spaces(text).lower()).strip()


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


def safe_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def load_jsonl(path: Path) -> tuple[list[dict], int]:
    rows: list[dict] = []
    bad = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                bad += 1
                log(f"[WARN] Bad JSON at {path}:{line_no}: {exc}")
                continue

            if isinstance(obj, dict):
                rows.append(obj)

    return rows, bad


def save_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ============================================================
# FIELD HELPERS
# ============================================================

def get_uid(row: dict | None) -> str:
    row = row or {}
    return normalize_spaces(row.get("uid") or row.get("sense_uid") or "")


def get_entry_id(row: dict | None) -> str:
    row = row or {}
    return normalize_spaces(
        row.get("entry_id")
        or row.get("source_entry_id")
        or ""
    )


def get_target(row: dict | None) -> str:
    row = row or {}
    return normalize_spaces(
        row.get("target")
        or row.get("target_normalized")
        or ""
    )


def get_target_norm(row: dict | None) -> str:
    row = row or {}
    return normalize_text(
        row.get("target_normalized")
        or row.get("target")
        or ""
    )


def get_pos(row: dict | None) -> str:
    row = row or {}
    return normalize_pos(row.get("pos", ""))


def get_kb_tier(row: dict | None) -> str:
    row = row or {}
    return normalize_text(row.get("kb_tier") or "")


def get_gloss(row: dict | None) -> str:
    row = row or {}
    return normalize_spaces(
        row.get("gloss")
        or row.get("sense_gloss")
        or row.get("selected_gloss")
        or ""
    )


def get_definition(row: dict | None) -> str:
    row = row or {}
    return normalize_spaces(
        row.get("definition")
        or row.get("definition_source")
        or ""
    )


def get_examples(row: dict | None) -> list:
    row = row or {}
    return safe_list(
        row.get("examples")
        or row.get("examples_source")
        or []
    )


def choose_context(seed_row: dict, allow_definition_context: bool = False) -> str:
    """
    Chọn context cho Task A.

    Mặc định chỉ dùng context thật:
    1. good_contexts
    2. examples / examples_source

    Không dùng gloss/definition mặc định để tránh leakage, vì baseline lexical
    sẽ so context với gloss/definition.
    """
    for item in safe_list(seed_row.get("good_contexts", [])):
        if isinstance(item, dict):
            text = normalize_spaces(item.get("text", ""))
        else:
            text = normalize_spaces(item)

        if text:
            return text

    for item in get_examples(seed_row):
        if isinstance(item, dict):
            text = normalize_spaces(item.get("text") or item.get("sentence") or "")
        else:
            text = normalize_spaces(item)

        if text:
            return text

    if allow_definition_context:
        definition = get_definition(seed_row)
        if definition:
            return definition

        gloss = get_gloss(seed_row)
        if gloss:
            return gloss

    return ""


# ============================================================
# TOKENIZATION / SCORING
# ============================================================

TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: Any) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def jaccard_similarity(a: Any, b: Any) -> float:
    ta = set(tokenize(a))
    tb = set(tokenize(b))

    if not ta or not tb:
        return 0.0

    return len(ta & tb) / len(ta | tb)


def lexical_score(context: Any, entry: dict) -> float:
    """
    BM25-lite lexical overlap giữa context và gloss/definition.
    """
    query_tokens = tokenize(context)
    doc_text = f"{get_gloss(entry)} {get_definition(entry)}"
    doc_tokens = tokenize(doc_text)

    if not query_tokens or not doc_tokens:
        return 0.0

    tf = Counter(doc_tokens)
    doc_len = len(doc_tokens)

    avgdl = 24.0
    k1 = 1.5
    b = 0.75

    score = 0.0

    for term in query_tokens:
        freq = tf.get(term, 0)

        if freq == 0:
            continue

        numerator = freq * (k1 + 1.0)
        denominator = freq + k1 * (1.0 - b + b * doc_len / avgdl)
        score += numerator / denominator

    return float(score)


def build_entry_text(row: dict) -> str:
    parts = [
        get_target(row),
        get_pos(row),
        get_gloss(row),
        get_definition(row),
    ]

    return " [SEP] ".join([p for p in parts if p])



# ============================================================
# POOL BUILDERS
# ============================================================

def build_pool_by_uid(pool_rows: list[dict]) -> tuple[dict[str, dict], int]:
    out: dict[str, dict] = {}
    duplicated = 0

    for row in pool_rows:
        uid = get_uid(row)

        if not uid:
            continue

        if uid in out:
            duplicated += 1

        out[uid] = row

    return out, duplicated


def build_pool_by_target(pool_rows: list[dict]) -> dict[str, list[dict]]:
    pool = defaultdict(list)

    for row in pool_rows:
        target = get_target_norm(row)
        uid = get_uid(row)

        if target and uid:
            pool[target].append(row)

    return dict(pool)


def build_pool_by_pos(pool_rows: list[dict]) -> dict[str, list[dict]]:
    pool = defaultdict(list)

    for row in pool_rows:
        pos = get_pos(row)
        uid = get_uid(row)

        if pos and uid:
            pool[pos].append(row)

    return dict(pool)


def filter_pool_rows_for_taskA(pool_rows: list[dict]) -> tuple[list[dict], dict]:
    """
    Lọc KB pool trước khi tạo candidate_uid_pool cho Task A.

    Lý do:
    - kb_gold_uid.jsonl là KB đầy đủ, vẫn có nhiều dòng bronze/nhiễu.
    - Task A nên chọn nghĩa trên các sense có chất lượng tốt hơn.
    """
    filtered: list[dict] = []
    stats = Counter()

    for row in pool_rows:
        stats["seen"] += 1

        uid = get_uid(row)
        if not uid:
            stats["missing_uid"] += 1
            continue

        tier = get_kb_tier(row)
        if tier and tier not in ALLOWED_POOL_TIERS:
            stats["tier_not_allowed"] += 1
            continue

        if get_pos(row) in {"", "unknown", "any"}:
            stats["invalid_pos"] += 1
            continue

        if not get_gloss(row) and not get_definition(row):
            stats["missing_gloss_definition"] += 1
            continue

        filtered.append(row)
        stats["kept"] += 1

    return filtered, dict(stats)


# ============================================================
# GOLD MATCHING
# ============================================================

def find_gold_row_in_pool(
    seed_row: dict,
    pool_by_uid: dict[str, dict],
    pool_by_target: dict[str, list[dict]],
) -> dict | None:
    """
    Match gold seed với KB pool mới.

    Ưu tiên:
    1. uid / sense_uid
    2. source_entry_id / entry_id
    3. target + pos + gloss/definition similarity
    """
    uid = get_uid(seed_row)

    if uid and uid in pool_by_uid:
        return pool_by_uid[uid]

    seed_entry_id = get_entry_id(seed_row)
    target_norm = get_target_norm(seed_row)
    pos = get_pos(seed_row)
    gloss = get_gloss(seed_row)
    definition = get_definition(seed_row)

    candidates = pool_by_target.get(target_norm, [])

    if not candidates:
        return None

    best = None
    best_score = -1.0

    for row in candidates:
        score = 0.0

        if seed_entry_id and get_entry_id(row) == seed_entry_id:
            score += 5.0

        if get_pos(row) == pos:
            score += 3.0

        if get_gloss(row) == gloss and gloss:
            score += 3.0

        if get_definition(row) == definition and definition:
            score += 3.0

        score += jaccard_similarity(gloss, get_gloss(row))
        score += jaccard_similarity(definition, get_definition(row))

        if score > best_score:
            best_score = score
            best = row

    return best


# ============================================================
# SPLIT
# ============================================================

def stratified_split(
    rows: list[dict],
    train_ratio: float,
    dev_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)
    by_pos = defaultdict(list)

    for row in rows:
        by_pos[get_pos(row)].append(row)

    train: list[dict] = []
    dev: list[dict] = []
    test: list[dict] = []

    for _pos, group in by_pos.items():
        group = list(group)
        rng.shuffle(group)

        n = len(group)
        n_train = int(round(n * train_ratio))
        n_dev = int(round(n * dev_ratio))

        train.extend(group[:n_train])
        dev.extend(group[n_train:n_train + n_dev])
        test.extend(group[n_train + n_dev:])

    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(test)

    return train, dev, test


# ============================================================
# NEGATIVE SAMPLING
# ============================================================

def sample_negative_rows(
    gold_target_norm: str,
    gold_uid: str,
    gold_pos: str,
    gold_definition: str,
    gold_gloss: str,
    pool_by_pos: dict[str, list[dict]],
    num_negatives: int,
) -> list[dict]:
    pos_key = normalize_pos(gold_pos)
    candidates = pool_by_pos.get(pos_key, [])

    scored_candidates = []

    for row in candidates:
        uid = get_uid(row)
        target_norm = get_target_norm(row)

        if not uid:
            continue

        if uid == gold_uid:
            continue

        if target_norm == gold_target_norm:
            continue

        gloss_sim = jaccard_similarity(gold_gloss, get_gloss(row))
        def_sim = jaccard_similarity(gold_definition, get_definition(row))
        sim = 0.5 * gloss_sim + 0.5 * def_sim

        scored_candidates.append((row, sim))

    scored_candidates.sort(key=lambda x: x[1], reverse=True)

    return [row for row, _score in scored_candidates[:num_negatives]]


# ============================================================
# BUILD TASK A DATASET
# ============================================================

def build_taskA_dataset(
    seed_rows: list[dict],
    pool_rows: list[dict],
    num_negatives: int,
    split_name: str,
    rng_seed: int,
    allow_definition_context: bool,
    include_hard_negatives: bool,
) -> tuple[list[dict], dict]:
    rng = random.Random(rng_seed)

    pool_by_uid, duplicated_uid = build_pool_by_uid(pool_rows)
    pool_by_target = build_pool_by_target(pool_rows)
    pool_by_pos = build_pool_by_pos(pool_rows)

    dataset: list[dict] = []
    stats = Counter()

    for seed_row in seed_rows:
        stats["seed_rows_seen"] += 1

        target = get_target(seed_row)
        target_norm = get_target_norm(seed_row)
        pos = get_pos(seed_row)

        if not target_norm or not target:
            stats["missing_target"] += 1
            continue

        if pos in {"unknown", "any", ""}:
            stats["missing_pos"] += 1
            continue

        gold_row = find_gold_row_in_pool(seed_row, pool_by_uid, pool_by_target)

        if not gold_row:
            stats["missing_gold_in_pool"] += 1
            continue

        gold_uid = get_uid(gold_row)

        if not gold_uid:
            stats["gold_missing_uid"] += 1
            continue

        context = choose_context(
            seed_row,
            allow_definition_context=allow_definition_context,
        )

        if not context:
            stats["missing_context"] += 1
            continue

        # Runtime pool: các sense của cùng target, gần với app thật.
        same_target_rows = [
            row for row in pool_by_target.get(target_norm, [])
            if get_uid(row)
        ]

        runtime_candidate_uids = []
        seen_runtime = set()

        for row in same_target_rows:
            uid = get_uid(row)
            if uid and uid not in seen_runtime:
                runtime_candidate_uids.append(uid)
                seen_runtime.add(uid)

        if gold_uid not in seen_runtime:
            runtime_candidate_uids.append(gold_uid)

        # Hard pool: same target + hard negatives cùng POS.
        hard_candidate_rows = list(same_target_rows)

        if gold_uid not in {get_uid(row) for row in hard_candidate_rows}:
            hard_candidate_rows.append(gold_row)

        if include_hard_negatives and num_negatives > 0:
            negatives = sample_negative_rows(
                gold_target_norm=target_norm,
                gold_uid=gold_uid,
                gold_pos=pos,
                gold_definition=get_definition(seed_row),
                gold_gloss=get_gloss(seed_row),
                pool_by_pos=pool_by_pos,
                num_negatives=num_negatives,
            )
            hard_candidate_rows.extend(negatives)

        rng.shuffle(hard_candidate_rows)

        candidate_uid_pool = []
        seen = set()

        for row in hard_candidate_rows:
            uid = get_uid(row)

            if not uid or uid in seen:
                continue

            seen.add(uid)
            candidate_uid_pool.append(uid)

        if gold_uid not in seen:
            candidate_uid_pool.append(gold_uid)

        dataset.append({
            "sample_id": f"taskA__{split_name}__{gold_uid}",
            "split": split_name,
            "context": context,
            "target": target,
            "target_normalized": target_norm,
            "pos": pos,

            "gold_uid": gold_uid,
            "gold_seed_uid": get_uid(seed_row),
            "gold_entry_id": get_entry_id(gold_row),
            "gold_gloss": get_gloss(gold_row),
            "gold_definition": get_definition(gold_row),

            # Pool dùng cho train/evaluate model.
            "candidate_uid_pool": candidate_uid_pool,

            # Pool gần với runtime app.
            "runtime_candidate_uid_pool": runtime_candidate_uids,

            "bad_contexts": [
                normalize_spaces(x)
                for x in safe_list(seed_row.get("bad_contexts", []))
                if normalize_spaces(x)
            ],

            "metadata": {
                "builder": "taskA_dataset",
                "include_hard_negatives": include_hard_negatives,
                "num_negatives": num_negatives if include_hard_negatives else 0,
                "allow_definition_context": allow_definition_context,
                "pool_duplicate_uid_count": duplicated_uid,
                "uses_bad_contexts_field": bool(seed_row.get("bad_contexts")),
            },
        })

        stats["samples_built"] += 1
        stats[f"pos_{pos}"] += 1

    return dataset, dict(stats)


def dataset_stats(rows: list[dict], pool_field: str = "candidate_uid_pool") -> dict:
    if not rows:
        return {
            "samples": 0,
            "avg_candidates": 0,
            "min_candidates": 0,
            "max_candidates": 0,
        }

    counts = [len(safe_list(row.get(pool_field, []))) for row in rows]

    return {
        "samples": len(rows),
        "avg_candidates": round(sum(counts) / len(counts), 4),
        "min_candidates": min(counts),
        "max_candidates": max(counts),
    }


def make_dataset_config(args: argparse.Namespace, include_hard_negatives: bool) -> dict:
    return {
        "gold_seed": args.gold_seed,
        "pool": args.pool,
        "out_dir": args.out_dir,
        "num_negatives": args.num_negatives,
        "include_hard_negatives": include_hard_negatives,
        "allow_definition_context": args.allow_definition_context,
        "train_ratio": args.train_ratio,
        "dev_ratio": args.dev_ratio,
        "test_ratio": round(1.0 - args.train_ratio - args.dev_ratio, 4),
        "seed": args.seed,
    }


def save_dataset_info(
    args: argparse.Namespace,
    out_dir: Path,
    include_hard_negatives: bool,
    raw_info: dict,
    build_stats: dict,
    train_rows: list[dict],
    dev_rows: list[dict],
    test_rows: list[dict],
) -> None:
    all_rows = train_rows + dev_rows + test_rows

    dataset_info = {
        "task": "Task A",
        "result_type": "dataset_info",
        "description": "Task A dataset and split statistics.",
        "config": make_dataset_config(args, include_hard_negatives),
        "raw_input": raw_info,
        "build_stats": build_stats,
        "dataset_stats": {
            "train": dataset_stats(train_rows),
            "dev": dataset_stats(dev_rows),
            "test": dataset_stats(test_rows),
            "all": dataset_stats(all_rows),
            "runtime_train": dataset_stats(train_rows, pool_field="runtime_candidate_uid_pool"),
            "runtime_dev": dataset_stats(dev_rows, pool_field="runtime_candidate_uid_pool"),
            "runtime_test": dataset_stats(test_rows, pool_field="runtime_candidate_uid_pool"),
        },
    }

    save_json(dataset_info, out_dir / "taskA_dataset_info.json")


# ============================================================
# CLI / MAIN
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Task A dataset."
    )

    parser.add_argument("--gold-seed", default=DEFAULT_GOLD_SEED)
    parser.add_argument("--pool", default=DEFAULT_POOL_FILE)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)

    parser.add_argument("--num-negatives", type=int, default=DEFAULT_NUM_NEGATIVES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--dev-ratio", type=float, default=DEFAULT_DEV_RATIO)

    parser.add_argument("--allow-definition-context", action="store_true")
    parser.add_argument("--no-hard-negatives", action="store_true")


    args, unknown = parser.parse_known_args()

    if unknown:
        print(f"[INFO] Ignored unknown notebook args: {unknown}")

    return args


def main() -> None:
    args = parse_args()

    log("=== BUILD TASK A DATASET ONLY ===")

    gold_seed_path = Path(args.gold_seed)
    pool_path = Path(args.pool)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not gold_seed_path.exists():
        raise FileNotFoundError(f"Không tìm thấy gold seed: {gold_seed_path}")

    if not pool_path.exists():
        raise FileNotFoundError(f"Không tìm thấy KB pool: {pool_path}")

    gold_seed_rows, gold_seed_bad = load_jsonl(gold_seed_path)
    raw_pool_rows, pool_bad = load_jsonl(pool_path)

    pool_rows, pool_filter_stats = filter_pool_rows_for_taskA(raw_pool_rows)

    pool_by_uid, duplicated_uid = build_pool_by_uid(pool_rows)
    missing_pool_uid = sum(1 for row in pool_rows if not get_uid(row))

    raw_info = {
        "gold_seed_rows": len(gold_seed_rows),
        "gold_seed_bad_json": gold_seed_bad,
        "pool_rows_before_filter": len(raw_pool_rows),
        "pool_rows_after_filter": len(pool_rows),
        "pool_filter_stats": pool_filter_stats,
        "allowed_pool_tiers": sorted(ALLOWED_POOL_TIERS),
        "pool_bad_json": pool_bad,
        "pool_missing_uid": missing_pool_uid,
        "pool_duplicated_uid": duplicated_uid,
    }

    log(f"[INFO] Gold seed rows: {len(gold_seed_rows)}")
    log(f"[INFO] Gold seed bad JSON: {gold_seed_bad}")
    log(f"[INFO] Pool rows before filter: {len(raw_pool_rows)}")
    log(f"[INFO] Pool rows after filter: {len(pool_rows)}")
    log(f"[INFO] Pool filter stats: {pool_filter_stats}")
    log(f"[INFO] Pool bad JSON: {pool_bad}")
    log(f"[INFO] Pool missing UID: {missing_pool_uid}")
    log(f"[INFO] Pool duplicated UID: {duplicated_uid}")

    if missing_pool_uid > 0:
        raise ValueError("Pool có row thiếu UID. Hãy chạy add_uid_to_kb.py trước.")

    train_seed, dev_seed, test_seed = stratified_split(
        gold_seed_rows,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
    )

    save_jsonl(train_seed, out_dir / "gold_seed_train.jsonl")
    save_jsonl(dev_seed, out_dir / "gold_seed_dev.jsonl")
    save_jsonl(test_seed, out_dir / "gold_seed_test.jsonl")

    include_hard_negatives = not args.no_hard_negatives

    train_rows, train_build_stats = build_taskA_dataset(
        seed_rows=train_seed,
        pool_rows=pool_rows,
        num_negatives=args.num_negatives,
        split_name="train",
        rng_seed=args.seed + 1,
        allow_definition_context=args.allow_definition_context,
        include_hard_negatives=include_hard_negatives,
    )

    dev_rows, dev_build_stats = build_taskA_dataset(
        seed_rows=dev_seed,
        pool_rows=pool_rows,
        num_negatives=args.num_negatives,
        split_name="dev",
        rng_seed=args.seed + 2,
        allow_definition_context=args.allow_definition_context,
        include_hard_negatives=include_hard_negatives,
    )

    test_rows, test_build_stats = build_taskA_dataset(
        seed_rows=test_seed,
        pool_rows=pool_rows,
        num_negatives=args.num_negatives,
        split_name="test",
        rng_seed=args.seed + 3,
        allow_definition_context=args.allow_definition_context,
        include_hard_negatives=include_hard_negatives,
    )

    all_rows = train_rows + dev_rows + test_rows

    save_jsonl(all_rows, out_dir / "taskA_all.jsonl")
    save_jsonl(train_rows, out_dir / "taskA_train.jsonl")
    save_jsonl(dev_rows, out_dir / "taskA_dev.jsonl")
    save_jsonl(test_rows, out_dir / "taskA_test.jsonl")

    log(f"[INFO] Saved taskA_train: {len(train_rows)}")
    log(f"[INFO] Saved taskA_dev: {len(dev_rows)}")
    log(f"[INFO] Saved taskA_test: {len(test_rows)}")
    log(f"[INFO] Saved taskA_all: {len(all_rows)}")

    save_dataset_info(
        args=args,
        out_dir=out_dir,
        include_hard_negatives=include_hard_negatives,
        raw_info=raw_info,
        build_stats={
            "train": train_build_stats,
            "dev": dev_build_stats,
            "test": test_build_stats,
        },
        train_rows=train_rows,
        dev_rows=dev_rows,
        test_rows=test_rows,
    )

    log("DONE")
    log(f"Dataset dir: {out_dir}")
    log(f"Dataset info: {out_dir / 'taskA_dataset_info.json'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n[ERROR]", exc)
        traceback.print_exc()
        sys.exit(1)