from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# DEFAULT PATHS
# ============================================================

DEFAULT_PROJECT_ROOT = "."
DEFAULT_OUT_DIR = "figures"

DEFAULT_TASKB_MODEL_FILE = "results/taskB_vietnamese_reranker/metrics.json"
DEFAULT_PIPELINE_FILE = "results/taskAB_pipeline/metrics.json"

METRIC_KEYS = ["top1", "top3", "top5", "mrr"]
METRIC_LABELS = ["Top-1", "Top-3", "Top-5", "MRR"]


# ============================================================
# UTILS
# ============================================================

def load_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"File JSON không phải object/dict: {path}")

    return data


def get_nested(data: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    cur: Any = data

    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]

    return cur


def metric_values(metric_obj: dict[str, Any]) -> list[float]:
    return [float(metric_obj.get(key, 0.0)) for key in METRIC_KEYS]


def resolve_existing_file(project_root: Path, candidates: list[str]) -> Path:
    checked: list[Path] = []

    for item in candidates:
        p = Path(item)

        if not p.is_absolute():
            p = project_root / p

        checked.append(p)

        if p.exists():
            return p

    raise FileNotFoundError(
        "Không tìm thấy file metrics. Đã thử:\n- "
        + "\n- ".join(str(p) for p in checked)
    )


def setup_plot() -> None:
    # DejaVu Sans có sẵn trong matplotlib; hiển thị tiếng Việt ở mức chấp nhận được.
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120


def add_labels(bars, value_offset: float = 0.01) -> None:
    for bar in bars:
        height = float(bar.get_height())
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + value_offset,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def grouped_metric_bar(
    labels: list[str],
    series: list[tuple[str, list[float]]],
    title: str,
    ylabel: str,
    output_path: Path,
    ylim_top: float = 1.08,
) -> None:
    x = np.arange(len(labels))
    n = len(series)
    width = 0.8 / max(n, 1)

    plt.figure(figsize=(9.5, 5.5))

    for i, (series_name, values) in enumerate(series):
        offset = (i - (n - 1) / 2) * width
        bars = plt.bar(x + offset, values, width, label=series_name)
        add_labels(bars, value_offset=0.01)

    plt.xticks(x, labels)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(0, ylim_top)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# TASK B VS PIPELINE
# ============================================================

def plot_taskB_vs_pipeline(project_root: Path, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    taskb_path = resolve_existing_file(
        project_root,
        [
            args.taskb_model_file,
            "results/taskB/metrics.json",
            "results/taskB_vietnamese_reranker/metrics.json",
            "/kaggle/working/results/taskB/metrics.json",
        ],
    )

    pipeline_path = resolve_existing_file(
        project_root,
        [
            args.pipeline_file,
            "results/taskAB_pipeline/metrics.json",
            "results/taskAB_pipeline_data_taskb/metrics.json",
            "/kaggle/working/results/taskAB_pipeline/metrics.json",
            "/kaggle/working/results/taskAB_pipeline_data_taskb/metrics.json",
        ],
    )

    taskb_data = load_json(taskb_path)
    pipeline_data = load_json(pipeline_path)

    taskb_metrics = get_nested(taskb_data, ["results", "ranking_test"], {})
    pipeline_metrics = get_nested(pipeline_data, ["results", "pipeline_test"], {})

    if not taskb_metrics:
        raise KeyError(f"Không tìm thấy results.ranking_test trong {taskb_path}")

    if not pipeline_metrics:
        raise KeyError(f"Không tìm thấy results.pipeline_test trong {pipeline_path}")

    taskb_values = metric_values(taskb_metrics)
    pipeline_values = metric_values(pipeline_metrics)

    output_path = out_dir / "fig_taskB_vs_pipeline.png"

    grouped_metric_bar(
        labels=METRIC_LABELS,
        series=[
            ("Task B riêng", taskb_values),
            ("Pipeline Task A → Task B", pipeline_values),
        ],
        title="So sánh kết quả Task B riêng và Pipeline Task A → Task B",
        ylabel="Giá trị",
        output_path=output_path,
    )

    summary = {
        "taskb_file": str(taskb_path),
        "pipeline_file": str(pipeline_path),
        "output_file": str(output_path),
        "metrics": {
            "taskB": dict(zip(METRIC_KEYS, taskb_values)),
            "pipeline": dict(zip(METRIC_KEYS, pipeline_values)),
        },
    }

    return summary


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vẽ biểu đồ so sánh Task B riêng và Pipeline Task A → Task B."
    )

    parser.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)

    parser.add_argument("--taskb-model-file", default=DEFAULT_TASKB_MODEL_FILE)
    parser.add_argument("--pipeline-file", default=DEFAULT_PIPELINE_FILE)

    args, unknown = parser.parse_known_args()

    if unknown:
        print("[INFO] Ignored unknown notebook args:", unknown)

    return args


def main() -> None:
    args = parse_args()

    project_root = Path(args.project_root)
    out_dir = Path(args.out_dir)

    setup_plot()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PLOT TASK B VS PIPELINE")
    print("=" * 80)
    print("Project root:", project_root)
    print("Output dir  :", out_dir)

    summary = plot_taskB_vs_pipeline(project_root, out_dir, args)

    print("Task B file :", summary["taskb_file"])
    print("Pipeline   :", summary["pipeline_file"])
    print("Saved      :", summary["output_file"])
    print("Metrics    :", json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    print("DONE.")


if __name__ == "__main__":
    main()