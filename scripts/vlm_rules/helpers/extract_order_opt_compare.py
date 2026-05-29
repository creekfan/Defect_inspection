import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS_ROOT = PROJECT_ROOT / "artifacts" / "experiments"
DEFAULT_OUTDIR = EXPERIMENTS_ROOT / "order_opt_compare_20260417"

DATASET_ORDER = ["SMD", "THD", "压接件", "结构件", "板材外观"]
PLOT_DATASET_LABELS = {
    "SMD": "SMD",
    "THD": "THD",
    "压接件": "Crimp",
    "结构件": "Structure",
    "板材外观": "Board",
}
DATASET_ALIAS = {
    "SMD": "SMD",
    "THD": "THD",
    "压接件": "压接件",
    "结构件": "结构件",
    "板材外观": "板材外观",
}


ALLOWED_VLM_MODELS = [
    "qwen3-vl-8b-instruct",
    "qwen3-vl-32b-instruct",
    "qwen3-vl-32b-thinking",
    "qwen3-vl-8b-thinking",
    "qwen2.5-vl-7b-instruct",
    "qwen2.5-vl-32b-instruct",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def discover_summary_files(root: Path) -> List[Path]:
    return sorted(root.glob("*/summary.json"))


def select_primary_model_runs(summary_paths: List[Path]) -> List[Tuple[str, Path, dict]]:
    by_model: Dict[str, List[Tuple[Path, dict]]] = {}
    for path in summary_paths:
        payload = load_json(path)
        model = payload.get("model", path.parent.name)
        by_model.setdefault(model, []).append((path, payload))

    selected = []
    for model, candidates in by_model.items():
        candidates.sort(key=lambda item: item[0].parent.name)
        non_rerun = [item for item in candidates if "rerun" not in item[0].parent.name.lower()]
        chosen_path, chosen_payload = non_rerun[0] if non_rerun else candidates[0]
        selected.append((model, chosen_path, chosen_payload))

    selected = [item for item in selected if item[0] in ALLOWED_VLM_MODELS]
    selected.sort(key=lambda item: ALLOWED_VLM_MODELS.index(item[0]))
    return selected


def canonical_dataset_name(raw_name: str, dataset_payload: dict) -> str:
    candidates = [raw_name]
    report_path = dataset_payload.get("report_path")
    if report_path:
        parts = Path(report_path).parts
        candidates.extend(parts)

    for candidate in candidates:
        if candidate in DATASET_ALIAS:
            return DATASET_ALIAS[candidate]

    return raw_name


def build_rows(selected_runs: List[Tuple[str, Path, dict]]) -> List[dict]:
    rows: List[dict] = []
    for model, summary_path, payload in selected_runs:
        datasets = payload.get("datasets", {})
        for raw_dataset_name, dataset_payload in datasets.items():
            dataset_name = canonical_dataset_name(raw_dataset_name, dataset_payload)
            rows.append(
                {
                    "model": model,
                    "dataset": dataset_name,
                    "accuracy": float(dataset_payload["best_accuracy"]),
                    "avg_questions": float(dataset_payload["best_avg_questions"]),
                    "images_used": int(dataset_payload.get("images_used", 0)),
                    "summary_path": str(summary_path),
                }
            )
    return rows


def sort_models(rows: List[dict]) -> List[str]:
    grouped: Dict[str, List[dict]] = {}
    for row in rows:
        grouped.setdefault(row["model"], []).append(row)

    scored = []
    for model, items in grouped.items():
        acc = np.mean([x["accuracy"] for x in items])
        avg_q = np.mean([x["avg_questions"] for x in items])
        scored.append((model, acc, avg_q))

    scored.sort(key=lambda x: (-x[1], x[2], x[0]))
    return [x[0] for x in scored]


def build_matrices(rows: List[dict], model_order: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    row_map = {(r["model"], r["dataset"]): r for r in rows}
    acc = np.full((len(model_order), len(DATASET_ORDER)), np.nan, dtype=float)
    avg_q = np.full((len(model_order), len(DATASET_ORDER)), np.nan, dtype=float)
    for i, model in enumerate(model_order):
        for j, dataset in enumerate(DATASET_ORDER):
            item = row_map.get((model, dataset))
            if item:
                acc[i, j] = item["accuracy"] * 100.0
                avg_q[i, j] = item["avg_questions"]
    return acc, avg_q


def write_csv(rows: List[dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "dataset",
                "accuracy",
                "avg_questions",
                "images_used",
                "summary_path",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(rows: List[dict], model_order: List[str], out_md: Path) -> None:
    row_map = {(r["model"], r["dataset"]): r for r in rows}
    lines = []
    lines.append("# VLM 提问顺序优化对比（按模型×数据集）")
    lines.append("")
    lines.append("单元格格式：`准确率% / 平均提问步数`")
    lines.append("")
    header = "| Model | " + " | ".join(DATASET_ORDER) + " | Macro Acc% | Mean Q |"
    sep = "|---|" + "|".join(["---:"] * (len(DATASET_ORDER) + 2)) + "|"
    lines.append(header)
    lines.append(sep)

    for model in model_order:
        cells = []
        acc_values = []
        q_values = []
        for dataset in DATASET_ORDER:
            item = row_map.get((model, dataset))
            if not item:
                cells.append("-")
                continue
            acc = item["accuracy"] * 100.0
            q = item["avg_questions"]
            acc_values.append(acc)
            q_values.append(q)
            cells.append(f"{acc:.2f} / {q:.2f}")
        macro_acc = f"{np.mean(acc_values):.2f}" if acc_values else "-"
        mean_q = f"{np.mean(q_values):.2f}" if q_values else "-"
        lines.append(f"| {model} | {' | '.join(cells)} | {macro_acc} | {mean_q} |")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _annotate_heatmap(ax, matrix: np.ndarray, fmt: str, threshold: float) -> None:
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if np.isnan(val):
                txt = "-"
                color = "black"
            else:
                txt = format(val, fmt)
                color = "white" if val >= threshold else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)


def plot_heatmaps(
    acc_matrix: np.ndarray,
    q_matrix: np.ndarray,
    model_order: List[str],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, max(6, 0.45 * len(model_order))), dpi=200)

    acc_min = np.nanmin(acc_matrix) if np.isfinite(acc_matrix).any() else 0.0
    acc_max = np.nanmax(acc_matrix) if np.isfinite(acc_matrix).any() else 100.0
    q_min = np.nanmin(q_matrix) if np.isfinite(q_matrix).any() else 0.0
    q_max = np.nanmax(q_matrix) if np.isfinite(q_matrix).any() else 5.0

    x_labels = [PLOT_DATASET_LABELS[d] for d in DATASET_ORDER]

    im0 = axes[0].imshow(acc_matrix, aspect="auto", cmap="YlGn", vmin=acc_min, vmax=acc_max)
    axes[0].set_title("Accuracy (%)")
    axes[0].set_xticks(np.arange(len(DATASET_ORDER)), labels=x_labels, rotation=30, ha="right")
    axes[0].set_yticks(np.arange(len(model_order)), labels=model_order)
    _annotate_heatmap(axes[0], acc_matrix, ".1f", (acc_min + acc_max) / 2.0)
    cbar0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cbar0.ax.set_ylabel("%", rotation=270, labelpad=12)

    im1 = axes[1].imshow(q_matrix, aspect="auto", cmap="Blues_r", vmin=q_min, vmax=q_max)
    axes[1].set_title("Avg Questions")
    axes[1].set_xticks(np.arange(len(DATASET_ORDER)), labels=x_labels, rotation=30, ha="right")
    axes[1].set_yticks(np.arange(len(model_order)), labels=model_order)
    _annotate_heatmap(axes[1], q_matrix, ".2f", (q_min + q_max) / 2.0)
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cbar1.ax.set_ylabel("steps", rotation=270, labelpad=16)

    fig.suptitle("Order Optimization: VLM Model vs Dataset")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract model-dataset comparison table and figure.")
    parser.add_argument("--experiments-root", type=Path, default=EXPERIMENTS_ROOT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    summary_paths = discover_summary_files(args.experiments_root)
    if not summary_paths:
        raise FileNotFoundError(f"No summary.json found under {args.experiments_root}")

    selected_runs = select_primary_model_runs(summary_paths)
    if not selected_runs:
        raise FileNotFoundError(
            "No summary.json matched the allowed VLM whitelist: "
            + ", ".join(ALLOWED_VLM_MODELS)
        )
    rows = build_rows(selected_runs)
    rows = [r for r in rows if r["dataset"] in DATASET_ORDER]
    model_order = sort_models(rows)
    acc_matrix, q_matrix = build_matrices(rows, model_order)

    outdir = args.outdir
    out_csv = outdir / "order_opt_model_dataset_compare.csv"
    out_md = outdir / "order_opt_model_dataset_compare.md"
    out_png = outdir / "order_opt_model_dataset_compare.png"

    write_csv(rows, out_csv)
    write_markdown(rows, model_order, out_md)
    plot_heatmaps(acc_matrix, q_matrix, model_order, out_png)

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_md}")
    print(f"Wrote: {out_png}")
    print(f"Models: {len(model_order)}, Rows: {len(rows)}")


if __name__ == "__main__":
    main()
