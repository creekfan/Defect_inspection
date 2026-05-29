import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASSIFICATION_ROOT = PROJECT_ROOT / "artifacts" / "classification"
OUTPUT_MD = CLASSIFICATION_ROOT / "ablation_summary_20260403.md"
OUTPUT_JSON = CLASSIFICATION_ROOT / "ablation_summary_20260403.json"

EXPERIMENTS = [
    {
        "group": "Pure CNN Baselines",
        "name": "ResNet18 finetune",
        "path": CLASSIFICATION_ROOT / "top5_cnn_baseline",
        "kind": "cnn",
        "note": "pretrained backbone + frozen-start finetune",
    },
    {
        "group": "Pure CNN Baselines",
        "name": "EfficientNetV2-S finetune",
        "path": CLASSIFICATION_ROOT / "top5_cnn_effv2s",
        "kind": "cnn",
        "note": "pretrained backbone + frozen-start finetune",
    },
    {
        "group": "Hybrid Router Ablations",
        "name": "Single backbone: ResNet18 features",
        "path": CLASSIFICATION_ROOT / "abl_feat_resnet18",
        "kind": "feature",
        "note": "logreg, TTA flips, no handcrafted, no post rules",
    },
    {
        "group": "Hybrid Router Ablations",
        "name": "Single backbone: EfficientNetV2-S features",
        "path": CLASSIFICATION_ROOT / "abl_feat_effv2s",
        "kind": "feature",
        "note": "logreg, TTA flips, no handcrafted, no post rules",
    },
    {
        "group": "Hybrid Router Ablations",
        "name": "Dual backbone fusion",
        "path": CLASSIFICATION_ROOT / "abl_feat_resnet18_effv2s",
        "kind": "feature",
        "note": "resnet18 + efficientnet_v2_s, logreg, TTA flips",
    },
    {
        "group": "Hybrid Router Ablations",
        "name": "Dual backbone + handcrafted",
        "path": CLASSIFICATION_ROOT / "abl_feat_resnet18_effv2s_hand",
        "kind": "feature",
        "note": "fusion + handcrafted features, no post rules",
    },
    {
        "group": "Hybrid Router Ablations",
        "name": "Dual backbone + handcrafted + post rules",
        "path": CLASSIFICATION_ROOT / "abl_feat_resnet18_effv2s_hand_rules",
        "kind": "feature",
        "note": "full hybrid router",
    },
]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_rows(split_payload, misclassified):
    mis_map = {item["path"]: item["predicted_label"] for item in misclassified}
    rows = []
    for item in split_payload["val"]:
        path = item["path"]
        true_label = item["label"]
        pred_label = mis_map.get(path, true_label)
        rows.append({"path": path, "true_label": true_label, "pred_label": pred_label})
    return rows


def confusion_from_rows(rows, class_names):
    confusion = defaultdict(Counter)
    for row in rows:
        confusion[row["true_label"]][row["pred_label"]] += 1
    return {
        true_label: {pred_label: confusion[true_label].get(pred_label, 0) for pred_label in class_names}
        for true_label in class_names
    }


def macro_f1_and_balanced_acc(confusion, class_names):
    f1_scores = []
    recalls = []
    for class_name in class_names:
        tp = confusion[class_name][class_name]
        fp = sum(confusion[other][class_name] for other in class_names if other != class_name)
        fn = sum(confusion[class_name][other] for other in class_names if other != class_name)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        recalls.append(recall)
        if precision + recall:
            f1_scores.append(2 * precision * recall / (precision + recall))
        else:
            f1_scores.append(0.0)
    return sum(f1_scores) / len(f1_scores), sum(recalls) / len(recalls)


def summarize_experiment(config):
    metrics = load_json(config["path"] / "metrics.json")
    split_payload = load_json(config["path"] / "split.json")
    class_names = metrics["class_names"]
    rows = build_rows(split_payload, metrics.get("val_misclassified", []))
    confusion = confusion_from_rows(rows, class_names)
    macro_f1, balanced_acc = macro_f1_and_balanced_acc(confusion, class_names)
    val_size = len(rows)
    correct = sum(1 for row in rows if row["true_label"] == row["pred_label"])

    if config["kind"] == "cnn":
        train_accuracy = metrics["train_metrics"]["accuracy"]
        val_accuracy = metrics["best_val_accuracy"]
    else:
        train_accuracy = metrics["train_accuracy"]
        val_accuracy = metrics["val_accuracy"]

    return {
        "group": config["group"],
        "name": config["name"],
        "note": config["note"],
        "train_accuracy": train_accuracy,
        "val_accuracy": val_accuracy,
        "macro_f1": macro_f1,
        "balanced_acc": balanced_acc,
        "correct": correct,
        "total": val_size,
        "misclassified": metrics.get("val_misclassified", []),
    }


def pct(value):
    return f"{value * 100:.2f}"


def render_markdown(items):
    lines = []
    lines.append("# Top5 粗粒度分类器消融（2026-04-03）")
    lines.append("")
    lines.append("说明：")
    lines.append("- 所有结果基于同一 `train=73 / val=18` 分层划分。")
    lines.append("- `Pure CNN` 来自端到端微调。")
    lines.append("- `Hybrid Router` 来自预训练特征 + 轻量分类头路线。")
    lines.append("")

    lines.append("## 表1 纯 CNN 基线对比")
    lines.append("")
    lines.append("| Method | Val Accuracy | Macro-F1 | Balanced Acc | Correct / Total | Note |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for item in items:
        if item["group"] != "Pure CNN Baselines":
            continue
        lines.append(
            f"| {item['name']} | {pct(item['val_accuracy'])} | {pct(item['macro_f1'])} | "
            f"{pct(item['balanced_acc'])} | {item['correct']} / {item['total']} | {item['note']} |"
        )
    lines.append("")

    lines.append("## 表2 混合路由器消融")
    lines.append("")
    lines.append("| Method | Val Accuracy | Macro-F1 | Balanced Acc | Correct / Total | Note |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for item in items:
        if item["group"] != "Hybrid Router Ablations":
            continue
        lines.append(
            f"| {item['name']} | {pct(item['val_accuracy'])} | {pct(item['macro_f1'])} | "
            f"{pct(item['balanced_acc'])} | {item['correct']} / {item['total']} | {item['note']} |"
        )
    lines.append("")

    return "\n".join(lines)


def main():
    items = [summarize_experiment(config) for config in EXPERIMENTS]
    OUTPUT_MD.write_text(render_markdown(items), encoding="utf-8")
    OUTPUT_JSON.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved markdown to {OUTPUT_MD}")
    print(f"Saved json to {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
