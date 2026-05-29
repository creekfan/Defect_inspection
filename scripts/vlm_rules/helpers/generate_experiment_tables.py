import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
CLASSIFICATION_ROOT = ARTIFACTS_ROOT / "classification"
EXPERIMENTS_ROOT = ARTIFACTS_ROOT / "experiments"
OUTPUT_MD = EXPERIMENTS_ROOT / "paper_tables_20260403.md"
OUTPUT_JSON = EXPERIMENTS_ROOT / "paper_tables_20260403.json"
ABLATION_SUMMARY_JSON = CLASSIFICATION_ROOT / "ablation_summary_20260403.json"

DATASET_CLASS_COUNTS = {
    "SMD": 6,
    "THD": 3,
    "压接件": 3,
    "结构件": 3,
    "板材外观": 6,
}

VLM_EXPERIMENTS = {
    "qwen3-vl-8b-thinking": EXPERIMENTS_ROOT / "qwen3-vl-8b-thinking_20260330" / "summary.json",
    "qwen3-vl-8b-instruct": EXPERIMENTS_ROOT / "qwen3-vl-8b-instruct_20260331" / "summary.json",
    "qwen2.5-vl-7b-instruct": EXPERIMENTS_ROOT / "qwen2.5-vl-7b-instruct_20260331" / "summary.json",
    "qwen3-vl-32b-thinking": EXPERIMENTS_ROOT / "qwen3-vl-32b-thinking_20260330" / "summary.json",
    "qwen3-vl-32b-instruct": EXPERIMENTS_ROOT / "qwen3-vl-32b-instruct_20260331" / "summary.json",
    "qwen2.5-vl-32b-instruct": EXPERIMENTS_ROOT / "qwen2.5-vl-32b-instruct_20260331" / "summary.json",
}

COARSE_EXPERIMENTS = {
    "CNN-Coarse Baseline": CLASSIFICATION_ROOT / "top5_cnn_baseline",
    "Ours Coarse Router": CLASSIFICATION_ROOT / "top5_best",
}

FINE_LABEL_MAPPERS = {
    "SMD": {
        "胶点": "glue",
        "旋出": "lift",
        "立碑": "lift",
        "受扰焊点": "disturbed",
        "桥接": "bridge",
        "毛刺": "burr",
        "损坏": "damage",
    },
    "THD": {
        "THD焊点": "solder_crack",
        "THD引线": "lead",
        "THD元件损伤": "damage",
    },
    "压接件": {
        "金手指": "gold_finger",
        "针体": "pin",
        "壳体缺陷": "connector",
    },
    "结构件": {
        "端子": "terminal",
        "导线": "wire",
        "安装孔": "mount_hole",
    },
    "板材外观": {
        "烧痕": "burn",
        "板边分层": "edge_delam",
        "导体": "conductor",
        "气泡": "bubble",
        "变形": "deform",
        "污染": "contam",
    },
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}"


def format_float(value: float) -> str:
    return f"{value:.2f}"


def infer_fine_label(path_str: str, coarse_label: str) -> str:
    parent_name = Path(path_str).parent.name
    mapping = FINE_LABEL_MAPPERS[coarse_label]
    for key, value in mapping.items():
        if key in parent_name:
            return value
    raise KeyError(f"Cannot infer fine label from {path_str} under {coarse_label}")


def build_true_coarse_and_pred_map(split_payload, misclassified):
    val_items = split_payload["val"]
    mis_map = {item["path"]: item["predicted_label"] for item in misclassified}
    rows = []
    for item in val_items:
        path = item["path"]
        true_label = item["label"]
        pred_label = mis_map.get(path, true_label)
        rows.append({"path": path, "true_label": true_label, "pred_label": pred_label})
    return rows


def confusion_from_split(split_payload, misclassified, class_names):
    confusion = defaultdict(Counter)
    mis_map = {item["path"]: item["predicted_label"] for item in misclassified}
    for item in split_payload["val"]:
        true_label = item["label"]
        pred_label = mis_map.get(item["path"], true_label)
        confusion[true_label][pred_label] += 1
    return {
        true_label: {pred_label: confusion[true_label].get(pred_label, 0) for pred_label in class_names}
        for true_label in class_names
    }


def macro_f1_from_confusion(confusion, class_names):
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
    macro_f1 = sum(f1_scores) / len(f1_scores)
    balanced_acc = sum(recalls) / len(recalls)
    return macro_f1, balanced_acc


def load_coarse_results():
    results = {}
    for method_name, root in COARSE_EXPERIMENTS.items():
        metrics = load_json(root / "metrics.json")
        split_payload = load_json(root / "split.json")
        class_names = metrics["class_names"]
        misclassified = metrics.get("val_misclassified", [])
        confusion = confusion_from_split(split_payload, misclassified, class_names)
        macro_f1, balanced_acc = macro_f1_from_confusion(confusion, class_names)
        results[method_name] = {
            "accuracy": metrics["val_accuracy"] if "val_accuracy" in metrics else metrics["best_val_accuracy"],
            "macro_f1": macro_f1,
            "balanced_acc": balanced_acc,
            "train_size": metrics["train_size"],
            "val_size": metrics["val_size"],
            "pred_rows": build_true_coarse_and_pred_map(split_payload, misclassified),
            "runtime_seconds": metrics.get("runtime_seconds"),
        }
    return results


def load_vlm_summaries():
    summaries = {}
    for model_name, summary_path in VLM_EXPERIMENTS.items():
        summaries[model_name] = load_json(summary_path)
    return summaries


def load_ablation_summary():
    return load_json(ABLATION_SUMMARY_JSON)


def overall_vlm_metrics(summary):
    total_images = 0
    total_correct = 0
    total_questions = 0.0
    acc_values = []
    for payload in summary["datasets"].values():
        images = payload["images_used"]
        acc = payload["best_accuracy"]
        avg_questions = payload["best_avg_questions"]
        total_images += images
        total_correct += round(acc * images)
        total_questions += avg_questions * images
        acc_values.append(acc)
    return {
        "overall_accuracy": total_correct / total_images,
        "macro_avg_accuracy": sum(acc_values) / len(acc_values),
        "avg_questions": total_questions / total_images,
        "total_images": total_images,
        "total_correct": total_correct,
    }


def sort_models_by_overall_accuracy(vlm_summaries):
    metrics_by_model = {
        model_name: overall_vlm_metrics(summary)
        for model_name, summary in vlm_summaries.items()
    }
    ranked = sorted(
        metrics_by_model.items(),
        key=lambda item: (
            item[1]["overall_accuracy"],
            item[1]["avg_questions"],
            item[0],
        ),
    )
    model_order = [model_name for model_name, _ in ranked]
    return model_order, metrics_by_model


def classify_from_cache(dataset_name: str, summary_payload: dict, record: dict) -> str:
    if dataset_name == "THD":
        lead = record["answers"]["lead"]["positive"]
        damage = record["answers"]["damage"]["positive"]
        solder_crack = record["answers"]["solder_crack"]["positive"]
        if lead is True:
            if damage is True:
                return "damage"
            return "lead"
        if solder_crack is True:
            return "solder_crack"
        return "damage"

    order = summary_payload["best_order"]
    if dataset_name in {"压接件", "结构件"}:
        pred = order[-1]
        for defect_id in order[:-1]:
            if record["answers"][defect_id]["positive"] is True:
                pred = defect_id
                break
        return pred

    pred = "none"
    for defect_id in order:
        if record["answers"][defect_id]["positive"] is True:
            pred = defect_id
            break
    return pred


def evaluate_pipeline(vlm_summaries, coarse_results):
    val_paths = [row["path"] for row in coarse_results["Ours Coarse Router"]["pred_rows"]]
    by_coarse = {}
    for model_name, summary in vlm_summaries.items():
        dataset_caches = {}
        for coarse_name, dataset_payload in summary["datasets"].items():
            report_path = Path(dataset_payload["report_path"])
            dataset_caches[coarse_name] = load_json(report_path.parent / "answers_cache.json")

        oracle_correct = 0
        per_router = {}
        for router_name, router_payload in coarse_results.items():
            router_correct = 0
            coarse_correct = 0
            rows = {row["path"]: row for row in router_payload["pred_rows"]}
            for path in val_paths:
                true_coarse = rows[path]["true_label"]
                pred_coarse = rows[path]["pred_label"]
                true_fine = infer_fine_label(path, true_coarse)
                if pred_coarse == true_coarse:
                    coarse_correct += 1
                    dataset_payload = summary["datasets"][true_coarse]
                    cache_payload = dataset_caches[true_coarse]
                    relative_key = str(Path(path).relative_to(PROJECT_ROOT / true_coarse)).replace("\\", "/")
                    pred_fine = classify_from_cache(true_coarse, dataset_payload, cache_payload[relative_key])
                    if pred_fine == true_fine:
                        router_correct += 1
                # coarse wrong always counts as path wrong
            per_router[router_name] = {
                "coarse_correct_rate": coarse_correct / len(val_paths),
                "hierarchical_path_accuracy": router_correct / len(val_paths),
            }

            if router_name == "Ours Coarse Router":
                oracle_correct = router_correct

        by_coarse[model_name] = {
            "oracle_coarse": {
                "coarse_correct_rate": 1.0,
                "hierarchical_path_accuracy": oracle_correct / len(val_paths),
            },
            **per_router,
        }

    return {"val_size": len(val_paths), "results": by_coarse}


def render_markdown(coarse_results, vlm_summaries, pipeline_results, ablation_items):
    model_order, overall_metrics_map = sort_models_by_overall_accuracy(vlm_summaries)
    lines = []
    lines.append("# 论文实验表格（2026-04-03）")
    lines.append("")
    lines.append("说明：")
    lines.append("- 大类路由表基于 `top5` 验证集 `18` 张图。")
    lines.append("- 细类 VLM 表基于各细类数据集全量样本，共 `91` 张图。")
    lines.append("- 端到端表使用 `top5` 验证集的 `18` 张图，细类结果完全复用已缓存的 `answers_cache.json`，未新增 API 调用。")
    lines.append("- 主表默认汇总每个模型的首轮结果；`rerun` 结果暂不并入主表。")
    lines.append("")

    lines.append("## 表1 数据集统计")
    lines.append("")
    lines.append("| Coarse Class | #Images | #Fine Classes |")
    lines.append("|---|---:|---:|")
    total_images = 0
    total_fine = 0
    for coarse_name in ["SMD", "THD", "压接件", "结构件", "板材外观"]:
        images = load_json(CLASSIFICATION_ROOT / "top5_best" / "metrics.json")["class_counts"][coarse_name]
        fine_count = DATASET_CLASS_COUNTS[coarse_name]
        total_images += images
        total_fine += fine_count
        lines.append(f"| {coarse_name} | {images} | {fine_count} |")
    lines.append(f"| Total | {total_images} | {total_fine} |")
    lines.append("")

    lines.append("## 表2 大类路由结果")
    lines.append("")
    lines.append("| Method | Val Size | Coarse Accuracy | Coarse Macro-F1 | Coarse Balanced Acc |")
    lines.append("|---|---:|---:|---:|---:|")
    for method_name in ["CNN-Coarse Baseline", "Ours Coarse Router"]:
        payload = coarse_results[method_name]
        lines.append(
            f"| {method_name} | {payload['val_size']} | {format_pct(payload['accuracy'])} | "
            f"{format_pct(payload['macro_f1'])} | {format_pct(payload['balanced_acc'])} |"
        )
    lines.append("")

    lines.append("## 表3 细类分类主结果（按数据集）")
    lines.append("")
    lines.append("| Dataset | #Images | Model | Accuracy | Avg Questions / Image |")
    lines.append("|---|---:|---|---:|---:|")
    for dataset_name in ["SMD", "THD", "压接件", "结构件", "板材外观"]:
        images_used = vlm_summaries["qwen3-vl-8b-thinking"]["datasets"][dataset_name]["images_used"]
        for index, model_name in enumerate(model_order):
            payload = vlm_summaries[model_name]["datasets"][dataset_name]
            dataset_label = dataset_name if index == 0 else ""
            image_label = str(images_used) if index == 0 else ""
            lines.append(
                f"| {dataset_label} | {image_label} | {model_name} | "
                f"{format_pct(payload['best_accuracy'])} | {format_float(payload['best_avg_questions'])} |"
            )
    lines.append("")

    lines.append("## 表4 细类分类主结果（总体）")
    lines.append("")
    lines.append("| Model | Overall Accuracy | Macro Avg Accuracy | Avg Questions / Image | Correct / Total |")
    lines.append("|---|---:|---:|---:|---:|")
    for model_name in model_order:
        metrics = overall_metrics_map[model_name]
        lines.append(
            f"| {model_name} | {format_pct(metrics['overall_accuracy'])} | {format_pct(metrics['macro_avg_accuracy'])} | "
            f"{format_float(metrics['avg_questions'])} | {metrics['total_correct']} / {metrics['total_images']} |"
        )
    lines.append("")

    lines.append("## 表5 端到端分层结果（Top5 验证集 18 张）")
    lines.append("")
    lines.append("| Fine Model | Coarse Setting | Coarse Correct Rate | Hierarchical Path Accuracy |")
    lines.append("|---|---|---:|---:|")
    setting_name_map = {
        "oracle_coarse": "Oracle-Coarse",
        "CNN-Coarse Baseline": "CNN-Coarse Baseline",
        "Ours Coarse Router": "Ours Coarse Router",
    }
    for model_name in model_order:
        model_payload = pipeline_results["results"][model_name]
        for setting_name in ["oracle_coarse", "CNN-Coarse Baseline", "Ours Coarse Router"]:
            payload = model_payload[setting_name]
            setting_label = setting_name_map[setting_name]
            lines.append(
                f"| {model_name} | {setting_label} | {format_pct(payload['coarse_correct_rate'])} | "
                f"{format_pct(payload['hierarchical_path_accuracy'])} |"
            )
    lines.append("")

    lines.append("## 表6 粗粒度纯 CNN 基线对比")
    lines.append("")
    lines.append("| Method | Val Accuracy | Macro-F1 | Balanced Acc | Correct / Total | Note |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for item in ablation_items:
        if item["group"] != "Pure CNN Baselines":
            continue
        lines.append(
            f"| {item['name']} | {format_pct(item['val_accuracy'])} | {format_pct(item['macro_f1'])} | "
            f"{format_pct(item['balanced_acc'])} | {item['correct']} / {item['total']} | {item['note']} |"
        )
    lines.append("")

    lines.append("## 表7 粗粒度混合路由器消融")
    lines.append("")
    lines.append("| Method | Val Accuracy | Macro-F1 | Balanced Acc | Correct / Total | Note |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for item in ablation_items:
        if item["group"] != "Hybrid Router Ablations":
            continue
        lines.append(
            f"| {item['name']} | {format_pct(item['val_accuracy'])} | {format_pct(item['macro_f1'])} | "
            f"{format_pct(item['balanced_acc'])} | {item['correct']} / {item['total']} | {item['note']} |"
        )
    lines.append("")

    lines.append("## 表8 当前未补齐实验")
    lines.append("")
    lines.append("| Experiment Block | Status | Missing Reason |")
    lines.append("|---|---|---|")
    lines.append("| VLM Direct Fine Classification | Pending | 当前仓库只实现了 QA / 规则式细类判别，没有单轮直接细类脚本与缓存结果。 |")
    lines.append("| Caption Quality Evaluation | Pending | 缺少人工 caption 参考和属性槽位标注，无法严肃计算 BERTScore / Attribute F1 / Hallucination Rate。 |")
    lines.append("| Useful Report Rate | Pending | 依赖 caption 可用性标注，目前只有分类和质检 prompt 生成，没有人工可用性评估集。 |")
    lines.append("")

    return "\n".join(lines)


def main():
    coarse_results = load_coarse_results()
    vlm_summaries = load_vlm_summaries()
    pipeline_results = evaluate_pipeline(vlm_summaries, coarse_results)
    ablation_items = load_ablation_summary()
    model_order, _ = sort_models_by_overall_accuracy(vlm_summaries)

    markdown = render_markdown(coarse_results, vlm_summaries, pipeline_results, ablation_items)
    OUTPUT_MD.write_text(markdown, encoding="utf-8")
    OUTPUT_JSON.write_text(
        json.dumps(
            {
                "coarse_results": coarse_results,
                "vlm_summaries": vlm_summaries,
                "pipeline_results": pipeline_results,
                "ablation_summary": ablation_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Model order:", " -> ".join(model_order))
    print(f"Saved markdown to {OUTPUT_MD}")
    print(f"Saved json to {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
