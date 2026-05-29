import argparse
import itertools
import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import dashscope
from dashscope import MultiModalConversation

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class Detector:
    defect_id: str
    defect_name: str
    prompt: str


DETECTORS: List[Detector] = [
    Detector("burn", "烧痕", "图中的PCB板上是否有明显烧焦痕迹？仅回答是或否。"),
    Detector("edge_delam", "板边分层", "图中的PCB板的边缘是否有明显的白色分层状况？仅回答是或否。"),
    Detector("conductor", "导体", "图中的PCB板上是否有条状导体？仅回答是或否。"),
    Detector("bubble", "气泡", "图中电路板上是否有明显的白色起泡？仅回答是或否。"),
    Detector("deform", "变形", "图中电路板是否发生变形、扭曲？仅回答是或否。"),
    Detector("contam", "污染", "图中电路板是否上是否发生银白色金属焊料飞溅、液体污染或者白色絮状物污染？仅回答是或否。"),
]


def image_to_uri(path: Path) -> str:
    return f"file://{path.resolve().as_posix()}"


def unique_copy(image: Path, tmp_dir: Path) -> Path:
    dst = tmp_dir / f"{image.stem}_{uuid.uuid4().hex}{image.suffix}"
    shutil.copy2(image, dst)
    return dst


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS


def normalize_yn(text: str) -> Optional[str]:
    t = (text or "").strip()
    t = t.replace("不是", "否").replace("并非", "否")
    m = re.search(r"(是|否)", t)
    return m.group(1) if m else None


def extract_response_text(response) -> str:
    content = response.output.choices[0].message.content
    if isinstance(content, list):
        texts = [c.get("text", "") for c in content if isinstance(c, dict)]
        return "\n".join([x for x in texts if x]).strip()
    return str(content).strip()


def detector_positive(raw: str) -> Optional[bool]:
    yn = normalize_yn(raw)
    if yn is None:
        return None
    return yn == "是"


def map_true_label_from_parent(parent_name: str) -> Optional[str]:
    if "烧痕" in parent_name:
        return "burn"
    if "板边分层" in parent_name:
        return "edge_delam"
    if "导体" in parent_name:
        return "conductor"
    if "气泡" in parent_name:
        return "bubble"
    if "变形" in parent_name:
        return "deform"
    if "污染" in parent_name:
        return "contam"
    return None


def collect_labeled_images(root: Path) -> List[Tuple[Path, str]]:
    out: List[Tuple[Path, str]] = []
    for p in root.rglob("*"):
        if not is_image(p):
            continue
        lbl = map_true_label_from_parent(p.parent.name)
        if lbl is not None:
            out.append((p, lbl))
    return sorted(out, key=lambda x: str(x[0]))


def call_detector_stateless(api_key: str, base_url: str, model: str, image: Path, prompt: str) -> str:
    dashscope.api_key = api_key
    dashscope.base_http_api_url = base_url
    messages = [
        {
            "role": "user",
            "content": [
                {"image": image_to_uri(image)},
                {"text": prompt},
            ],
        }
    ]
    response = MultiModalConversation.call(model=model, messages=messages)
    if response.status_code != 200:
        raise RuntimeError(f"{response.code}: {response.message}")
    return extract_response_text(response)


def simulate_order(order: Tuple[str, ...], records: Dict[str, Dict]) -> Tuple[float, float, int]:
    total = len(records)
    correct = 0
    asked_total = 0
    for rec in records.values():
        pred = "none"
        asked = 0
        for did in order:
            asked += 1
            if rec["answers"][did]["positive"] is True:
                pred = did
                break
        asked_total += asked
        if pred == rec["true_label"]:
            correct += 1
    acc = correct / total if total else 0.0
    avg_asked = asked_total / total if total else 0.0
    return acc, avg_asked, correct


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="板材外观顺序提问优化实验")
    parser.add_argument("--project-root", default=r"D:\VLM\板材外观", help="数据集根目录")
    parser.add_argument("--model", default="qwen3-vl-32b-instruct", help="Qwen视觉模型名")
    parser.add_argument("--api-key", default=os.getenv("DASHSCOPE_API_KEY", ""), help="DashScope API Key")
    parser.add_argument("--max-images", type=int, default=0, help="最多处理图片数，0表示全部")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/api/v1", help="DashScope base_http_api_url")
    parser.add_argument("--output-dir", default="order_opt_results_board", help="输出目录")
    parser.add_argument("--force-refresh", action="store_true", help="忽略缓存重新调用API")
    parser.add_argument("--top-k", type=int, default=10, help="输出前K个最优顺序")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise ValueError("未提供 API Key。请设置 DASHSCOPE_API_KEY 或传 --api-key")

    root = Path(args.project_root).resolve()
    output_dir = (root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "answers_cache.json"

    labeled = collect_labeled_images(root)
    if args.max_images > 0:
        labeled = labeled[: args.max_images]
    if not labeled:
        raise ValueError("未找到可用标注图像。")

    if cache_path.exists() and not args.force_refresh:
        records = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        records = {}

    tmp_dir = Path(tempfile.mkdtemp(prefix="board_order_opt_")).resolve()
    try:
        for idx, (img, true_lbl) in enumerate(labeled, start=1):
            rid = str(img.relative_to(root)).replace("\\", "/")
            if rid not in records:
                records[rid] = {"image": str(img), "true_label": true_lbl, "answers": {}}

            print(f"[{idx}/{len(labeled)}] {rid}")
            rec = records[rid]
            rec["true_label"] = true_lbl

            for det in DETECTORS:
                if (not args.force_refresh) and (det.defect_id in rec["answers"]):
                    continue
                upload_img = unique_copy(img, tmp_dir)
                try:
                    raw = call_detector_stateless(
                        api_key=args.api_key,
                        base_url=args.base_url,
                        model=args.model,
                        image=upload_img,
                        prompt=det.prompt,
                    )
                    rec["answers"][det.defect_id] = {
                        "raw": raw,
                        "positive": detector_positive(raw),
                    }
                except Exception as ex:
                    rec["answers"][det.defect_id] = {
                        "raw": f"ERROR: {ex}",
                        "positive": None,
                    }

            cache_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_ids = tuple([d.defect_id for d in DETECTORS])
    scored = []
    for order in itertools.permutations(all_ids):
        acc, avg_asked, correct = simulate_order(order, records)
        scored.append(
            {
                "order": order,
                "accuracy": acc,
                "avg_questions": avg_asked,
                "correct": correct,
                "total": len(records),
            }
        )

    scored.sort(key=lambda x: (-x["accuracy"], x["avg_questions"], x["order"]))
    top = scored[: max(1, args.top_k)]
    best = top[0]
    name_map = {d.defect_id: d.defect_name for d in DETECTORS}

    report = {
        "model": args.model,
        "base_url": args.base_url,
        "stateless_per_question": True,
        "images_used": len(records),
        "best_order": list(best["order"]),
        "best_order_named": [f"{x}({name_map[x]})" for x in best["order"]],
        "best_accuracy": best["accuracy"],
        "best_avg_questions": best["avg_questions"],
        "top_k": [
            {
                "rank": i + 1,
                "order": list(r["order"]),
                "accuracy": r["accuracy"],
                "avg_questions": r["avg_questions"],
                "correct": r["correct"],
                "total": r["total"],
            }
            for i, r in enumerate(top)
        ],
    }

    (output_dir / "order_optimization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Best order:", " -> ".join(report["best_order_named"]))
    print(f"Accuracy: {best['correct']}/{best['total']} = {best['accuracy']:.4f}")
    print(f"Avg questions: {best['avg_questions']:.4f}")
    print(f"报告文件: {output_dir / 'order_optimization_report.json'}")


if __name__ == "__main__":
    main()
