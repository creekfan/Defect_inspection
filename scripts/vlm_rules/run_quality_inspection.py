import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dashscope
import joblib
import numpy as np
import torch
from dashscope import MultiModalConversation
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASSIFICATION_DIR = PROJECT_ROOT / "scripts" / "classification"
if str(CLASSIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(CLASSIFICATION_DIR))

import build_defect_prompt as prompt_builder
import train_top5_feature_classifier as top5_classifier


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


FINE_GRAINED_RULES: Dict[str, Dict[str, Any]] = {
    "SMD": {
        "decision_mode": "bridge_gate_then_ordered_early_stop_with_last_fallback",
        "order": ["bridge", "glue", "burr", "disturbed", "lift", "damage"],
        "fallback_defect_id": "damage",
        "detectors": {
            "bridge": {
                "name": "桥接",
                "type": "two_stage",
                "gate_prompt": "图中是否存在多引脚焊点？仅回答是或否。",
                "confirm_prompt": "引脚之间是否存在不规则金属？仅回答是或否。",
            },
            "glue": {"name": "胶点", "type": "single", "prompt": "图中是否有橘红色胶点？仅回答是或否。"},
            "burr": {"name": "焊锡毛刺", "type": "single", "prompt": "图中元件是否有异常尖锐金属突起？仅回答是或否。"},
            "disturbed": {
                "name": "受扰焊点",
                "type": "single",
                "prompt": "图中金属焊点表面是否有非常多的不规则褶皱纹理？仅回答是或否，无法观察的情况下回答否。",
            },
            "lift": {"name": "悬出", "type": "single", "prompt": "图中元件的一端是否翘起？仅回答是或否。"},
            "damage": {
                "name": "元件损坏",
                "type": "single",
                "prompt": "图像非金属元件是否存在裂缝？只有明确看到裂缝时回复是，否则回答否。",
            },
        },
    },
    "板材外观": {
        "decision_mode": "ordered_early_stop_with_last_fallback",
        "order": ["edge_delam", "contam", "burn", "deform", "bubble", "conductor"],
        "fallback_defect_id": "conductor",
        "detectors": {
            "edge_delam": {"name": "板边分层", "type": "single", "prompt": "图中的PCB板的边缘是否有明显的白色分层状况？仅回答是或否。"},
            "contam": {
                "name": "污染与焊料异常",
                "type": "single",
                "prompt": "图中电路板是否上是否发生银白色金属焊料飞溅、液体污染或者白色絮状物污染？仅回答是或否。",
            },
            "burn": {"name": "烧痕", "type": "single", "prompt": "图中的PCB板上是否有明显烧焦痕迹？仅回答是或否。"},
            "deform": {"name": "变形", "type": "single", "prompt": "图中电路板是否发生变形、扭曲？仅回答是或否。"},
            "bubble": {"name": "起泡", "type": "single", "prompt": "图中电路板上是否有明显的白色起泡？仅回答是或否。"},
            "conductor": {"name": "导体损伤", "type": "single", "prompt": "图中的PCB板上是否有条状导体？仅回答是或否。"},
        },
    },
    "结构件": {
        "decision_mode": "two_step_complete_tree",
        "detectors": {
            "wire": {"name": "导线", "type": "single", "prompt": "图中是否有螺栓结构？仅回答是或者否。"},
            "terminal": {"name": "端子", "type": "single", "prompt": "图中是否有被绝缘皮包裹着的端子？仅回答是或者否。"},
            "mount_hole": {"name": "安装孔", "type": "single", "prompt": "图中是否有金属安装孔洞？仅回答是或者否。"},
        },
    },
    "压接件": {
        "decision_mode": "two_step_complete_tree",
        "detectors": {
            "connector": {
                "name": "壳体缺陷",
                "type": "single",
                "prompt": "能否在图中找到白色的塑料压接器或白色多孔压接件？仅回答是或者否。",
            },
            "pin": {"name": "针体缺陷", "type": "single", "prompt": "图中是否有金色圆柱状且末端尖锐的针体？仅回答是或者否。"},
            "gold_finger": {"name": "金手指缺陷", "type": "single", "prompt": "图中是否有金色片状金手指？仅回答是或者否。"},
        },
    },
    "THD": {
        "decision_mode": "lead_damage_gate_then_solder_crack",
        "detectors": {
            "lead": {"name": "引线", "type": "single", "prompt": "图中是否有引线连接圆柱状电子元件？仅回答是或者否。"},
            "damage": {"name": "元件本体损伤", "type": "single", "prompt": "图中电子元件的非金属外壳是否有明显损伤？仅回答是或者否。"},
            "solder_crack": {"name": "焊点裂缝", "type": "single", "prompt": "能否在图中金属焊接处发现明显裂缝？仅回答是或者否。"},
        },
    },
}


def image_to_uri(path: Path) -> str:
    return f"file://{path.resolve().as_posix()}"


def unique_copy(image: Path, tmp_dir: Path) -> Path:
    dst = tmp_dir / f"{image.stem}_{uuid.uuid4().hex}{image.suffix}"
    shutil.copy2(image, dst)
    return dst


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_yn(text: str) -> Optional[str]:
    normalized = (text or "").strip().replace("不是", "否").replace("并非", "否")
    match = re.search(r"(是|否)", normalized)
    return match.group(1) if match else None


def extract_response_text(response) -> str:
    content = response.output.choices[0].message.content
    if isinstance(content, list):
        texts = [item.get("text", "") for item in content if isinstance(item, dict)]
        return "\n".join([text for text in texts if text]).strip()
    return str(content).strip()


def strip_code_fence(text: str) -> str:
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_+-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def parse_json_object(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    stripped = strip_code_fence(text)
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed, None
        return None, "模型输出不是 JSON 对象"
    except Exception:
        pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            if isinstance(parsed, dict):
                return parsed, None
            return None, "截取后的模型输出不是 JSON 对象"
        except Exception as exc:
            return None, f"JSON 解析失败: {exc}"
    return None, "未找到可解析的 JSON 对象"


def call_vlm_once(
    model: str,
    api_key: str,
    base_url: str,
    image: Path,
    prompt: str,
    tmp_dir: Path,
) -> Dict[str, Any]:
    dashscope.api_key = api_key
    dashscope.base_http_api_url = base_url
    upload_image = unique_copy(image, tmp_dir)
    messages = [
        {
            "role": "user",
            "content": [
                {"image": image_to_uri(upload_image)},
                {"text": prompt},
            ],
        }
    ]
    response = MultiModalConversation.call(model=model, messages=messages)
    if response.status_code != 200:
        raise RuntimeError(f"{response.code}: {response.message}")
    return {
        "model": model,
        "request_id": str(response.request_id),
        "prompt": prompt,
        "raw_response": extract_response_text(response),
    }


def run_single_detector(
    image_path: Path,
    detector_id: str,
    detector_cfg: Dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
    tmp_dir: Path,
) -> Dict[str, Any]:
    result = call_vlm_once(
        model=model,
        api_key=api_key,
        base_url=base_url,
        image=image_path,
        prompt=str(detector_cfg["prompt"]),
        tmp_dir=tmp_dir,
    )
    yn = normalize_yn(result["raw_response"])
    result.update(
        {
            "detector_id": detector_id,
            "detector_name": detector_cfg["name"],
            "parsed_yes_no": yn,
            "positive": yn == "是" if yn is not None else None,
        }
    )
    return result


def run_two_stage_detector(
    image_path: Path,
    detector_id: str,
    detector_cfg: Dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
    tmp_dir: Path,
) -> Dict[str, Any]:
    gate_result = call_vlm_once(
        model=model,
        api_key=api_key,
        base_url=base_url,
        image=image_path,
        prompt=str(detector_cfg["gate_prompt"]),
        tmp_dir=tmp_dir,
    )
    gate_yn = normalize_yn(gate_result["raw_response"])
    confirm_result: Optional[Dict[str, Any]] = None
    confirm_yn: Optional[str] = None

    if gate_yn == "是":
        confirm_result = call_vlm_once(
            model=model,
            api_key=api_key,
            base_url=base_url,
            image=image_path,
            prompt=str(detector_cfg["confirm_prompt"]),
            tmp_dir=tmp_dir,
        )
        confirm_yn = normalize_yn(confirm_result["raw_response"])

    positive: Optional[bool]
    if gate_yn == "否":
        positive = False
    elif gate_yn == "是" and confirm_yn is not None:
        positive = confirm_yn == "是"
    else:
        positive = None

    return {
        "detector_id": detector_id,
        "detector_name": detector_cfg["name"],
        "type": "two_stage",
        "gate": {
            "prompt": detector_cfg["gate_prompt"],
            "request_id": gate_result["request_id"],
            "raw_response": gate_result["raw_response"],
            "parsed_yes_no": gate_yn,
        },
        "confirm": None
        if confirm_result is None
        else {
            "prompt": detector_cfg["confirm_prompt"],
            "request_id": confirm_result["request_id"],
            "raw_response": confirm_result["raw_response"],
            "parsed_yes_no": confirm_yn,
        },
        "positive": positive,
    }


def predict_top5(
    image_path: Path,
    model_path: Path,
    device_arg: str,
) -> Dict[str, Any]:
    payload = joblib.load(model_path.resolve())
    device = top5_classifier.resolve_device(device_arg)
    dataset = top5_classifier.PredictionDataset(
        [image_path],
        top5_classifier.build_eval_transform(payload["image_size"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    feature_blocks: List[np.ndarray] = []
    for arch in payload["feature_archs"]:
        model = top5_classifier.build_feature_extractor(arch).to(device)
        block_features: List[np.ndarray] = []
        with torch.no_grad():
            for images, _paths in loader:
                images = images.to(device)
                if payload["tta"] == "flips":
                    variants = [
                        images,
                        torch.flip(images, dims=[3]),
                        torch.flip(images, dims=[2]),
                        torch.flip(images, dims=[2, 3]),
                    ]
                    features = [model(variant) for variant in variants]
                    features = torch.stack(features, dim=0).mean(dim=0)
                else:
                    features = model(images)
                if features.ndim > 2:
                    features = features.flatten(1)
                block_features.append(features.cpu().numpy())
        feature_blocks.append(np.concatenate(block_features, axis=0))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    features = np.concatenate(feature_blocks, axis=1)
    if payload.get("add_handcrafted"):
        features = np.concatenate([features, top5_classifier.extract_handcrafted_features([image_path])], axis=1)

    raw_predictions, score_matrix = top5_classifier.predict_classifier(payload["model"], payload["classifier"], features)
    post_predictions = top5_classifier.apply_post_rules([image_path], raw_predictions, payload["class_names"])

    raw_class_idx = int(raw_predictions[0])
    final_class_idx = int(post_predictions[0])
    score_vector = np.asarray(score_matrix[0]).tolist()

    return {
        "model_path": str(model_path.resolve()),
        "device": str(device),
        "feature_archs": payload["feature_archs"],
        "classifier": payload["classifier"],
        "tta": payload["tta"],
        "add_handcrafted": bool(payload.get("add_handcrafted")),
        "class_names": payload["class_names"],
        "raw_predicted_label": payload["class_names"][raw_class_idx],
        "predicted_label": payload["class_names"][final_class_idx],
        "confidence": float(np.max(score_matrix[0])),
        "score_vector": score_vector,
    }


def run_fine_grained(
    dataset_name: str,
    image_path: Path,
    api_key: str,
    base_url: str,
    model: str,
    tmp_dir: Path,
) -> Dict[str, Any]:
    cfg = FINE_GRAINED_RULES[dataset_name]
    detectors = cfg["detectors"]
    steps: List[Dict[str, Any]] = []

    def single(detector_id: str) -> Dict[str, Any]:
        result = run_single_detector(
            image_path=image_path,
            detector_id=detector_id,
            detector_cfg=detectors[detector_id],
            api_key=api_key,
            base_url=base_url,
            model=model,
            tmp_dir=tmp_dir,
        )
        steps.append(result)
        return result

    if dataset_name == "SMD":
        bridge_result = run_two_stage_detector(
            image_path=image_path,
            detector_id="bridge",
            detector_cfg=detectors["bridge"],
            api_key=api_key,
            base_url=base_url,
            model=model,
            tmp_dir=tmp_dir,
        )
        steps.append(bridge_result)
        if bridge_result["positive"] is True:
            predicted_id = "bridge"
            decision_reason = "bridge_two_stage_positive"
            fallback_used = False
        else:
            predicted_id = cfg["fallback_defect_id"]
            decision_reason = "last_fallback_after_all_negative_or_unparsed"
            fallback_used = True
            for detector_id in cfg["order"][1:]:
                result = single(detector_id)
                if result["positive"] is True:
                    predicted_id = detector_id
                    decision_reason = f"{detector_id}_positive"
                    fallback_used = False
                    break
    elif dataset_name == "板材外观":
        predicted_id = cfg["fallback_defect_id"]
        decision_reason = "last_fallback_after_all_negative_or_unparsed"
        fallback_used = True
        for detector_id in cfg["order"]:
            result = single(detector_id)
            if result["positive"] is True:
                predicted_id = detector_id
                decision_reason = f"{detector_id}_positive"
                fallback_used = False
                break
    elif dataset_name == "结构件":
        wire = single("wire")
        if wire["positive"] is True:
            predicted_id = "wire"
            decision_reason = "wire_positive"
        else:
            terminal = single("terminal")
            if terminal["positive"] is True:
                predicted_id = "terminal"
                decision_reason = "terminal_positive"
            else:
                predicted_id = "mount_hole"
                decision_reason = "wire_negative_then_terminal_negative_fallback_mount_hole"
        fallback_used = predicted_id == "mount_hole"
    elif dataset_name == "压接件":
        connector = single("connector")
        if connector["positive"] is True:
            predicted_id = "connector"
            decision_reason = "connector_positive"
        else:
            pin = single("pin")
            if pin["positive"] is True:
                predicted_id = "pin"
                decision_reason = "pin_positive"
            else:
                predicted_id = "gold_finger"
                decision_reason = "connector_negative_then_pin_negative_fallback_gold_finger"
        fallback_used = predicted_id == "gold_finger"
    elif dataset_name == "THD":
        lead = single("lead")
        if lead["positive"] is True:
            damage = single("damage")
            if damage["positive"] is True:
                predicted_id = "damage"
                decision_reason = "lead_positive_and_damage_positive"
            else:
                predicted_id = "lead"
                decision_reason = "lead_positive_and_damage_not_positive"
        else:
            solder_crack = single("solder_crack")
            if solder_crack["positive"] is True:
                predicted_id = "solder_crack"
                decision_reason = "lead_not_positive_and_solder_crack_positive"
            else:
                predicted_id = "damage"
                decision_reason = "lead_not_positive_and_solder_crack_not_positive_fallback_damage"
        fallback_used = predicted_id == "damage" and decision_reason.endswith("fallback_damage")
    else:
        raise KeyError(f"不支持的细粒度规则数据集: {dataset_name}")

    predicted_name = detectors[predicted_id]["name"]
    return {
        "dataset": dataset_name,
        "decision_mode": cfg["decision_mode"],
        "model": model,
        "predicted_defect_id": predicted_id,
        "predicted_defect_name": predicted_name,
        "decision_reason": decision_reason,
        "fallback_used": fallback_used,
        "steps": steps,
    }


def build_final_prompt(dataset_name: str, defect_name: str) -> str:
    canonical_dataset = prompt_builder.resolve_dataset(dataset_name)
    _, item = prompt_builder.resolve_item(canonical_dataset, defect_name)
    return prompt_builder.build_prompt(canonical_dataset, item)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统一入口：输入图片 -> 五分类 -> 细粒度分类 -> 构造最终 prompt -> 调 VLM 输出质检结果")
    parser.add_argument("--image", required=True, help="输入图片路径")
    parser.add_argument(
        "--top5-model-path",
        default=str(PROJECT_ROOT / "artifacts" / "classification" / "top5_best" / "model.joblib"),
        help="五分类模型路径",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="五分类推理设备")
    parser.add_argument("--api-key", default=os.getenv("DASHSCOPE_API_KEY", ""), help="DashScope API Key")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/api/v1", help="DashScope base_http_api_url")
    parser.add_argument("--fine-grained-model", default="qwen3-vl-32b-instruct", help="细粒度分类 VLM 模型")
    parser.add_argument("--final-model", default="qwen3-vl-32b-instruct", help="最终质检 VLM 模型")
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "artifacts" / "inspection_runs"),
        help="所有运行日志的根目录",
    )
    parser.add_argument("--run-name", default="", help="可选：指定本次运行目录名")
    parser.add_argument("--dry-run", action="store_true", help="仍执行五分类和细粒度分类，但跳过最终质检 VLM 调用")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"图像不存在: {image_path}")
    if image_path.suffix.lower() not in IMAGE_EXTS:
        raise ValueError(f"不支持的图像格式: {image_path}")

    if not args.api_key:
        raise ValueError("未提供 API Key。请设置 DASHSCOPE_API_KEY 或传 --api-key")

    run_name = args.run_name.strip() or f"{image_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(args.output_root).resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    save_json(
        run_dir / "00_input.json",
        {
            "image": str(image_path),
            "top5_model_path": str(Path(args.top5_model_path).resolve()),
            "device": args.device,
            "base_url": args.base_url,
            "fine_grained_model": args.fine_grained_model,
            "final_model": args.final_model,
            "dry_run": bool(args.dry_run),
            "run_dir": str(run_dir),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        },
    )

    top5_result = predict_top5(
        image_path=image_path,
        model_path=Path(args.top5_model_path),
        device_arg=args.device,
    )
    save_json(run_dir / "01_top5_classification.json", top5_result)

    tmp_dir = Path(tempfile.mkdtemp(prefix="quality_inspection_")).resolve()
    try:
        fine_grained_result = run_fine_grained(
            dataset_name=top5_result["predicted_label"],
            image_path=image_path,
            api_key=args.api_key,
            base_url=args.base_url,
            model=args.fine_grained_model,
            tmp_dir=tmp_dir,
        )
        save_json(run_dir / "02_fine_grained_classification.json", fine_grained_result)

        final_prompt = build_final_prompt(
            dataset_name=top5_result["predicted_label"],
            defect_name=fine_grained_result["predicted_defect_name"],
        )
        (run_dir / "03_final_prompt.txt").write_text(final_prompt, encoding="utf-8")

        final_result_payload: Dict[str, Any]
        if args.dry_run:
            final_result_payload = {
                "skipped": True,
                "reason": "dry_run",
                "final_prompt_path": str((run_dir / "03_final_prompt.txt").resolve()),
            }
        else:
            final_call = call_vlm_once(
                model=args.final_model,
                api_key=args.api_key,
                base_url=args.base_url,
                image=image_path,
                prompt=final_prompt,
                tmp_dir=tmp_dir,
            )
            (run_dir / "04_final_vlm_raw.txt").write_text(final_call["raw_response"], encoding="utf-8")
            parsed_json, parse_error = parse_json_object(final_call["raw_response"])
            final_result_payload = {
                "model": args.final_model,
                "request_id": final_call["request_id"],
                "raw_response_path": str((run_dir / "04_final_vlm_raw.txt").resolve()),
                "parsed_result": parsed_json,
                "parse_error": parse_error,
            }
        save_json(run_dir / "05_final_result.json", final_result_payload)

        summary = {
            "image": str(image_path),
            "top5_predicted_label": top5_result["predicted_label"],
            "top5_confidence": top5_result["confidence"],
            "fine_grained_predicted_defect": fine_grained_result["predicted_defect_name"],
            "run_dir": str(run_dir),
            "final_result_path": str((run_dir / "05_final_result.json").resolve()),
        }
        if not args.dry_run and final_result_payload.get("parsed_result") is not None:
            summary["inspection_result"] = final_result_payload["parsed_result"]
        save_json(run_dir / "run_summary.json", summary)

        print(f"五分类结果: {top5_result['predicted_label']} ({top5_result['confidence']:.4f})")
        print(f"细粒度结果: {fine_grained_result['predicted_defect_name']}")
        print(f"运行目录: {run_dir}")
        if args.dry_run:
            print("已完成 dry-run，未调用最终质检 VLM。")
        else:
            print(f"最终结果文件: {run_dir / '05_final_result.json'}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
