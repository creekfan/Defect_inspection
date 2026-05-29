import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]


DATASET_CONFIGS = {
    "SMD": {
        "json_path": PROJECT_ROOT / "configs" / "SMD.json",
        "aliases": {
            "受扰焊点": "受扰焊点",
            "disturbedsolderjoint": "受扰焊点",
            "disturbed": "受扰焊点",
            "悬出": "悬出",
            "旋出": "悬出",
            "立碑": "悬出",
            "endoverhang": "悬出",
            "lift": "悬出",
            "桥接": "桥接",
            "引脚桥接": "桥接",
            "solderbridging": "桥接",
            "bridge": "桥接",
            "焊锡毛刺": "焊锡毛刺",
            "毛刺": "焊锡毛刺",
            "solderburr": "焊锡毛刺",
            "burr": "焊锡毛刺",
            "胶点": "胶点",
            "gluecontamination": "胶点",
            "glue": "胶点",
            "元件损坏": "元件损坏",
            "损坏": "元件损坏",
            "componentdamage": "元件损坏",
            "damage": "元件损坏",
        },
    },
    "THD": {
        "json_path": PROJECT_ROOT / "configs" / "THD.json",
        "aliases": {
            "焊点裂缝": "焊点裂缝",
            "焊点": "焊点裂缝",
            "solderjointdefect": "焊点裂缝",
            "soldercrack": "焊点裂缝",
            "引线": "引线",
            "thd引线": "引线",
            "leadformingdamage": "引线",
            "lead": "引线",
            "元件本体损伤": "元件本体损伤",
            "元件损伤": "元件本体损伤",
            "损伤": "元件本体损伤",
            "componentbodydamage": "元件本体损伤",
            "damage": "元件本体损伤",
        },
    },
    "压接件": {
        "json_path": PROJECT_ROOT / "configs" / "crimp.json",
        "aliases": {
            "壳体缺陷": "壳体缺陷",
            "压接器": "壳体缺陷",
            "housingdefect": "壳体缺陷",
            "connector": "壳体缺陷",
            "针体缺陷": "针体缺陷",
            "针体": "针体缺陷",
            "pindefect": "针体缺陷",
            "pin": "针体缺陷",
            "金手指缺陷": "金手指缺陷",
            "金手指": "金手指缺陷",
            "goldfingerdefect": "金手指缺陷",
            "gold_finger": "金手指缺陷",
        },
    },
    "结构件": {
        "json_path": PROJECT_ROOT / "configs" / "structure.json",
        "aliases": {
            "安装孔": "安装孔",
            "mountinghole": "安装孔",
            "mount_hole": "安装孔",
            "导线": "导线",
            "wiretermination": "导线",
            "wire": "导线",
            "端子": "端子",
            "terminalwire": "端子",
            "terminal": "端子",
        },
    },
    "板材外观": {
        "json_path": PROJECT_ROOT / "configs" / "board.json",
        "aliases": {
            "起泡": "起泡",
            "气泡": "起泡",
            "laminationstructuredefects": "起泡",
            "bubble": "起泡",
            "变形": "变形",
            "boardedgeandwarpingdefects": "变形",
            "deform": "变形",
            "导体损伤": "导体损伤",
            "导体": "导体损伤",
            "conductorpadintegritydamage": "导体损伤",
            "conductor": "导体损伤",
            "污染与焊料异常": "污染与焊料异常",
            "污染": "污染与焊料异常",
            "contaminationandsolderanomalies": "污染与焊料异常",
            "contam": "污染与焊料异常",
            "板边分层": "板边分层",
            "edgedelam": "板边分层",
            "burn marks": "烧痕",
            "burnmarks": "烧痕",
            "烧痕": "烧痕",
            "burn": "烧痕",
        },
    },
}


DATASET_ALIASES = {
    "smd": "SMD",
    "thd": "THD",
    "压接件": "压接件",
    "crimp": "压接件",
    "结构件": "结构件",
    "structure": "结构件",
    "板材外观": "板材外观",
    "board": "板材外观",
}


def normalize_token(text: str) -> str:
    return "".join((text or "").strip().lower().split())


def resolve_dataset(dataset: str) -> str:
    key = normalize_token(dataset)
    if key in DATASET_ALIASES:
        return DATASET_ALIASES[key]
    raise KeyError(f"不支持的数据集: {dataset}")


def load_items(dataset_name: str) -> List[Dict]:
    config = DATASET_CONFIGS[dataset_name]
    payload = json.loads(config["json_path"].read_text(encoding="utf-8"))
    items = payload.get("inspection_items", [])
    if not isinstance(items, list):
        raise ValueError(f"{config['json_path']} 中 inspection_items 格式错误")
    return items


def resolve_item(dataset_name: str, defect_name: str) -> Tuple[str, Dict]:
    aliases = DATASET_CONFIGS[dataset_name]["aliases"]
    normalized = normalize_token(defect_name)
    target_name = aliases.get(normalized)
    if target_name is None:
        available = ", ".join(sorted({v for v in aliases.values()}))
        raise KeyError(f"未找到缺陷项: {defect_name}。当前支持: {available}")

    for item in load_items(dataset_name):
        if item.get("name_zh") == target_name:
            return target_name, item

    raise KeyError(f"{dataset_name} 配置中缺少缺陷项: {target_name}")


def build_prompt(dataset_name: str, item: Dict) -> str:
    item_name = str(item.get("name_zh", "")).strip()
    definition = str(item.get("definition_zh", "")).strip()
    visual_cues = [str(x).strip() for x in item.get("visual_cues_zh", []) if str(x).strip()]
    risk_terms = [str(x).strip() for x in item.get("risk_terms_zh", []) if str(x).strip()]

    visual_lines = "\n".join([f"{idx}. {cue}" for idx, cue in enumerate(visual_cues, start=1)]) or "1. 无"
    risk_lines = "\n".join([f"{idx}. {risk}" for idx, risk in enumerate(risk_terms, start=1)]) or "1. 无"

    return f"""你是一名电子制造视觉质检助手。
已知该图像的细粒度分类结果为：{dataset_name}/{item_name}。
你只需要围绕“{item_name}”这一项做判定，不要扩展到其他缺陷。

判定定义：
{definition}

合格时可参考的视觉线索：
{visual_lines}

该缺陷对应的典型风险：
{risk_lines}

请完成以下任务：
1. 判断该图像在“{item_name}”这一项上是“合格”“不合格”还是“无法判断”。
2. 给出判断依据，必须严格基于图中可见证据，并尽量对应到上述判定定义或视觉线索。
3. 给出该缺陷对应的风险。

输出要求：
1. 只输出一个 JSON 对象，不要输出额外说明。
2. `是否合格` 只能填写：`合格`、`不合格`、`无法判断`。
3. `判断依据` 使用字符串数组，列出 1 到 3 条依据。
4. `缺陷对应风险` 使用字符串数组：
   - 若判定为“不合格”，优先从“典型风险”中选择最相关内容。
   - 若判定为“合格”，填写 `["未见该缺陷对应风险"]`。
   - 若判定为“无法判断”，填写 `["风险无法可靠判断"]`。

输出格式：
{{
  "是否合格": "合格/不合格/无法判断",
  "判断依据": [
    "依据1",
    "依据2"
  ],
  "缺陷对应风险": [
    "风险1",
    "风险2"
  ]
}}"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="根据细粒度分类结果构造对应质检 prompt")
    parser.add_argument("--dataset", required=False, help="大类名称，例如 SMD / THD / 压接件 / 结构件 / 板材外观")
    parser.add_argument("--defect", required=False, help="细粒度缺陷名称或别名")
    parser.add_argument("--output", default="", help="可选：将 prompt 写入文件")
    parser.add_argument("--list", action="store_true", help="列出支持的数据集和缺陷项")
    return parser.parse_args()


def list_supported() -> str:
    lines: List[str] = []
    for dataset_name, config in DATASET_CONFIGS.items():
        names = sorted({v for v in config["aliases"].values()})
        lines.append(f"{dataset_name}: {', '.join(names)}")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.list:
        print(list_supported())
        return

    if not args.dataset or not args.defect:
        raise ValueError("非 --list 模式下，必须同时提供 --dataset 和 --defect")

    dataset_name = resolve_dataset(args.dataset)
    _, item = resolve_item(dataset_name, args.defect)
    prompt = build_prompt(dataset_name, item)

    if args.output:
        output_path = Path(args.output).resolve()
        output_path.write_text(prompt, encoding="utf-8")
        print(f"Prompt 已写入: {output_path}")
        return

    print(prompt)


if __name__ == "__main__":
    main()
