import argparse
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

import dashscope
from dashscope import MultiModalConversation

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def image_to_uri(path: Path) -> str:
    # Windows local file format: file://D:/xxx.png
    return f"file://{path.resolve().as_posix()}"


def parse_response_text(response) -> str:
    content = response.output.choices[0].message.content
    if isinstance(content, list):
        text_parts = [c.get("text", "") for c in content if isinstance(c, dict)]
        return "\n".join([t for t in text_parts if t]).strip()
    return str(content).strip()


def call_once(model: str, messages: List[Dict]) -> Tuple[str, str]:
    response = MultiModalConversation.call(model=model, messages=messages)
    if response.status_code != 200:
        raise RuntimeError(f"{response.code}: {response.message}")
    return parse_response_text(response), str(response.request_id)


def load_rounds(rounds_file: Path) -> List[Dict]:
    data = json.loads(rounds_file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("rounds_file 必须是 JSON 数组。")

    rounds: List[Dict] = []
    for i, item in enumerate(data, start=1):
        if isinstance(item, str):
            rounds.append({"name": f"round_{i}", "prompt": item})
            continue
        if isinstance(item, dict):
            prompt = str(item.get("prompt", "")).strip()
            if not prompt:
                raise ValueError(f"第 {i} 轮缺少 prompt")
            rounds.append(
                {
                    "name": str(item.get("name", f"round_{i}")),
                    "prompt": prompt,
                    "images": item.get("images", []),
                    "attach_images": bool(item.get("attach_images", True)),
                }
            )
            continue
        raise ValueError(f"第 {i} 轮格式错误，需为字符串或对象。")
    return rounds


def resolve_image_list(images_arg: List[str]) -> List[Path]:
    paths: List[Path] = []
    for s in images_arg:
        p = Path(s).resolve()
        if not p.exists():
            raise FileNotFoundError(f"图像不存在: {p}")
        if p.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"不支持的图像格式: {p}")
        paths.append(p)
    return paths


def make_unique_upload_images(images: List[Path], temp_dir: Path) -> List[Path]:
    # 规避 OSS FileAlreadyExists：为每次请求生成唯一文件名副本
    unique_paths: List[Path] = []
    for src in images:
        unique_name = f"{src.stem}_{uuid.uuid4().hex}{src.suffix}"
        dst = temp_dir / unique_name
        shutil.copy2(src, dst)
        unique_paths.append(dst)
    return unique_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLM 多轮对话调用脚本（不做动态prompt构造）")
    parser.add_argument("--model", default="qwen3-vl-32b-instruct", help="模型名")
    parser.add_argument("--api-key", default=os.getenv("DASHSCOPE_API_KEY", ""), help="DashScope API Key")
    parser.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="默认图像列表（空格分隔多个），每轮可在 rounds_file 内覆盖",
    )
    parser.add_argument(
        "--rounds-file",
        default="",
        help="多轮提示词 JSON 文件",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="启用交互模式，逐轮手动输入prompt",
    )
    parser.add_argument(
        "--interactive-max-rounds",
        type=int,
        default=0,
        help="交互模式最大轮数，0表示不限",
    )
    parser.add_argument(
        "--base-url",
        default="https://dashscope.aliyuncs.com/api/v1",
        help="DashScope base_http_api_url",
    )
    parser.add_argument(
        "--system-prompt",
        default="",
        help="可选系统提示词",
    )
    parser.add_argument(
        "--output",
        default="vlm_dialog_result.json",
        help="结果输出 JSON 文件路径",
    )
    return parser.parse_args()


def run_file_rounds(args: argparse.Namespace, default_images: List[Path], messages: List[Dict]) -> List[Dict]:
    rounds = load_rounds(Path(args.rounds_file).resolve())
    round_results = []
    for idx, r in enumerate(rounds, start=1):
        round_images = default_images
        if isinstance(r.get("images"), list) and r.get("images"):
            round_images = resolve_image_list([str(x) for x in r["images"]])

        content = []
        if bool(r.get("attach_images", True)):
            upload_images = make_unique_upload_images(round_images, args._upload_temp_dir)
            for p in upload_images:
                content.append({"image": image_to_uri(p)})
        content.append({"text": r["prompt"]})

        messages.append({"role": "user", "content": content})
        answer, req_id = call_once(args.model, messages)
        messages.append({"role": "assistant", "content": [{"text": answer}]})

        round_results.append(
            {
                "round_index": idx,
                "round_name": r["name"],
                "prompt": r["prompt"],
                "images": [str(p) for p in round_images] if bool(r.get("attach_images", True)) else [],
                "request_id": req_id,
                "response": answer,
            }
        )
        print(f"[{idx}/{len(rounds)}] {r['name']} 完成")
    return round_results


def run_interactive(args: argparse.Namespace, default_images: List[Path], messages: List[Dict]) -> List[Dict]:
    print("进入 interactive 模式。输入 exit/quit 结束。")
    print("可用前缀：/noimg 提示词（本轮不带图）, /img 提示词（本轮强制带默认图）")
    print("默认行为：仅第1轮自动带图，后续轮默认不带图（避免重复上传冲突）。")
    round_results = []
    idx = 0
    sent_image_once = False
    while True:
        if args.interactive_max_rounds > 0 and idx >= args.interactive_max_rounds:
            print(f"达到最大轮数: {args.interactive_max_rounds}")
            break

        try:
            user_input = input("user> ").strip()
        except EOFError:
            print("检测到EOF，结束 interactive。")
            break
        except KeyboardInterrupt:
            print("\n检测到中断，结束 interactive。")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        force_with_image = False
        force_no_image = False
        prompt = user_input
        if user_input.startswith("/noimg "):
            force_no_image = True
            prompt = user_input[len("/noimg ") :].strip()
        elif user_input.startswith("/img "):
            force_with_image = True
            prompt = user_input[len("/img ") :].strip()
        if not prompt:
            print("提示词为空，已跳过。")
            continue

        idx += 1
        if force_no_image:
            attach_images = False
        elif force_with_image:
            attach_images = True
        else:
            attach_images = not sent_image_once

        content = []
        if attach_images:
            upload_images = make_unique_upload_images(default_images, args._upload_temp_dir)
            for p in upload_images:
                content.append({"image": image_to_uri(p)})
        content.append({"text": prompt})

        try:
            messages.append({"role": "user", "content": content})
            answer, req_id = call_once(args.model, messages)
            messages.append({"role": "assistant", "content": [{"text": answer}]})
            if attach_images:
                sent_image_once = True
            print(f"assistant> {answer}")
            round_results.append(
                {
                    "round_index": idx,
                    "round_name": f"interactive_{idx}",
                    "prompt": prompt,
                    "images": [str(p) for p in default_images] if attach_images else [],
                    "request_id": req_id,
                    "response": answer,
                }
            )
        except Exception as ex:
            print(f"assistant(error)> {ex}")
            round_results.append(
                {
                    "round_index": idx,
                    "round_name": f"interactive_{idx}",
                    "prompt": prompt,
                    "images": [str(p) for p in default_images] if attach_images else [],
                    "error": str(ex),
                }
            )

    return round_results


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise ValueError("未提供 API Key。请设置 DASHSCOPE_API_KEY 或传 --api-key")
    if not args.interactive and not args.rounds_file:
        raise ValueError("非interactive模式下，必须提供 --rounds-file")

    dashscope.api_key = args.api_key
    dashscope.base_http_api_url = args.base_url
    args._upload_temp_dir = Path(tempfile.mkdtemp(prefix="vlm_upload_")).resolve()

    try:
        default_images = resolve_image_list(args.images)

        messages: List[Dict] = []
        if args.system_prompt.strip():
            messages.append({"role": "system", "content": [{"text": args.system_prompt.strip()}]})

        if args.interactive:
            round_results = run_interactive(args, default_images, messages)
        else:
            round_results = run_file_rounds(args, default_images, messages)

        output = {
            "model": args.model,
            "base_url": args.base_url,
            "mode": "interactive" if args.interactive else "file_rounds",
            "default_images": [str(p) for p in default_images],
            "rounds_total": len(round_results),
            "rounds": round_results,
        }
        out_path = Path(args.output).resolve()
        out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"完成，结果已保存: {out_path}")
    finally:
        shutil.rmtree(args._upload_temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
