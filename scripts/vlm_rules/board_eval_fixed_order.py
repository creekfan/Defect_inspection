import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估板材外观固定提问顺序准确率")
    parser.add_argument(
        "--cache",
        default=r"D:\VLM\板材外观\order_opt_results_board\answers_cache.json",
        help="answers_cache.json 路径",
    )
    parser.add_argument(
        "--order",
        default="edge_delam,contam,bubble,burn,deform,conductor",
        help="固定顺序，逗号分隔 defect_id",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache = json.loads(Path(args.cache).read_text(encoding="utf-8"))
    order = [x.strip() for x in args.order.split(",") if x.strip()]

    wrong = []
    correct = 0
    total = len(cache)
    asked_total = 0

    for rel_path, rec in cache.items():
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
        else:
            wrong.append(
                {
                    "image": rel_path,
                    "true": rec["true_label"],
                    "pred": pred,
                }
            )

    print(f"order={order}")
    print(f"accuracy={correct}/{total}={correct/total:.4f}")
    print(f"avg_questions={asked_total/total:.4f}")
    print(f"wrong_count={len(wrong)}")
    for item in wrong:
        print(f"{item['image']}\ttrue={item['true']}\tpred={item['pred']}")


if __name__ == "__main__":
    main()
