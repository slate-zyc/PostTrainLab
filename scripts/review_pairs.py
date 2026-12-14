"""
准备隐藏模型名的同题盲审，逐题收集评分并在完成后解盲。

输入
    四模型同题生成 JSONL、抽样种子和复核目录。
输出
    questions.jsonl、mapping.jsonl、ratings.jsonl 与 summary.json。
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import re

from posttrainlab.data.sources import read_jsonl, write_json, write_jsonl


def prepare(generation: Path, output: Path, count: int, seed: int) -> None:
    """为 PPO 和三个对手配对，按种子抽题和交换 A/B。

    输入
        generation 保存 Base、5K SFT、DPO、PPO 的同题回答。
        output 是新的复核目录，count 和 seed 固定题数与顺序。
    输出
        写入仅含题目与正文的 questions.jsonl，模型映射写入 mapping.jsonl。
    """
    rows = list(read_jsonl(generation))
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("生成文件有重复题号")
    rng = Random(seed)
    chosen = rng.sample(rows, count)
    questions, mapping = [], []
    for index, row in enumerate(chosen):
        answers = row["adapters"]
        if len(answers) != 3:
            raise ValueError("需按 5K SFT、DPO、PPO 顺序提供三份 Adapter")
        sft, dpo, ppo = answers
        baselines = [("base", row["base"]), (sft["path"], sft["answer"]), (dpo["path"], dpo["answer"])]
        sides = [(ppo["path"], ppo["answer"]), baselines[index % len(baselines)]]
        if rng.getrandbits(1):
            sides.reverse()
        (model_a, answer_a), (model_b, answer_b) = sides
        review_id = f"B{index + 1:03}"
        questions.append({
            "review_id": review_id, "prompt": row["messages"], "answer_a": answer_a, "answer_b": answer_b,
        })
        mapping.append({
            "review_id": review_id, "id": row["id"], "model_a": model_a, "model_b": model_b,
            "ppo_side": "A" if model_a == ppo["path"] else "B",
        })
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "questions.jsonl", questions)
    write_jsonl(output / "mapping.jsonl", mapping)


def review(output: Path) -> None:
    """在终端显示匿名对照，并保存每次评审提交的裁决。

    输入
        output 中有 questions.jsonl，终端输入 A 分、B 分、裁决及依据。
    输出
        逐题更新 ratings.jsonl。再次运行从第一条未评分的对照开始。
    """
    ratings_file = output / "ratings.jsonl"
    ratings = list(read_jsonl(ratings_file)) if ratings_file.is_file() else []
    reviewed = {row["review_id"] for row in ratings}
    for row in read_jsonl(output / "questions.jsonl"):
        if row["review_id"] in reviewed:
            continue
        print("\n", row["review_id"])
        for message in row["prompt"]:
            print(message["role"], message["content"])
        print("\nA", row["answer_a"], "\nB", row["answer_b"])
        while True:
            raw = input("输入 A分 B分 A/B/Tie/Unclear 依据，或 q 暂停 > ").strip()
            if raw == "q":
                return
            match = re.fullmatch(r"([012]{3})\s+([012]{3})\s+(A|B|Tie|Unclear)\s+(.+)", raw)
            if match:
                break
            print("示例 221 111 A A 明确给出了题目要求的输出。")
        a, b, verdict, reason = match.groups()
        ratings.append({"review_id": row["review_id"], "score_a": a, "score_b": b, "verdict": verdict, "reason": reason})
        write_jsonl(ratings_file, ratings)


def summarize(output: Path) -> None:
    """在裁决齐全后解盲并按对照模型汇总胜负。

    输入
        output 中的 mapping.jsonl 与完整的 ratings.jsonl。
    输出
        写入 summary.json，汇总 PPO 对各对手的胜负平及无法判断数。
    """
    mapping = {row["review_id"]: row for row in read_jsonl(output / "mapping.jsonl")}
    ratings = list(read_jsonl(output / "ratings.jsonl"))
    if {row["review_id"] for row in ratings} != mapping.keys() or len(ratings) != len(mapping):
        raise ValueError("裁决仍有缺失或重复")
    groups = defaultdict(Counter)
    for row in ratings:
        pair = mapping[row["review_id"]]
        models = {"A": pair["model_a"], "B": pair["model_b"]}
        ppo_side = pair["ppo_side"]
        opponent = models["B" if ppo_side == "A" else "A"]
        verdict = row["verdict"]
        outcome = {"Tie": "ties", "Unclear": "unclear"}.get(verdict, "wins" if verdict == ppo_side else "losses")
        groups[opponent][outcome] += 1
    write_json(output / "summary.json", {
        opponent: {"pairs": sum(counts.values()), **{key: counts[key] for key in ("wins", "losses", "ties", "unclear")}}
        for opponent, counts in groups.items()
    })


def main() -> None:
    """根据命令行选择准备、打分或解盲。

    输入
        mode 指定阶段，--output-dir 指向同一复核目录。
    输出
        写入对应阶段的文件，review 模式在终端等待评分。
    """
    parser = argparse.ArgumentParser(description="PostTrainLab 同题 A/B 盲审")
    parser.add_argument("mode", choices=("prepare", "review", "summarize"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generation-file", type=Path)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.generation_file is None:
            parser.error("prepare 需要 --generation-file")
        prepare(args.generation_file, args.output_dir, args.count, args.seed)
    else:
        {"review": review, "summarize": summarize}[args.mode](args.output_dir)


if __name__ == "__main__":
    main()
