"""
将已完成的 v1 实验和 Judge 记录汇总成可复算的表格与总览图。

输入
    outputs/ 下正式 E1–E5 的 JSON、JSONL，v1 偏好测试集与 docs/JUDGE_REVIEW.md。
输出
    outputs/tables/ 下的 CSV、逐条 Judge JSONL 和实验对照图。
"""

import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from posttrainlab.data.sources import PROJECT_DIR, read_jsonl, write_json, write_jsonl, write_text


JUDGE_GROUPS = {
    "Base / 5K": ("base", "v1-e2-clean-5000"),
    "E1 等量": ("v1-e1-cleaned", "v1-e1-uncleaned-matched"),
    "E2 规模": ("v1-e2-clean-2000", "v1-e2-clean-5000"),
    "DPO 对 Base": ("DPO 0.10", "Base"),
    "DPO 对 SFT 5K": ("DPO 0.10", "SFT 5K"),
    "PPO 对 DPO 0.10": ("PPO", "DPO 0.10"),
    "PPO 对 5K SFT": ("PPO", "5K SFT"),
    "PPO 对 Base": ("PPO", "Base"),
    "UltraFeedback 候选分数持平项": ("chosen", "rejected"),
    "Reward Model 误判盲审": ("chosen", "rejected"),
}


def read_json(path: Path) -> dict:
    """读取一份 UTF-8 的实验汇总。

    输入
        path 是训练或评测脚本写出的 JSON 路径。
    输出
        返回已经解析的字典。
    """
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    """将一组列名相同的记录写成 CSV。

    输入
        path 是目标文件，rows 是有序的汇总记录。
    输出
        写入 UTF-8 CSV，第一行是可供程序读取的列名。
    """
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, buffer.getvalue())


def read_judge(path: Path) -> list[dict]:
    """从 Judge 表读取逐条裁决，并恢复每组的 A/B 含义。

    输入
        path 指向含组标题、匿名编号、评分与裁决的阶段复核记录。
    输出
        返回带阶段、组合、分数、裁决依据的可机器读取记录。
    """
    stage = group = ""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            stage = group = line[3:]
        elif line.startswith("### "):
            group = line[4:]
        elif re.match(r"^\| [A-Z]\d\d \|", line):
            identifier, sample, side_a, a_score, b_score, verdict, *notes = line.strip("|").split(" | ")
            first, second = JUDGE_GROUPS[group.removeprefix("复跑 ")]
            side_a = {"左侧": first, "右侧": second}.get(side_a, side_a)
            if side_a not in (first, second) or verdict not in ("A", "B", "Tie", "Unclear"):
                raise ValueError(f"{stage}/{identifier} 的模型映射或裁决无效")
            side_b = second if side_a == first else first
            records.append({
                "stage": stage, "group": group, "review_id": identifier.strip(),
                "sample": sample.strip(chr(96)), "side_a": side_a, "side_b": side_b,
                "score_a": a_score, "score_b": b_score, "verdict": verdict,
                "winner": {"A": side_a, "B": side_b}.get(verdict, verdict),
                "notes": [note.strip() for note in notes],
            })
    return records


def summarize_judge(records: list[dict]) -> list[dict]:
    """逐组计算盲审胜、负、平及无法判断数量。

    输入
        records 是 read_judge 读出的裁决与两侧映射。
    输出
        返回每组第一种模型的胜率，分母含平局和无法判断。
    """
    groups = defaultdict(Counter)
    for row in records:
        groups[row["stage"], row["group"]][row["winner"]] += 1
    output = []
    for (stage, group), counts in groups.items():
        first, second = JUDGE_GROUPS[group.removeprefix("复跑 ")]
        total = sum(counts.values())
        output.append({
            "stage": stage, "group": group, "model": first, "opponent": second, "pairs": total,
            "wins": counts[first], "losses": counts[second], "ties": counts["Tie"],
            "unclear": counts["Unclear"], "win_rate": counts[first] / total,
        })
    return output


def preference_strata(outputs: Path, test_file: Path) -> list[dict]:
    """按上游分数是否持平，重新统计实际保存的偏好排序结果。

    输入
        outputs 是正式产物目录，test_file 是固定测试偏好对。
    输出
        返回每个跑次的全量、严格高分和持平组准确率以及分母。
    """
    strata = {}
    for row in read_jsonl(test_file):
        meta = row["metadata"]
        a, b = meta.get("score_chosen"), meta.get("score_rejected")
        strata[row["id"]] = "unscored_or_inverted" if a is None or b is None or a < b else "tied" if a == b else "strict"

    groups = defaultdict(dict)
    for stage, path, label in (
        ("E3", "reward_evaluation/v1-e3/scores.jsonl", "checkpoint"),
        ("E4", "dpo_evaluation/v1-e4/preference/scores.jsonl", "adapter"),
        ("E5", "ppo_evaluation/v1-e5/comparison/preference_scores.jsonl", "model"),
    ):
        for row in read_jsonl(outputs / path):
            name = Path(row[label]).parent.name if stage != "E5" else row[label]
            group = groups[stage, name]
            if row["id"] in group:
                raise ValueError(f"{stage}/{name} 存在重复偏好对")
            group[row["id"]] = row["margin"] > 0
    result = []
    for (stage, name), ranked in groups.items():
        if ranked.keys() != strata.keys():
            raise ValueError(f"{stage}/{name} 的偏好测试 ID 与清单不一致")
        for partition in ("all", "strict", "tied", "unscored_or_inverted"):
            values = [correct for sample, correct in ranked.items() if partition in ("all", strata[sample])]
            if values:
                result.append({
                    "stage": stage, "model": name, "stratum": partition,
                    "pairs": len(values), "correct": sum(values), "accuracy": sum(values) / len(values),
                })
    return result


def make_figure(path: Path, sft: dict, e3: list[dict], e4: list[dict], e5: dict, judge: list[dict]) -> None:
    """绘制可直接放入项目报告的 E1–E5 诊断总览。

    输入
        path 是 PNG 文件位置，其余参数为各阶段指标和复跑裁决汇总。
    输出
        保存六格图，依次呈现验证损失、成本、RM、Beta、生成和盲审。
    """
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    a, b, c, d, e, f = axes.flat
    e1 = [sft[label]["best_eval_loss"] for label in ("v1-e1-cleaned", "v1-e1-uncleaned-matched")]
    a.scatter(["Cleaned", "Raw matched"], e1, color="#5276a4")
    a.set_ylim(1.38, 1.42)
    a.set_title("E1  SFT validation loss")
    sizes = ["v1-e2-clean-2000", "v1-e2-clean-5000"]
    b.bar(["2K", "5K"], [sft[name]["training_seconds"] for name in sizes], color="#5276a4")
    for i, name in enumerate(sizes):
        seconds = sft[name]["training_seconds"]
        b.text(i, seconds + 8, f'loss {sft[name]["best_eval_loss"]:.4f}', ha="center", fontsize=8)
    b.set_ylim(0, 630)
    b.set(title="E2  SFT size and cost", ylabel="Seconds")
    c.bar(["Cleaned", "Raw", "Matched"], [100 * row["pairwise_accuracy"] for row in e3], color="#648d74")
    c.set(title="E3  RM test accuracy", ylabel="Percent", ylim=(0, 65))
    betas = [str(row["beta"]) for row in e4]
    d.plot(betas, [100 * row["preference_accuracy"] for row in e4], marker="o", color="#5276a4")
    twin = d.twinx()
    twin.plot(betas, [row["policy_to_reference_kl_per_token"] for row in e4], marker="s", color="#ae6b45")
    d.set(title="E4  Beta sweep", ylabel="Accuracy (%)")
    twin.set_ylabel("KL per token", color="#ae6b45")
    order = ["base", "sft", "dpo", "ppo"]
    e.bar(order, [100 * e5[n]["mean_repeated_4gram_ratio"] for n in order], color="#5276a4")
    e.set(title="E5  Generation diagnostics", ylabel="Four-gram repetition (%)")
    twin = e.twinx()
    twin.plot(order, [e5[n]["mean_answer_tokens"] for n in order], marker="s", color="#ae6b45")
    twin.set_ylabel("Mean answer tokens", color="#ae6b45")
    rerun = [row for row in judge if row["group"].startswith("复跑 PPO")]
    names = ["DPO" if "DPO" in row["opponent"] else row["opponent"] for row in rerun]
    base = [0] * len(rerun)
    for key, label, color in (("wins", "PPO wins", "#648d74"), ("losses", "Losses", "#b96858"), ("ties", "Ties", "#a1aab3")):
        values = [row[key] for row in rerun]
        f.barh(names, values, left=base, label=label, color=color)
        base = [x + y for x, y in zip(base, values, strict=True)]
    f.set(title="E5  Judge comparison", xlabel="Prompts")
    f.legend(fontsize=8)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def model_manifest(root: Path) -> list[dict]:
    """按阶段连接正式训练记录、权重路径和评测入口。

    输入
        root 是 outputs 根目录。
    输出
        返回模型条目，保留各跑次的实际训练配置和 Git 来源。
    """
    evaluations = {
        "sft": ["sft_evaluation/v1-e1-e2/answers.jsonl"],
        "reward": ["reward_evaluation/v1-e3/metrics.json"],
        "dpo": ["dpo_evaluation/v1-e4/preference/metrics.json"],
        "ppo": ["ppo_evaluation/v1-e5/comparison/metrics.json", "ppo_evaluation/v1-e5/gsm8k/metrics.json"],
    }
    records = []
    for stage, reports in evaluations.items():
        for path in sorted((root / "models" / stage).glob("v1-*/run.json")):
            run = read_json(path)
            folder = path.parent.relative_to(root)
            records.append({
                "stage": stage, "run": folder.name, "git": run["git"], "config": run["config"],
                "run_file": (folder / "run.json").as_posix(), "metrics": (folder / "metrics.json").as_posix(),
                "adapter": (folder / "adapter").as_posix(),
                "value_head": (folder / "value_head.safetensors").as_posix() if stage == "ppo" else None,
                "evaluations": reports,
            })
    return records


def generation_budgets(root: Path) -> list[dict]:
    """汇总记录了实际结束标记的扩展生成实验。

    输入
        root 是正式产物目录，扩展生成以 generation- 开头保存。
    输出
        返回每个模型的结束比例、平均生成动作和四元组重复率。
    """
    result = []
    folder = root / "ppo_evaluation/v1-e5"
    files = sorted(folder.glob("generation-*/evaluation.json"))
    if not files:
        return result

    from transformers import AutoTokenizer
    from posttrainlab.dpo_eval import summarize_generation

    model_config = read_json(files[0])["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["name_or_path"], revision=model_config["revision"], token=False, trust_remote_code=False,
    )
    for run_file in files:
        settings = read_json(run_file)
        if settings["model"] != model_config:
            raise ValueError(f"{run_file} 的 Base 版本与扩展对照不一致")
        answers_file = run_file.with_name("answers.jsonl")
        summary = {
            ("base" if path == "base" else Path(path).parent.name): stats
            for path, stats in summarize_generation(answers_file, tokenizer).items()
        }
        groups = defaultdict(list)
        for row in read_jsonl(answers_file):
            groups["base"].append(row["base_generation"])
            for answer in row["adapters"]:
                groups[Path(answer["path"]).parent.name].append(answer["generation"])
        for model, traces in groups.items():
            result.append({
                "run": run_file.parent.name, "model": model, "prompts": len(traces),
                "max_new_tokens": settings["max_new_tokens"],
                "mean_generated_tokens": sum(trace["generated_tokens"] for trace in traces) / len(traces),
                "mean_repeated_4gram_ratio": summary[model]["mean_repeated_4gram_ratio"],
                "eos": sum(trace["stop_reason"] == "eos" for trace in traces),
                "length_limit": sum(trace["stop_reason"] == "length" for trace in traces),
            })
    return result


def main() -> None:
    """读取正式跑次，导出对照表及图。

    输入
        --outputs 指定正式产物根目录，--output-dir 可单独指定表格写入位置。
    输出
        写入五份主对照 CSV、偏好分层 CSV、Judge JSONL 和总览图。
    """
    parser = argparse.ArgumentParser(description="汇总 PostTrainLab E1–E5 实验")
    parser.add_argument("--outputs", type=Path, default=PROJECT_DIR / "outputs")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root, dst = args.outputs, args.output_dir or args.outputs / "tables"
    dst.mkdir(parents=True, exist_ok=True)

    # --- 步骤一：固定各实验的来源及版本 ---
    e3_runs = read_json(root / "reward_evaluation/v1-e3/metrics.json")["runs"]
    e4 = read_json(root / "dpo_evaluation/v1-e4/preference/metrics.json")["runs"]
    e5 = read_json(root / "ppo_evaluation/v1-e5/comparison/metrics.json")
    gsm = read_json(root / "ppo_evaluation/v1-e5/gsm8k/metrics.json")["results"]
    judge = read_judge(PROJECT_DIR / "docs/JUDGE_REVIEW.md")
    judge_summary = summarize_judge(judge)

    # --- 步骤二：从原始结果汇总，缺少的指标留空 ---
    write_csv(dst / "model_comparison.csv", [
        {"model": name, **{key: stats[key] for key in ("answers", "mean_answer_tokens", "mean_repeated_4gram_ratio", "mean_rm_score")},
         "preference_accuracy": e5["preference"].get(name, {}).get("preference_accuracy")}
        for name, stats in e5["generation"].items()
    ])
    write_csv(dst / "reward_model_eval.csv", [
        {"run": Path(row["checkpoint"]).parent.name, **{key: row["metrics"][key] for key in ("pairs", "pairwise_accuracy", "eval_loss", "mean_margin")}}
        for row in e3_runs
    ])
    write_csv(dst / "preference_win_rate.csv", judge_summary)
    write_csv(dst / "capability_eval.csv", [{"model": name, **scores} for name, scores in gsm.items()])
    base_rate = gsm["base"]["correct"] / gsm["base"]["questions"]
    write_csv(dst / "alignment_tax.csv", [
        {"model": name, "metric": "gsm8k_accuracy", "model_accuracy": row["correct"] / row["questions"],
         "base_accuracy": base_rate, "difference": row["correct"] / row["questions"] - base_rate}
        for name, row in gsm.items() if name != "base"
    ])
    write_csv(dst / "preference_strata.csv", preference_strata(root, PROJECT_DIR / "data/processed/v1/preference/test.jsonl"))
    write_jsonl(dst / "judge_records.jsonl", judge)
    write_json(dst / "model_manifest.json", {"path_base": str(root), "models": model_manifest(root)})
    budgets = generation_budgets(root)
    if budgets:
        write_csv(dst / "generation_budgets.csv", budgets)

    # --- 步骤三：可视化正式结果，不重新训练或推理 ---
    sft = {path.parent.name: read_json(path) for path in (root / "models/sft").glob("v1-*/metrics.json")}
    make_figure(dst / "experiment_overview.png", sft, [row["metrics"] for row in e3_runs], e4, e5["generation"], judge_summary)
    print(f"实验汇总已写入 {dst}")


if __name__ == "__main__":
    main()
