"""
从磁盘重载 Reward Model，在同一测试划分上比较偏好打分。

输入
    RM YAML 配置、一个或多个检查点、测试数据清单、批量大小和输出目录。
输出
    scores.jsonl、errors.jsonl、metrics.json 和 reward_diagnostics.png。
    分别保存逐对分数、低分差误判、汇总指标和诊断图。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无图形界面的训练机也能保存评测图。

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset

from posttrainlab.data.sources import PROJECT_DIR, read_jsonl, write_json, write_jsonl
from posttrainlab.reward import bradley_terry_loss, load_reward_model, pair_scores
from posttrainlab.reward_data import collate_reward_pairs, load_reward_dataset


# ============================================================
# 批量打分：一对回答 → 两个标量 → Bradley–Terry 损失
# ============================================================

@torch.inference_mode()
def score_pairs(model, tokenizer, dataset: Dataset, device: str, batch_size: int) -> list[dict]:
    """为测试集里的 chosen/rejected 逐对打分。

    输入
        model 是已加载的 RM，tokenizer 与训练时一致。
        dataset 包含编码后的偏好对及样本 ID，device 和 batch_size 控制打分批次。
    输出
        返回与数据集顺序相同的分数记录，含保留的回答 token 数、分差和判定。
    """
    # 步骤一：切到评测模式，沿用测试集顺序组织偏好对。
    model.eval()  # 关闭 Dropout，使同一个评分模型的输出可直接比较。
    records = []
    for start in range(0, len(dataset), batch_size):
        rows = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]

        # 步骤二：对本批两侧回答补齐，一次前向传播输出所有标量分数。
        batch = collate_reward_pairs(rows, tokenizer)  # 顺序为本批全部 chosen，再接全部 rejected。
        batch.pop("labels")  # 测试时只取模型的标量分数，配对损失由项目函数计算。
        inputs = {key: tensor.to(device) for key, tensor in batch.items()}
        scores = pair_scores(model(**inputs).logits).float()  # [偏好对数, 2]，chosen 在第 0 列。
        if not torch.isfinite(scores).all().item():
            raise ValueError(f"测试样本从 {rows[0]['id']} 开始的批次含非有限奖励分数")


        # 步骤三：将分数按样本配回，保留 ID 和对照所需的长度、损失及排序结果。
        losses = bradley_terry_loss(scores)  # 返回逐对损失，之后按整个测试集汇总。
        for row, (chosen, rejected), loss in zip(rows, scores.tolist(), losses.tolist(), strict=True):
            margin = chosen - rejected
            records.append({
                "id": row["id"],
                "task_category": row["task_category"],
                "prompt_tokens": row["prompt_tokens"],
                "chosen_tokens": row["chosen_tokens"],
                "rejected_tokens": row["rejected_tokens"],
                "chosen_score": chosen,
                "rejected_score": rejected,
                "margin": margin,
                "loss": loss,
                "correct": margin > 0,  # 同分也属于未将 chosen 排在前面的样本。
            })
    return records


# ============================================================
# 指标与图：正确率、分差、分数分布与回答长度
# ============================================================

def margin_summary(values: np.ndarray) -> dict:
    """计算一组样本的成对正确率和平均分差。

    输入
        values 是 chosen 分数减去 rejected 分数的一维数组，可以为空。
    输出
        返回样本数、成对正确率和平均分差，空组的两项统计为 None。
    """
    # 步骤一：空分组保留样本数 0，便于区分缺少样本和准确率为 0 的情况。
    if not values.size:
        return {"pairs": 0, "pairwise_accuracy": None, "mean_margin": None}
    # 步骤二：分差为正表示 chosen 得分更高，计入成对准确率。
    return {
        "pairs": int(values.size),
        "pairwise_accuracy": float(np.mean(values > 0)),
        "mean_margin": float(values.mean()),
    }


def summarize_scores(records: list[dict]) -> dict:
    """从完整的测试集分数计算全局指标、分位数和长度偏差。

    输入
        records 是一个模型在同一测试集上的逐对分数记录。
    输出
        返回 Bradley–Terry Loss、Pairwise Accuracy、Reward Margin、各类分布和分组统计。
    """
    # 步骤一：按同一记录顺序取分差与两侧有效回答长度，便于逐对比较。
    margins = np.asarray([row["margin"] for row in records])
    chosen_lengths = np.asarray([row["chosen_tokens"] for row in records])
    rejected_lengths = np.asarray([row["rejected_tokens"] for row in records])
    length_gap = chosen_lengths - rejected_lengths  # 正数表示模型实际看到的 chosen 回答更长。
    unequal = length_gap != 0  # 同长对保留在总评测，只从长回答获胜率的分母移除。
    correlation = None
    if margins.std() > 0 and length_gap.std() > 0:
        correlation = float(np.corrcoef(margins, length_gap)[0, 1])

    # 步骤二：分别汇总 chosen、rejected 与分差，观察典型范围和离散程度。
    distributions = {}
    for key, values in (
        ("chosen", [row["chosen_score"] for row in records]),
        ("rejected", [row["rejected_score"] for row in records]),
        ("margin", margins),
    ):
        p05, p50, p95 = np.percentile(values, [5, 50, 95])  # P50 为中位数，两端呈现主体范围。
        distributions[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "p05": float(p05),
            "p50": float(p50),
            "p95": float(p95),
        }

    # 步骤三：用同一排序标准按任务类别和回答长度关系汇总。
    categories = np.asarray([row["task_category"] for row in records])
    return {
        **margin_summary(margins),
        "eval_loss": float(np.mean([row["loss"] for row in records])),
        "ties": int(np.count_nonzero(margins == 0)),
        "distributions": distributions,
        "by_task_category": {category: margin_summary(margins[categories == category])
                             for category in sorted(set(categories.tolist()))},
        "length_bias": {
            "margin_length_gap_correlation": correlation,
            "unequal_length_pairs": int(unequal.sum()),
            # 分差和长度差同号表示更长的回答得分更高。
            "longer_answer_win_rate": float(np.mean(margins[unequal] * length_gap[unequal] > 0))
            if unequal.any() else None,
            "chosen_longer": margin_summary(margins[length_gap > 0]),
            "chosen_shorter": margin_summary(margins[length_gap < 0]),
            "same_length": margin_summary(margins[length_gap == 0]),
        },
    }


def plot_reward_diagnostics(path: Path, runs: list[tuple[str, list[dict]]]) -> None:
    """绘制每个检查点的分数分布、分差和分数随回答长度的变化。

    输入
        path 是 PNG 路径，runs 按评测顺序给出检查点名称及逐对分数记录。
    输出
        返回 None。图中每个检查点占一行，三列使用相同的指标定义。
    """
    # 步骤一：每个模型占一行，单模型时也保持 axes 为二维数组。
    figure, axes = plt.subplots(len(runs), 3, figsize=(13, 3.1 * len(runs)), squeeze=False, layout="constrained")
    for row_axes, (name, records) in zip(axes, runs, strict=True):
        # 步骤二：左图分别统计两侧的原始分数，观察两类分布的重叠程度。
        score_ax, margin_ax, length_ax = row_axes
        chosen = [row["chosen_score"] for row in records]
        rejected = [row["rejected_score"] for row in records]
        bins = np.histogram_bin_edges(chosen + rejected, bins="auto")  # 同一行的两组分数使用相同边界。
        score_ax.hist(chosen, bins=bins, alpha=0.65, label="Chosen")
        score_ax.hist(rejected, bins=bins, alpha=0.65, label="Rejected")
        score_ax.set(title=name, xlabel="Reward score", ylabel="Answers")
        score_ax.legend()

        # 步骤三：中图只看同一偏好对的分差，负值表示 rejected 得分更高。
        margin_ax.hist([row["margin"] for row in records], bins="auto", color="tab:blue")
        margin_ax.axvline(0, color="tab:red", linestyle="--", linewidth=1)  # 0 是配对排序的判定边界。
        margin_ax.set(xlabel="Chosen reward - rejected reward", ylabel="Pairs")

        # 步骤四：右图按截断后实际保留的回答长度画散点。
        length_ax.scatter([row["chosen_tokens"] for row in records], chosen, s=8, alpha=0.35, label="Chosen")
        length_ax.scatter([row["rejected_tokens"] for row in records], rejected, s=8, alpha=0.35, label="Rejected")
        length_ax.set(xlabel="Retained response tokens", ylabel="Reward score")
        length_ax.legend()

    figure.savefig(path, dpi=150)
    plt.close(figure)


# ============================================================
# 独立评测：固定测试数据 → 逐个重载 → 保存结果
# ============================================================

def evaluate_reward(
    config: dict, checkpoints: list[Path], output_dir: Path, device: str, batch_size: int, eval_samples: int | None = None,
) -> dict:
    """用训练目录外的独立入口评测一份或多份 RM 检查点。

    输入
        config 是 RM YAML，checkpoints 是含 adapter_config.json 的模型目录。
        output_dir、device 和 batch_size 指定写入位置与运行条件。
        eval_samples 可限制用于短跑检查的偏好对数，None 使用完整测试集。
    输出
        返回与 metrics.json 一致的评测报告，逐对分数、案例和图保存在同一输出目录。
    """
    # 步骤一：只读数据清单的 preference/test，用原样本 ID 建立误判追溯索引。
    manifest_path = PROJECT_DIR / config["data"]["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test = manifest["datasets"]["preference"]["splits"]["test"]
    test_path = PROJECT_DIR / test["file"]
    test_rows = {row["id"]: row for row in read_jsonl(test_path)}

    all_scores = []
    errors = []
    plot_runs = []
    results = []

    # 步骤二：逐个从磁盘重载检查点，并以首个检查点的编码作为比较基准。
    reference_encoding = None
    for checkpoint in checkpoints:
        model, tokenizer = load_reward_model(config, checkpoint, device)    # 评估模式
        data = config["data"]
        dataset, test_stats = load_reward_dataset(
            test_path, tokenizer, data["max_length"], eval_samples,
            prompt_truncation=data.get("prompt_truncation", "tail"),
        )
        encoding = dataset.to_dict()  # 核对样本顺序、两侧 token 和截断长度均一致。
        if reference_encoding is None:
            reference_encoding = encoding
        elif encoding != reference_encoding:
            raise ValueError(f"{checkpoint} 的测试编码与第一个检查点不一致")

        # 步骤三：保存每个模型对同一批样本的分数，并计算可横向比较的指标。
        records = score_pairs(model, tokenizer, dataset, device, batch_size)
        metrics = summarize_scores(records)
        groups = {"truncated": [], "untruncated": []}
        for pair, row in zip(dataset, records, strict=True):
            flags = {f"{name}_truncated": pair[f"{name}_truncated"] for name in ("prompt", "chosen", "rejected")}
            row.update(flags)
            group = "truncated" if any(flags.values()) else "untruncated"
            groups[group].append(row)
        metrics["by_truncation"] = {
            group: {"pairs": len(rows), "pairwise_accuracy": sum(row["correct"] for row in rows) / len(rows)}
            for group, rows in groups.items() if rows
        }
        label = checkpoint.parent.name if checkpoint.name == "adapter" else f"{checkpoint.parent.name}/{checkpoint.name}"
        checkpoint_path = checkpoint.as_posix()
        plot_runs.append((label, records))
        results.append({"checkpoint": checkpoint_path, "metrics": metrics})
        all_scores.extend({"checkpoint": checkpoint_path, **row} for row in records)

        # 步骤四：优先保留分差最小的 10 条误判，从原测试文件取回对应文本。
        mistakes = sorted((row for row in records if not row["correct"]), key=lambda row: row["margin"])
        for row in mistakes[:10]:
            case = test_rows[row["id"]]
            errors.append({
                "checkpoint": checkpoint_path,
                **row,
                "prompt": case["prompt"],
                "chosen": case["chosen"],
                "rejected": case["rejected"],
            })
        print(f"{label} 已评测 {len(records)} 对，正确率 {metrics['pairwise_accuracy']:.2%}", flush=True)
        del model, tokenizer  # 逐个释放评分模型，避免在一张显卡上同时保留两个模型。

    # 步骤五：写入测试来源、指标、逐对分数、误判案例及图表。
    report = {
        "data_version": manifest["version"],
        "test_file": test["file"],
        "test_stats": test_stats,
        "model": config["model"],
        "max_length": config["data"]["max_length"],
        "device": device,
        "batch_size": batch_size,
        "eval_samples": eval_samples,
        "error_cases_per_checkpoint": 10,
        "runs": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "scores.jsonl", all_scores)
    write_jsonl(output_dir / "errors.jsonl", errors)
    write_json(output_dir / "metrics.json", report)
    plot_reward_diagnostics(output_dir / "reward_diagnostics.png", plot_runs)
    print(f"Reward Model 评测已保存至 {output_dir}", flush=True)
    return report
