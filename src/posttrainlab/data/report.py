"""
发布清洗完成的数据版本，生成统计、图表、数据卡和复核队列。
读取清洗后的中间数据 → 联合去重 → 划分训练集、验证集和测试集 → 统计数据质量 → 生成图表和数据卡 → 发布最终数据版本。

输入
    两类数据的中间 JSONL、来源清单及对应 YAML 配置。
输出
    data/processed/v1/ 的最终数据、data/manifests/ 的文件清单、
    docs/ 的数据卡和 outputs/data_quality/ 的质量报告。
"""

import csv
import io
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from filelock import FileLock
from matplotlib.backends.backend_agg import FigureCanvasAgg     # 非交互式绘图后端
from matplotlib.figure import Figure        # 创建图表
from matplotlib.mlab import GaussianKDE     # 核密度曲线

from posttrainlab.data.sources import read_jsonl, write_json, write_jsonl, write_text, write_pretty_json
from posttrainlab.data.split import prompt_text, split_datasets

KINDS = ("sft", "preference")
SPLITS = ("train", "validation", "test")
DATASET_VERSION = "v1"


# ============================================================
# 加载两份中间数据，核对 + 记录
# ============================================================

def read_interim(root: Path, kind: str, config: dict):
    """加载一种数据类型的标准化结果。

    输入
        root 是项目目录，kind 为 sft 或 preference，config 是当前 YAML 解析结果。
    输出
        返回 (datasets, manifest, rejects)。datasets 按官方 train、test 存放记录（中间数据），
        manifest 保存配置和上游来源，rejects 是对应的清洗拒收记录。

    核对规则
        读取时使用与写入相同的文件锁，再核对配置和中间文件条数。
    """
    directory = root / "data" / "interim" / kind    # 中间数据父目录
    with FileLock(str(directory / "prepare.lock")):     # 与前面的数据准备流程使用同一把锁。避免读取到正在被修改的数据文件
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))    # 数据清洗阶段生成的清单
        if manifest["config"] != config:    # 配置发生变化，必须重新生成对应的中间数据
            raise ValueError(f"{kind} 配置已更新，请重新执行数据准备脚本")

        datasets = {}   # 存入 train 和 test 的数据
        rejects = []    # 存入生成中间数据过程中被过滤掉的数据
        for split in ("train", "test"):
            path = directory / f"{split}.jsonl"
            rows = list(read_jsonl(path))
            if len(rows) != manifest["splits"][split]["rows"]:  # 不私自修改一般不会走这个
                raise ValueError(f"{path} 的条数与中间清单不符")
            datasets[split] = rows
            rejects.extend(read_jsonl(directory / f"{split}_rejected.jsonl"))
    return datasets, manifest, rejects


# ============================================================
# 文本报告与图表
# ============================================================

def length_summary(records: list[dict]) -> dict:
    """计算 Prompt、回答与总正文长度的分位数。

    输入
        records 是含 prompt、answer、total 计数的非空记录列表。
    输出
        返回三项长度各自的 p50、p90、p95 和最大值，单位为 token。
    """
    summary = {}
    for name in ("prompt", "answer", "total"):
        values = [record[name] for record in records]
        p50, p90, p95 = np.percentile(values, [50, 90, 95])  # 用分位数观察样本长度的长尾
        summary[name] = {
            "p50": round(float(p50), 1), "p90": round(float(p90), 1),
            "p95": round(float(p95), 1), "max": max(values),
        }
    return summary


def summarize(outputs: dict, manifests: dict, duplicates: list[dict]) -> dict:
    """汇总两种数据的保留情况、长度和任务分布。

    输入
        outputs 是最终划分，manifests 保存清洗前的条数和长度，
        duplicates 记录去重阶段移除的样本。
    输出
        返回各类数据的原始与保留条数、各集合大小、过滤原因、
        长度分位数以及任务、语言和来源分布。
    """
    summary = {}
    for kind in KINDS:
        upstream = manifests[kind]["splits"]
        rows = [row for split in SPLITS for row in outputs[kind][split]]        # 所有清洗后保留的所有数据
        raw_count = sum(stats["raw_rows"] for stats in upstream.values())       # 下载的总数据条数
        reasons = Counter()     # 统计所有数据筛选掉的原因和对应条数
        # 统计中间数据清洗阶段的过滤原因
        for stats in upstream.values():
            reasons.update(stats["reasons"])
        # 将去重阶段删除的记录加入统计
        reasons.update(item["reason"] for item in duplicates if item["kind"] == kind)
        # 汇总核心指标
        summary[kind] = {
            "raw": raw_count,           # 原始数据总数
            "schema_valid": sum(stats["schema_valid_rows"] for stats in upstream.values()),     # 格式校验通过的记录数
            "kept": len(rows),          # 最终保留的数据数
            "retention": len(rows) / raw_count,     # 最终保留率
            "splits": {split: len(outputs[kind][split]) for split in SPLITS},       # 三个集合的数量
            "reasons": dict(reasons),       # 所有数据筛选掉的原因和对应条数
            "categories": dict(Counter(row["metadata"]["task_category"] for row in rows)),  # 统计任务类别
            "languages": dict(Counter(row.get("language", row["metadata"].get("language")) for row in rows)),   # 统计语言
            "prompts_with_non_latin_letters": sum(
                any(char.isalpha() and "LATIN" not in unicodedata.name(char, "") for char in prompt_text(row))
                for row in rows
            ),
            "sources": dict(Counter(row["source"] for row in rows)),    # 统计数据来源（来自哪个数据集）
            "before_lengths": length_summary([values for stats in upstream.values() for values in stats["before_tokens"]]),  # 统计格式校验后但还未长度筛选时的长度分布
            "after_lengths": length_summary([row["metadata"]["tokens"] for row in rows]),   # 统计最终清洗后数据数据长度分布
            "content_within_512": sum(row["metadata"]["tokens"]["total"] <= 512 for row in rows),       # 统计 512 Token 以内的样本数
        }
    return summary


def write_plots(directory: Path, outputs: dict, manifests: dict, summary: dict) -> None:
    """用相同的分箱和核密度曲线对照格式校验通过与最终保留样本的长度，并绘制任务类别分布。

    输入
        directory 是已创建的报告目录，outputs 和 manifests 提供两阶段的长度，
        summary 提供最终任务类别计数。
    输出
        返回 None。写入 length_distribution.png 与 category_distribution.png。
    """
    # Agg 可以在 Windows 终端或远程服务器直接出图。
    lengths = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(lengths)    # 不弹出图形窗口的情况下生成图片
    categories = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(categories)
    for index, kind in enumerate(KINDS, start=1):
        axis = lengths.add_subplot(1, 2, index)
        before = [values["total"] for stats in manifests[kind]["splits"].values() for values in stats["before_tokens"]]
        after = [row["metadata"]["tokens"]["total"] for split in SPLITS for row in outputs[kind][split]]
        upper = max(before)
        bins = [upper * step / 30 for step in range(31)]  # 直方图的分箱边界，31 个边界将长度划成 30 个区间
        bin_width = bins[1] - bins[0]
        grid = np.linspace(bins[0], bins[-1], 300)      # 构造 KDE 绘图用的 x 坐标
        for token_lengths, label, color, alpha, linestyle, zorder in (
            (before, "Schema valid", "tab:blue", 0.45, "--", 3),
            (after, "Final", "tab:orange", 0.60, "-", 2),
        ):
            axis.hist(token_lengths, bins=bins, color=color, alpha=alpha, label=label)      # alpha 控制透明度，label 控制图例内容
            # 高斯核密度估计需要至少两个不同的长度。
            if token_lengths and min(token_lengths) < max(token_lengths):
                density = GaussianKDE(token_lengths)(grid)      # 计算高斯核密度
                # 概率密度乘以样本数和分箱宽度，换算为可与柱高比较的条数（直方图的频率和 KDE 的概率密度 量纲不同）。
                estimated_rows = density * len(token_lengths) * bin_width
                axis.plot(grid, estimated_rows, color=color, linewidth=2, linestyle=linestyle, zorder=zorder)   # zorder 控制绘制层级，数值大者在上层
        axis.set(title=kind, xlabel="Content tokens", ylabel="Rows")
        axis.legend()

        bar = categories.add_subplot(1, 2, index)
        values = sorted(summary[kind]["categories"].items(), key=lambda item: item[1])
        bar.barh([item[0] for item in values], [item[1] for item in values])    # barh() 表示绘制水平条形图
        bar.set(title=kind, xlabel="Rows")
    lengths.savefig(directory / "length_distribution.png", dpi=160)
    categories.savefig(directory / "category_distribution.png", dpi=160)


def write_reports(directory: Path, version: str, outputs: dict, manifests: dict, duplicates: list[dict]) -> dict:
    """保存数据质量统计、重复匹配结果和人工复核样本。

    输入
        directory 是报告位置，version 是数据版本。
        outputs 是最终样本，manifests 是清洗统计，duplicates 是去重记录。
    输出
        返回用于报告的统计字典，写入 Markdown、CSV、JSON、PNG，
        并从每类训练集中抽取最多 120 条供复核。
    """
    summary = summarize(outputs, manifests, duplicates)
    # outputs/data_quality/DATA_QUALITY_REPORT.md
    lines = [
        "# 数据质量报告", "", f"数据版本：`{version}`。", "",
        "| 数据 | 原始条数 | 格式有效 | Train | Validation | Test | 最终保留率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind in KINDS:
        result = summary[kind]
        counts = result["splits"]
        lines.append(
            f"| {kind} | {result['raw']} | {result['schema_valid']} | {counts['train']} | "
            f"{counts['validation']} | {counts['test']} | {result['retention']:.1%} |"      # :.1%：将小数转换成百分比，并保留一位小数
        )

        # outputs/data_quality/sft_before_after.csv
        # outputs/data_quality/preference_before_after.csv
        # StringIO 可以在内存中创建一个类似文件的文本缓冲区
        csv_text = io.StringIO(newline="")  # 先在内存组成 CSV，再统一写到文件
        writer = csv.writer(csv_text)       # 创建 CSV 写入器
        writer.writerow(["metric", "value"])    # 写入表头
        writer.writerows((name, result[name]) for name in ("raw", "schema_valid", "kept"))  # 写入核心统计指标
        writer.writerows(counts.items())        # 写入数据集拆分数量
        writer.writerows((f"removed_{reason}", count) for reason, count in sorted(result["reasons"].items()))   # 写入所有过滤原因及数量
        for stage in ("before", "after"):       # 写入格式校验后（还未长度筛选） 去重前后 的长度分布
            for part, distribution in result[f"{stage}_lengths"].items():
                writer.writerows((f"{stage}_{part}_tokens_{stat}", value) for stat, value in distribution.items())
        writer.writerow(["content_within_512", result["content_within_512"]])   # 写入最终保留下来的数据中 512 Token 以内的样本数量
        write_text(directory / f"{kind}_before_after.csv", csv_text.getvalue())

    # 继续生成 outputs/data_quality/DATA_QUALITY_REPORT.md
    lines += [
        "", "## 正文 Token 长度", "", "注：SFT 的回答长度包含所有 Assistant 回合，偏好数据的回答指好回答和坏回答中较长的那一个", "",
        "| 数据 | 统计阶段 | Prompt P50 | 回答 P50 | 总长 P50 | 总长 P95 | 总长最大值 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind in KINDS:
        for phase, label in (("before", "格式有效"), ("after", "最终保留")):
            stats = summary[kind][f"{phase}_lengths"]
            lines.append(
                f"| {kind} | {label} | {stats['prompt']['p50']} | {stats['answer']['p50']} | "
                f"{stats['total']['p50']} | {stats['total']['p95']} | {stats['total']['max']} |"
            )
    lines += [
        "", "## 过滤原因", "",
    ]
    for kind in KINDS:
        reasons = summary[kind]["reasons"]
        detail = "、".join(f"{key} {value} 条" for key, value in sorted(reasons.items()))
        lines.append(f"- {kind}：{detail or '本次没有过滤记录'}。")
    lines += [
        "", "## 清洗与划分", "",
        "- 首条 user 消息作为分组键，近似比较覆盖共享首部或尾部的候选。",
        "- v1 在全局去除精确和近似重复。" if version == "v1" else
        "- v2 在全局去除精确重复，训练记录仅与测试集做近似去重，测试集自身沿用 v1 规则。",
        "- 只对正文计算 Qwen token 长度。SFT 的回答长度包含所有 Assistant 回合，偏好数据以较长的回答计算总长。",
        "- 任务类型采用关键词粗分类。样本来源和标签生成方式见数据卡。",
        "", "## 语言与文字", "",
        "语言列来自数据源标注，非拉丁字母按首条用户消息的 Unicode 字符统计，可用于发现译文、例子或代码中的不同文字。",
        "",
        "| 数据 | 语言标注 | Prompt 含非拉丁字母 |",
        "| --- | --- | ---: |",
    ]
    for kind in KINDS:
        result = summary[kind]
        labels = "，".join(f"{name} {count}" for name, count in result["languages"].items())
        lines.append(f"| {kind} | {labels} | {result['prompts_with_non_latin_letters']} |")
    lines += [
        "", "## 复核材料", "",
        "- `rejected_samples.jsonl` 记录所有过滤规则和原始行号，`duplicate_report.json` 记录精确和模糊匹配项。",
        "- `review_samples.jsonl` 为复核队列，是从每个数据集的训练集中随机抽出的 120 条样本。"
        "为便于人工核查，另生成一份内容一致但格式方便阅读的`review_samples.json`，从指令清晰度、回答相关性、事实正确性、完整性与偏好合理性逐条检查。",
    ]

    write_text(directory / "DATA_QUALITY_REPORT.md", "\n".join(lines) + "\n")
    write_json(directory / "summary.json", summary)
    write_json(directory / "duplicate_report.json", {
        "exact": sum(row["reason"] == "exact_prompt_duplicate" for row in duplicates),
        "near": sum(row["reason"] == "near_prompt_duplicate" for row in duplicates),
        "matches": duplicates,
    })

    review = []
    for kind in KINDS:
        pool = outputs[kind]["train"]
        for row in random.Random(42).sample(pool, min(120, len(pool))):  # 固定抽样种子，便于复核同一批样本
            review.append({"kind": kind, "review": None, "sample": row})
    write_jsonl(directory / "review_samples.jsonl", review)
    write_pretty_json(directory / "review_samples.json", review)    # 另美化一下格式方便人工核查
    write_plots(directory, outputs, manifests, summary)
    return summary      # 也可以返回 None


def write_data_card(path: Path, version: str, manifests: dict) -> None:
    """记录当前数据版本的来源、许可证和处理规则。

    输入
        path 是数据卡路径，version 是版本号，manifests 保存两个数据源的来源信息。
    输出
        返回 None。写入 Markdown 数据卡，附上固定提交和配置中指定的官方分片。
        docs/DATA_CARD.md
    """
    lines = ["# PostTrainLab 数据卡", "", f"数据版本：`{version}`。", "",
             "| 用途 | 数据源 | 固定版本 | 许可证 |", "| --- | --- | --- | --- |"]
    for kind in KINDS:
        source = manifests[kind]["splits"]["train"]["provenance"]
        lines.append(
            f"| {kind} | [{source['dataset_id']}]({source['url']}) | `{source['revision']}` | {source['license']} |"
        )
    lines += [
        "", "- UltraChat 提供模型生成的英文多轮对话，按 `messages` 保留训练序列。",
        "- UltraFeedback 的偏好标签来自模型评分。每条记录拆为共同 Prompt、chosen 与 rejected。",
        "- 用流式缓冲抽取工程子集，原始文件的提交、上游拆分、条数和本地路径见数据清单。",
        "- 验证集取自官方训练拆分，测试集来自独立的官方测试拆分。共用 Prompt 索引用于去除抽样子集之间的重叠。",
        "- 长度阈值用于正文 token 筛选。正式训练应用 Chat Template 后再检查实际输入长度。",
    ]
    for kind in KINDS:
        upstream_file = manifests[kind]["splits"]["train"]["provenance"].get("upstream_file")
        if upstream_file:
            lines.append(f"- {kind} 训练子集固定从官方分片 `{upstream_file}` 抽取。")
    write_text(path, "\n".join(lines) + "\n")


# ============================================================
# 生成稳定版本，最后发布清单
# ============================================================

def build_dataset_version(root: Path, configs: dict, version: str = DATASET_VERSION) -> dict:
    """从中间数据生成指定版本的训练、验证和测试集。

    输入
        root 是项目目录，configs 同时包含 sft 和 preference 配置。
        version 指定版本和近似去重规则。
    输出
        返回数据清单，包含版本、分区文件相对路径、条数和上游来源。
        且在目录中写入最终 JSONL、所有过滤掉的样本、质量报告及数据卡。

    发布顺序
        先读取中间数据，联合去重并划分，再保存各集合和报告。
        最后写入清单，使训练入口可以按同一份清单定位文件。
    """
    report_dir = root / "outputs" / "data_quality"
    if version != DATASET_VERSION:
        report_dir /= version
    report_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(report_dir / "build.lock")):
        inputs = {}         # 中间数据
        manifests = {}      # 数据清洗阶段生成的清单
        rejects = []        # 生成中间数据时被过滤掉的数据
        for kind in KINDS:
            inputs[kind], manifests[kind], filtered = read_interim(root, kind, configs[kind])
            rejects.extend(filtered)
        # 两类数据联合去重；测试题保留，验证集由训练集划出。
        outputs, duplicates = split_datasets(inputs, configs, version)
        data_dir = root / "data" / "processed" / version
        result = {"version": version, "datasets": {}}
        for kind in KINDS:
            splits = {}
            for split in SPLITS:
                # 保存最终划分后的数据集 data/processed/v1
                rows = outputs[kind][split]
                path = data_dir / kind / f"{split}.jsonl"
                write_jsonl(path, rows)

                splits[split] = {
                    "file": path.relative_to(root).as_posix(), "rows": len(rows),
                }
            result["datasets"][kind] = {
                "splits": splits, "config": configs[kind],
                "raw_sources": {split: stats["provenance"] for split, stats in manifests[kind]["splits"].items()},
            }

        # 保存两个数据集所有拒收记录和重复记录
        write_jsonl(report_dir / "rejected_samples.jsonl", rejects + duplicates)
        # 生成质量报告和数据卡
        write_reports(report_dir, version, outputs, manifests, duplicates)
        card = root / "docs" / "DATA_CARD.md" if version == DATASET_VERSION else report_dir / "DATA_CARD.md"
        write_data_card(card, version, manifests)
        # 最后生成数据集清单
        write_json(root / "data" / "manifests" / f"dataset_{version}.json", result)
        return result
