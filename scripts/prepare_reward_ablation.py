"""
从同一份 UltraFeedback 训练缓存构造 E3 清洗前后对照数据。

输入
    v1 数据清单、原始偏好训练缓存、清洗后的训练集和固定的验证集、测试集。
输出
    uncleaned.jsonl 和 cleaned.jsonl 保存两组偏好对，data.json 记录来源与排除计数。

运行方式
    python scripts/prepare_reward_ablation.py --samples 1000 --output-dir outputs/reward_ablation/v1-protocol
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from random import Random

from posttrainlab.data.prepare import task_category
from posttrainlab.data.schema import Message, validate_dialogue
from posttrainlab.data.sources import PROJECT_DIR, read_jsonl, write_json, write_jsonl
from posttrainlab.data.split import PromptIndex, prompt_text


def format_raw_pair(row: dict, raw: dict, number: int) -> dict:
    """把 UltraFeedback 的两条对话拆成同一上文和两个回答。

    输入
        row 是原始偏好记录，raw 保存上游数据集和拆分名，number 是缓存中的行号。
    输出
        返回项目偏好格式的字典。保留原文，格式错误时抛出异常。
    """
    # --- 步骤一 拆出两条回答和共同上文 ---
    chosen = row["chosen"]  # 上游原始字段包含整段对话，最后一条消息才是被选中的回答
    rejected = row["rejected"]
    if not chosen or not rejected or chosen[-1]["role"] != "assistant" or rejected[-1]["role"] != "assistant":
        raise ValueError("invalid_preference_answer")

    prompt = chosen[:-1]
    if prompt != rejected[:-1]:
        raise ValueError("preference_prompt_mismatch")  # 两个得分必须对应同一份 Prompt

    # --- 步骤二 检查对话是否可以成对编码 ---
    # model_construct 直接建立 Message 对象，让角色检查复用同一规则，同时保留正文的原始写法。
    messages = [Message.model_construct(**message) for message in prompt]
    validate_dialogue(messages, "user")  # 共同上文停在 user，下一条消息由各自的 assistant 回答补上
    for message in [*prompt, chosen[-1], rejected[-1]]:
        message["content"].encode("utf-8")  # 确认原文能写入 JSONL，保持消息内容

    # --- 步骤三 转成项目的偏好对字段并保留来源 ---
    pair = {
        "id": f"{raw['dataset_id']}:{raw['split']}:{number}",  # 与 v1 清洗结果使用同一来源行号
        "source": raw["dataset_id"],
        "prompt": prompt,
        "chosen": chosen[-1:],  # 保持 v1 格式，回答是只含一条 assistant 消息的列表
        "rejected": rejected[-1:],
        "metadata": {
            "source_split": raw["split"],
            "source_row": number,
            "source_prompt_id": row.get("prompt_id"),
            "language": "en",
            "preference_source": "model_judgment",
            "score_chosen": row.get("score_chosen"),
            "score_rejected": row.get("score_rejected"),
        },
    }
    pair["metadata"]["task_category"] = task_category(prompt_text(pair))  # 记录任务类型，供评测归纳误判
    return pair


def prepare_reward_ablation(manifest_path: Path, samples: int | None, output_dir: Path) -> None:
    """从原始训练池抽取偏好对，并取同一批样本的 v1 清洗结果。

    输入
        manifest_path 指向数据清单，samples 限定抽样条数。省略时使用整个合格训练池。
        output_dir 接收两组 JSONL 和计数记录。
    输出
        返回 None。已存在的目录中，同名产物会更新。
    """
    # --- 步骤一 读取数据清单，给固定评测题建立索引 ---
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    preference = manifest["datasets"]["preference"]
    config = preference["config"]  # 用生成这份数据清单时固定的抽样种子和去重阈值
    raw = preference["raw_sources"]["train"]  # 清洗前组从与 v1 同源的 Hugging Face 缓存读取
    splits = preference["splits"]
    held_out = PromptIndex(config["near_duplicate_threshold"])  # 按首条 user 消息识别精确和近似重复
    held_out_ids = set()
    for split in ("validation", "test"):
        for row in read_jsonl(PROJECT_DIR / splits[split]["file"]):
            held_out.add(prompt_text(row), row["id"])  # 索引只接收评测问题，训练组内部重复继续保留
            held_out_ids.add(row["id"])  # 补查同一原始行，避免清洗前后文字写法差异影响判断

    # --- 步骤二 读原始偏好对，排除格式问题与评测重叠 ---
    uncleaned = []
    invalid_format = evaluation_overlap = 0
    for number, row in enumerate(read_jsonl(PROJECT_DIR / raw["file"]), start=1):  # 与 v1 的来源行号一致，从 1 开始
        try:
            pair = format_raw_pair(row, raw, number)  # 保留正文、长回答和内容相同的偏好对
        except (AttributeError, KeyError, TypeError, ValueError):
            invalid_format += 1
            continue
        # 同一条原始记录或相似问题都属于评测重叠，用 continue 跳过本条。
        if pair["id"] in held_out_ids or held_out.find(prompt_text(pair)):
            evaluation_overlap += 1
            continue
        uncleaned.append(pair)

    # --- 步骤三 固定同源样本，按 ID 构造清洗后组 ---
    eligible = len(uncleaned)
    seed = config["seed"]
    if samples is not None:
        uncleaned = Random(seed).sample(uncleaned, samples)  # 不放回抽样，固定同一次数据质量对照的起点
    selected_ids = {row["id"] for row in uncleaned}  # 集合用于快速判断清洗后样本是否来自同一次抽样
    # 从已完成清洗和数据划分的 v1 训练集中取交集，沿用清洗后的文本与标签。
    cleaned = [
        row for row in read_jsonl(PROJECT_DIR / splits["train"]["file"])
        if row["id"] in selected_ids
    ]
    if not cleaned:
        raise ValueError("E3 原始实验子集没有对应的 v1 清洗后训练样本")

    # --- 步骤四 写入两组偏好对与复现记录 ---
    output_dir.mkdir(parents=True, exist_ok=True)  # 建立父目录，并允许更新同一目录中的三份产物
    write_jsonl(output_dir / "uncleaned.jsonl", uncleaned)
    write_jsonl(output_dir / "cleaned.jsonl", cleaned)
    write_json(output_dir / "data.json", {
        "data_version": manifest["version"],
        "source": raw,
        "raw_rows": raw["rows"],
        "eligible_rows": eligible,  # 通过格式和评测重叠检查的训练池大小，尚未抽样
        "uncleaned_rows": len(uncleaned),
        "cleaned_rows": len(cleaned),
        "seed": seed,
        "near_duplicate_threshold": config["near_duplicate_threshold"],
        "invalid_format": invalid_format,
        "evaluation_overlap": evaluation_overlap,
        "excluded_from_cleaned": len(uncleaned) - len(cleaned),  # 抽中但未出现在 v1 清洗后训练集的记录数
        "cleaned": splits["train"],
        "held_out": {split: splits[split] for split in ("validation", "test")},
    })
    print(f"E3 清洗前 {len(uncleaned)} 对，清洗后 {len(cleaned)} 对，已写入 {output_dir}", flush=True)


def main() -> None:
    """解析数据清单、原始子集大小和输出目录，运行 E3 数据准备。

    输入
        --manifest 指向数据清单，--samples 限定清洗前抽样数量，--output-dir 指定保存位置。
    输出
        返回 None，生成 E3 两组训练数据和计数记录。
    """
    # --- 步骤一 读取命令行参数 ---
    parser = argparse.ArgumentParser(description="准备 Reward Model 清洗前后对照数据")
    parser.add_argument("--manifest", type=Path, default=PROJECT_DIR / "data/manifests/dataset_v1.json")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    # --- 步骤二 确定产物位置并运行准备流程 ---
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")  # 使用 UTC 与微秒，方便区分默认产物目录
    output_dir = args.output_dir or PROJECT_DIR / "outputs/reward_ablation" / stamp
    prepare_reward_ablation(args.manifest, args.samples, output_dir)


if __name__ == "__main__":
    main()
