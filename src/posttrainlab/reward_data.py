"""
把偏好 JSONL 编码为 Reward Model 的成对输入。

输入
    统一的 prompt、chosen、rejected 数据，Qwen2.5 Tokenizer 和序列长度上限。
输出
    含两侧 token、样本标识和有效长度的 Dataset，以及右侧补位后的成对张量。
"""

from pathlib import Path
from random import Random

import torch
from datasets import Dataset

from posttrainlab.data.sources import read_jsonl
from posttrainlab.sft_data import TURN_END, fit_prompt


# ============================================================
# 共同 Prompt → 两个回答 → 等预算截断
# ============================================================

def encode_reward_pair(row: dict, tokenizer, max_length: int, prompt_truncation: str = "tail") -> tuple[dict, bool]:
    """把一条偏好对编码成共享前缀的两个输入序列。

    输入
        row 是统一格式的偏好对，两个回答各含一条 assistant 消息。
        tokenizer 使用与 SFT 相同的 Qwen2.5 Chat Template。
        max_length 是单侧序列长度上限，至少为 3。
        prompt_truncation 选 tail 保留末尾，或选 head_tail 保留首尾。
        一个输入序列包括 prompt + chosen/rejusted，后续送入奖励模型进行打分。
    输出
        返回 (features, truncated)。features 含样本 ID、类别、两侧 token 及保留正文的长度。
        truncated 表示 Prompt 或至少一侧回答发生截断。
    """
    if max_length < 3:
        raise ValueError("max_length 至少为 3，用于容纳 Prompt、回答和结束标记")

    # --- 步骤一：两侧复用同一份 Prompt，末尾保留 Assistant 角色头 ---
    prompt_ids = tokenizer.apply_chat_template(
        row["prompt"],
        tokenize=True,
        add_generation_prompt=True,  # 使回答接在 Qwen2.5 的 Assistant 角色头之后
        return_dict=False,      # 结合 tokenize=True 说明返回普通的 Token ID 列表
    )
    budget = max_length // 2  # 两侧预留相同的回答预算和结束标记。
    truncate = {"tail": lambda ids, size: ids[-size:], "head_tail": fit_prompt}
    shared_prompt = truncate[prompt_truncation](prompt_ids, budget)

    # --- 步骤二：给两个回答分配相同的剩余预算 ---
    chosen = row["chosen"][0]["content"]
    rejected = row["rejected"][0]["content"]
    chosen_ids, rejected_ids = tokenizer(
        [chosen, rejected],        # Tokenizer 可以同时处理多个文本
        add_special_tokens=False,  # 角色头已在 Prompt 中，回合结束标记在截断后补上
        return_attention_mask=False,    # 还没有 padding，后续真正组成 Batch 时，再统一生成 Attention Mask
        verbose=False,                  # 关闭 Tokenizer 的一些额外提示输出
    )["input_ids"]
    end_id = tokenizer.convert_tokens_to_ids(TURN_END)  # Qwen2.5 的 <|im_end|>，与补位 token 区分
    answer_limit = max_length - len(shared_prompt) - 1  # 为结束标记预留一个位置
    chosen_kept = chosen_ids[:answer_limit]
    rejected_kept = rejected_ids[:answer_limit]
    truncated = (
        len(shared_prompt) < len(prompt_ids)
        or len(chosen_kept) < len(chosen_ids)
        or len(rejected_kept) < len(rejected_ids)
    )

    # --- 步骤三：复制同一段前缀，并在各自正文末尾补上回合结束标记 ---
    # 回答过长时，标记接在保留的正文之后，评分模型可统一读取回合结尾。
    return {
        "id": row["id"],
        "task_category": row.get("metadata", {}).get("task_category") or "other",
        "chosen_input_ids": [*shared_prompt, *chosen_kept, end_id],
        "rejected_input_ids": [*shared_prompt, *rejected_kept, end_id],
        "prompt_tokens": len(shared_prompt),
        "chosen_tokens": len(chosen_kept),  # 保留的回答正文长度，不计 <|im_end|>
        "rejected_tokens": len(rejected_kept),
        "prompt_truncated": len(shared_prompt) < len(prompt_ids),
        "chosen_truncated": len(chosen_kept) < len(chosen_ids),
        "rejected_truncated": len(rejected_kept) < len(rejected_ids),
    }, truncated


# ============================================================
# 固定抽样 → 编码 → 记录实际纳入的偏好对
# ============================================================

def load_reward_dataset(
    path: Path, tokenizer, max_length: int, limit: int | None = None, seed: int | None = None,
    prompt_truncation: str = "tail",
) -> tuple[Dataset, dict]:
    """读取统一偏好数据并返回编码结果与统计。

    输入
        path 是清洗后或 E3 清洗前组的 JSONL，tokenizer 和 max_length 用于编码。
        limit 限制编码后纳入的对数，seed 固定抽样顺序。
        prompt_truncation 指定共享 Prompt 保留哪一段。
    输出
        返回 (dataset, stats)。stats 记录检查、截断、跳过和实际纳入的样本数。
        原始回答相同或为空的样本仍纳入，用于在 E3 中反映原始数据质量。
    """
    if limit is not None and limit < 1:
        raise ValueError("偏好对数量至少为 1")

    # --- 步骤一：固定输入顺序，使不同样本上限对应同一个数据池 ---
    rows = list(read_jsonl(path))
    if seed is not None:
        Random(seed).shuffle(rows)  # 同一批数据以固定顺序截取，等量组是完整组的子集

    # --- 步骤二：逐对编码，统计截断和实际纳入的样本 ---
    features = []
    scanned = truncated = skipped = identical_raw = empty_raw = 0
    for row in rows:
        pair, was_truncated = encode_reward_pair(row, tokenizer, max_length, prompt_truncation)
        scanned += 1
        truncated += was_truncated

        chosen = row["chosen"][0]["content"]
        rejected = row["rejected"][0]["content"]
        same_text = chosen == rejected
        # 原始回答不同 但是 经过 Tokenization、截断和拼接后，两条序列完全相同
        if not same_text and pair["chosen_input_ids"] == pair["rejected_input_ids"]:
            skipped += 1  # 两段原本不同的回答编码后无法区分，这一对不能提供有效比较
            continue

        identical_raw += same_text      # 原始 Chosen 和 Rejected 完全相同的样本数
        empty_raw += not chosen.strip() or not rejected.strip()     # 原始回答至少有一侧为空的样本数
        features.append(pair)       # 原始回答相同或为空的样本仍纳入，用于在 E3 中反映原始数据质量。
        if len(features) == limit:
            break

    if not features or (limit is not None and len(features) < limit):
        raise ValueError(f"{path} 有 {len(features)} 对可用样本，要求 {limit or '至少 1'} 对")
    # --- 步骤三：分开记录读取、截断和保留数，供清洗对照和复现核对 ---
    stats = {
        "file": str(path),
        "source_rows": len(rows),
        "scanned_rows": scanned,
        "rows": len(features),
        "truncated_rows": truncated,
        "prompt_truncation": prompt_truncation,
        "kept_truncation": {
            name: sum(pair[f"{name}_truncated"] for pair in features)
            for name in ("prompt", "chosen", "rejected")
        },
        "skipped_indistinguishable": skipped,
        "identical_raw_pairs": identical_raw,
        "empty_raw_pairs": empty_raw,
    }
    return Dataset.from_list(features), stats


# ============================================================
# 成对批次：先排列 Chosen，再排列 Rejected
# ============================================================

def collate_reward_pairs(examples: list[dict], tokenizer) -> dict[str, torch.Tensor]:
    """在同一个 batch 中统一补位并标记每对的优胜回答。

    输入
        examples 是 B 对已编码样本，tokenizer 提供补位 token。
    输出
        返回形状为 [2*B, L] 的 input_ids、attention_mask，以及形状为 [B] 的 labels。
        前 B 行是 chosen，后 B 行是对应的 rejected（含 prompt）。标签 0 代表每对的 chosen 应获胜。
    """
    # --- 步骤一：先放所有 Chosen，再按相同顺序放 Rejected（注意 Batch 排列顺序） ---
    features = [
        {"input_ids": example[f"{side}_input_ids"]}
        for side in ("chosen", "rejected")
        for example in examples
    ]
    # --- 步骤二：统一右侧补位并生成掩码，便于一次前向完成两侧评分 ---
    batch = tokenizer.pad(
        features,
        padding=True,
        padding_side="right",  # 末尾使用 pad_token_id 补位，评分头仍读取最后一个非补位 token
        return_attention_mask=True,     # 生成掩码矩阵
        return_tensors="pt",    # Collator 需要将它们整理成模型可以处理的张量
    )
    batch["labels"] = torch.zeros(len(examples), dtype=torch.long)  # 每一对的第 0 个分数对应 Chosen
    return dict(batch)
