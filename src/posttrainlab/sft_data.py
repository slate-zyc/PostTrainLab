"""
构造 Qwen2.5 SFT 的 Completion-only 标签和训练数据。

输入
    项目统一的多轮对话、Qwen2.5 Tokenizer 和最大序列长度。
输出
    含 input_ids、attention_mask、labels 的 Hugging Face Dataset 和统计记录。
"""

from collections import defaultdict, deque
from pathlib import Path
from random import Random

from datasets import Dataset

from posttrainlab.data.sources import read_jsonl


IGNORE_INDEX = -100
TURN_END = "<|im_end|>"     # Qwen2.5 tokenizer.eos_token


# ============================================================
# 多轮对话：Chat Template → Assistant 字符区间 → Token 标签
# ============================================================

def encode_sft_example(messages: list[dict], tokenizer, max_length: int) -> tuple[dict, bool]:
    """将 一条对话转 换为带回答标签的模型输入。

    输入
        messages 是可选 system 与多轮 user、assistant 消息。
        tokenizer 使用 Qwen2.5 的官方 Chat Template，max_length 限制实际输入长度。
    输出
        返回 (features, truncated)。features 包含 input_ids、attention_mask、labels。truncated 表示是否发生截断。
        每轮 Assistant 正文及结束符有标签，角色头、用户和系统消息设为 -100。
    """
    # --- 步骤 1: 渲染整段对话，再用 Assistant 生成提示确定每轮回答的起点 ---

    # transformers 5.0 及以上版本，tokenize=True 的默认返回类型统一为了 BatchEncoding；tokenize=True 的返回类型是字符串
    # 除此之外还受 return_dict 参数和 return_tensor 参数控制
    # - 如果显式设置 return_dict=False，即使 tokenize=True，方法也会尝试直接返回 input_ids（通常是 list 或 tensor），而不是完整的字典封装。
    # - return_dict=True 或默认：返回完整的 BatchEncoding 对象
    # - return_tensors 的作用是指定返回的张量类型（框架），但它仅在 tokenize=True 时生效。如果 tokenize=False，此参数会被忽略。
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,                 # 是否分词，返回 token ids（这里直接返回字符串，不直接分词）
        add_generation_prompt=False     # 是否在末尾加上 assistant 开始回答所需的标记（这里整段对话已经完整）
    )

    answer_spans = []   # 收集每个 assistant 回答在 rendered 中的字符区间 (start, end)
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            # 每个 assistant 之前的 user 和 assistant 都算 prefix
            prefix = tokenizer.apply_chat_template(messages[:index], tokenize=False, add_generation_prompt=True)
            answer = message["content"] + TURN_END
            if not rendered.startswith(prefix + answer):
                raise ValueError("Qwen2.5 Chat Template 的 Assistant 边界与预期不一致")
            answer_spans.append((len(prefix), len(prefix) + len(answer)))   # 字符串长度而非 token 长度（还未分词）

    # --- 步骤 2: 一次分词并右截断，避免单独分词时边界的 token 发生变化 ---
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,       # Chat Template 已加入角色和结束标记
        return_offsets_mapping=True,    # 让 tokenizer 返回每个 token 对应的字符区间 (left, right)，用于把字符区间映射到 token
        truncation=True,                # 默认 truncation_side="right"
        max_length=max_length,
    )   # 返回 BatchEncoding 对象，继承自字典，一般默认包含 input_ids 和 attention_mask，其他由参数或分词器、任务类型控制
    offsets = encoded.pop("offset_mapping")     # 把 offset_mapping 从 encoded 中取出并删除，因为最终 Dataset 不需要它；encoded 只保留模型输入字段。

    # --- 步骤 3: 只监督回答区间中的 token，截断时保留实际出现的结束符 ---
    encoded["labels"] = [
        token_id if any(start <= left < right <= end for start, end in answer_spans) else IGNORE_INDEX
        for token_id, (left, right) in zip(encoded["input_ids"], offsets, strict=True)
    ]
    return dict(encoded), offsets[-1][1] < len(rendered)
    # dict(encoded) 含 input_ids、attention_mask、labels
    # offsets[-1][1] 是最后一个 token 在原文中的字符结束位置；若它小于 len(rendered)，说明原文末尾还有字符没被编码，即发生了右截断。


# ============================================================
# 文件读取：固定抽样顺序 → 编码 → 统计可训练样本
# ============================================================

def load_sft_dataset(
    path: Path, tokenizer, max_length: int, limit: int | None = None, seed: int | None = None,
) -> tuple[Dataset, dict]:
    """从统一 JSONL 建立训练或验证用的 Dataset。

    输入
        path 是现有 JSONL，tokenizer 和 max_length 用于编码。
        limit 限制可用样本条数，seed 用于训练样本的固定抽样顺序。
    输出
        返回 (dataset, stats)。stats 记录来源、检查条数、截断、跳过和实际 token 数。
    """
    rows = list(read_jsonl(path))
    if seed is not None:
        Random(seed).shuffle(rows)  # 用相同顺序取前缀，保证不同规模实验的样本嵌套

    features = []   # 最终可训练样本列表 list[dict]: input_ids、attention_mask、labels
    # 已扫描的行数（包括被跳过的）；发生截断的行数；截断后没有任何监督 token 而被跳过的行数；
    # 所有保留样本的 input_ids 总长度；所有保留样本中被监督的 token 总数
    scanned = truncated = no_answer = input_tokens = answer_tokens = 0
    for row in rows:
        encoded, was_truncated = encode_sft_example(row["messages"], tokenizer, max_length)
        scanned += 1
        truncated += was_truncated
        supervised = sum(label != IGNORE_INDEX for label in encoded["labels"])
        if not supervised:
            no_answer += 1  # 长 Prompt 占满输入时跳过，避免一个 batch 完全没有监督
            continue
        features.append(encoded)
        input_tokens += len(encoded["input_ids"])
        answer_tokens += supervised
        if len(features) == limit:
            break

    if not features or (limit is not None and len(features) < limit):
        raise ValueError(f"{path} 有 {len(features)} 条可训练样本，要求 {limit or '至少 1'} 条")
    stats = {
        "file": str(path),
        "source_rows": len(rows),
        "scanned_rows": scanned,
        "rows": len(features),
        "truncated_rows": truncated,
        "skipped_without_answer": no_answer,
        "input_tokens": input_tokens,
        "supervised_tokens": answer_tokens,
    }
    return Dataset.from_list(features), stats
    # 把 list[dict] 转成 Hugging Face Dataset，每个 dict 的键自动成为列（input_ids、attention_mask、labels）


def fit_prompt(token_ids: list[int], budget: int) -> list[int]:
    """为超长 Prompt 保留开头和结尾。

    输入
        token_ids 已套用聊天模板，budget 是为回答和结束标记预留空间后的可用长度。
    输出
        短输入完整保留。长输入保留题首指令、材料末尾与 Assistant 角色头。
    """
    if len(token_ids) <= budget:
        return token_ids
    head = budget // 2
    return token_ids[:head] + token_ids[-(budget - head):]


def sample_evaluation_rows(rows: list[dict], count: int, seed: int, stratified: bool = False) -> list[dict]:
    """为同题生成选取固定测试行。

    输入
        rows 是清单中的 held-out SFT 记录，count 和 seed 控制抽样。
        stratified 为真时按任务类别轮流取样，较小类别取尽后由其余类别补足。
    输出
        返回固定顺序的原始行，可用于正式生成和评测回查。
    """
    if not 0 < count <= len(rows):
        raise ValueError(f"生成评测条数必须在 1 和 {len(rows)} 之间")
    rng = Random(seed)
    if not stratified:
        return rng.sample(rows, count)
    categories = defaultdict(deque)
    for row in rng.sample(rows, len(rows)):
        categories[row["metadata"]["task_category"]].append(row)
    sampled = []
    while len(sampled) < count:
        for group in categories.values():
            if group and len(sampled) < count:
                sampled.append(group.popleft())
    return sampled
