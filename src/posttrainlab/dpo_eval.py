"""
独立重载 DPO Policy，对固定偏好测试集和同题生成结果做 E4 统计。

输入
    DPO 配置、三组 Policy Adapter、原 SFT Adapter 和固定生成评测的 answers.jsonl。
输出
    偏好测试逐对分数、DPO 指标、逐 token KL 与生成长度、重复和拒答统计。
"""

import json
from datetime import datetime
import re
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from torch.utils.data import DataLoader     # 负责将 Dataset 按 Batch 组织起来，方便批量评测
from trl.trainer.dpo_trainer import DataCollatorForPreference   # 复用 TRL 的偏好数据整理器，完成 Chosen、Rejected 序列的拼接、Padding 和掩码构建

from posttrainlab.runs import check_adapter
from posttrainlab.sft_data import sample_evaluation_rows
from posttrainlab.data.sources import PROJECT_DIR, read_jsonl, write_json, write_jsonl
from posttrainlab.dpo import load_dpo_split
from posttrainlab.modeling import load_causal_base
from posttrainlab.dpo_loss import dpo_loss


# 定义拒答正则表达式
# (?:...): 非捕获分组，用于将多个正则表达式组合在一起，但不单独保存匹配内容
REFUSAL_OPENING = re.compile(
    r"^\s*(?:(?:i(?:['’]m| am) sorry[, ]+(?:but )?)?"
    r"i (?:can['’]t|cannot|won['’]t|am unable to)\b"
    r"|(?:抱歉|很抱歉)[，, ]*(?:我)?(?:不能|无法))",
    re.IGNORECASE,
)


def completion_states(model, adapter: str, batch: dict, mask: torch.Tensor) -> torch.Tensor:
    """取能够预测答案 token 的隐藏状态。

    输入
        model 同时装有 Policy 和 SFT LoRA。adapter 选择要激活的增量。
        batch 含输入和注意力掩码，mask 标记因果移位后的有效答案目标(completion_mask)。
    输出
        返回形状为 [答案 token 总数, hidden_size] 的张量。
    """
    model.set_adapter(adapter, inference_mode=True)    # 激活指定 Adapter，inference_mode=True 表示激活 Adapter 时，不将该 Adapter 设置为可训练状态
    backbone = model.get_base_model().model  # Qwen2ForCausalLM 的 Decoder，省去整个词表的投影。
    # 执行 Decoder 前向传播
    # Teacher Forcing（教师强制）
    # Policy 和 Reference 都使用测试集中提供的真实 Prompt 和真实回答前缀，而不是分别生成回答。
    # 因此对于某个答案位置，它们比较的是完全相同的条件：s_t=(x,y_{<t})
    # 只不过两个模型对下一个 token 给出的概率分布不同。
    hidden = backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)    # 执行 Decoder 前向传播
    # hidden.last_hidden_state.shape   # [2B, L, H]
    # [2B, L-1, H] -> [N, H] N 为答案 token 总数
    return hidden.last_hidden_state[:, :-1][mask]  # 第 t 个隐藏状态预测第 t+1 个目标。


@torch.inference_mode()
def score_dpo_batch(model, batch: dict, projection_chunk: int) -> tuple[torch.Tensor, ...]:
    """在共同的答案前缀下计算序列 log probability 和词表 KL。  评测一个 Batch

    输入
        model 有名为 default 的 SFT Reference 和名为 policy 的 DPO Adapter。
        batch 按 Chosen 后接 Rejected 排列，projection_chunk 限制每次投影的 token 数。
    输出
        返回 (Policy 序列 logp, Reference 序列 logp, 逐序列 KL 总和, 有效 token 数)。
    """
    # --- 步骤一：在两个 Adapter 下取同一组目标位置 ---
    mask = batch["completion_mask"][:, 1:].bool()   # [2B, L-1] 第一个回答 token 是由最后一个 Prompt token 的隐藏状态预测的
    targets = batch["input_ids"][:, 1:][mask]       # [2B, L] → [2B, L-1] → [N]
    # mask.nonzero(as_tuple=True): 返回一个元组，包含所有非零元素在各个维度上的索引
    # 只取行索引 [N]。后续需要根据这些索引，将每个 token 的 log probability 和 KL 散度重新累加到各自所属的序列中
    sequence_indices = mask.nonzero(as_tuple=True)[0]
    ref_states = completion_states(model, "default", batch, mask)
    policy_states = completion_states(model, "policy", batch, mask)   # [N, H]
    head = model.get_output_embeddings()     # 获取 LM Head，模型的输出投影层 [N, H] × [H, V] → [N, V]
    size = mask.size(0)     # 2B
    # 三行分别记录：
    # - Policy 序列 log probability
    # - Reference 序列 log probability
    # - 每条序列的 KL 散度总和
    stats = torch.zeros((3, size), device=targets.device, dtype=torch.float32)

    # --- 步骤二：按 token 分块投影，把目标的 logp 和整词表 KL 累加回各序列 ---
    # targets.numel(): 返回 targets 中的元素总数，也就是有效回答 token 的数量 N
    # projection_chunk: 表示每次最多对多少个 token 的隐藏状态执行 LM Head 投影
    for start in range(0, targets.numel(), projection_chunk):
        # slice() 是 Python 内置函数，用于构造切片对象
        sl = slice(start, start + projection_chunk)
        policy = head(policy_states[sl]).float().log_softmax(dim=-1)    # [C, V]
        reference = head(ref_states[sl]).float().log_softmax(dim=-1)
        labels = targets[sl].unsqueeze(-1)  # [C] → [C, 1]
        per_token = torch.stack((
            policy.gather(-1, labels).squeeze(-1),      # [C]
            reference.gather(-1, labels).squeeze(-1),   # [C]
            (policy.exp() * (policy - reference)).sum(dim=-1),  # KL(Policy || Reference) 这里是精确法，而不是蒙特卡洛采样估计法
        ))  # [3, C]
        stats.index_add_(1, sequence_indices[sl], per_token)    # [3, 2B]
        # tensor.index_add_(dim, index, source)：原地修改，沿指定维度按索引累加（索引一样的进行累加）
        # sequence_indices[sl] 记录各自所属于的序列。
        # dim = 1 表示沿着 per_token 的列进行累加，即同一行的指定列进行累加
    return (*stats, mask.sum(dim=1))    # mask.sum(dim=1): 每条序列中的有效答案 token 数量
    # 四个张量的形状都是 [2B]


def score_dpo_policy(model, dataset, collator, device: str, batch_size: int, projection_chunk: int, beta: float) -> list[dict]:
    """用固定数据顺序逐对比较一个已加载的 DPO Policy。 上一个函数负责评测一个 Batch，而这个函数负责遍历整个测试集，对一个 DPO Policy 进行完整评测。

    输入
        dataset 是同训练编码的测试集，collator 构造 Prompt、答案和 padding 掩码。
        device、batch_size、projection_chunk 控制评测资源，beta 用于计算隐式奖励。
    输出
        返回含 ID、两侧序列 log probability、隐式奖励、KL 和 token 数的记录。
    """
    # dataset 形如（batch_size=2 为例）：
    # [
    #     {
    #         "id": "sample_1",
    #         "prompt_ids": [1, 2],
    #         "chosen_ids": [3, 4, 5],
    #         "rejected_ids": [6, 5]
    #     },
    #     {
    #         "id": "sample_2",
    #         "prompt_ids": [7, 8],
    #         "chosen_ids": [9, 10, 5],
    #         "rejected_ids": [11, 5]
    #     }
    # ]
    # collator 来自 DataCollatorForPreference()，规则为：先拼接全部 Chosen，再拼接全部 Rejected，最后进行 Padding。
    batches = DataLoader(dataset, batch_size=batch_size, collate_fn=collator, shuffle=False)
    records = []     # 存储每个偏好对的完整评测结果
    for batch in batches:
        batch = {key: value.to(device) for key, value in batch.items()}
        policy, reference, kl, tokens = score_dpo_batch(model, batch, projection_chunk)
        # dim=-1: 将同一列堆叠一块，对二维矩阵相当于转置。value.chunk(2): [2B] -> [2, B]
        sides = [torch.stack(value.chunk(2), dim=-1) for value in (policy, reference, kl, tokens)]  # [2B] → [B, 2],第一列为 Chosen，第二列为 Rejected
        policy, reference, kl, tokens = sides
        losses, rewards = dpo_loss(policy, reference, beta)     # DPO Loss 和两列隐式奖励
        # .tolist() 将 Tensor 转换为 Python 列表或标量
        for p, r, k, t, loss, reward in zip(
            policy.tolist(), reference.tolist(), kl.tolist(), tokens.tolist(), losses.tolist(), rewards.tolist(), strict=True,
        ):
            records.append({
                "id": dataset[len(records)]["id"],  # 下一个样本 id
                "policy_logps": p,          # 第一列为 Chosen，第二列为 Rejected
                "reference_logps": r,
                "response_tokens": t,
                "kl_sums": k,
                "rewards": reward,
                "margin": reward[0] - reward[1],
                "loss": loss,
            })
    return records


def summarize_dpo_scores(records: list[dict]) -> dict:
    """按偏好对汇总损失、排序和隐式奖励，按答案 token 汇总 KL。 上一个函数生成的是逐样本记录，这个函数负责将它们汇总为整个测试集的评测指标。

    输入
        records 是一个 Policy 的逐对评测记录，数组位置固定为 Chosen、Rejected。
    输出
        返回样本数、排序指标、奖励、未缩放分差和 token 加权的 KL。
    """
    # {
    #     "id": "sample_001",
    #     "policy_logps": [-2.0, -3.0],
    #     "reference_logps": [-2.3, -2.8],
    #     "response_tokens": [3, 2],
    #     "kl_sums": [0.4, 0.5],
    #     "rewards": [0.03, -0.02],
    #     "margin": 0.05,
    #     "loss": 0.66846
    # }
    # np.asarray() 会将输入数据转换为 NumPy 数组
    reward = np.asarray([row["rewards"] for row in records])
    margins = reward[:, 0] - reward[:, 1]
    logratios = np.asarray([row["policy_logps"] for row in records]) - np.asarray(
        [row["reference_logps"] for row in records],
    )   # 未乘 beta 的对数概率比
    return {
        "pairs": len(records),                                      # 参与评测的偏好对总数
        "loss": float(np.mean([row["loss"] for row in records])),   # 平均 DPO Loss
        "preference_accuracy": float(np.mean(margins > 0)),         # 偏好准确率
        "ties": int(np.count_nonzero(margins == 0)),                # 平局数量
        "chosen_reward": float(reward[:, 0].mean()),                # 所有 Chosen 的平均隐式奖励
        "rejected_reward": float(reward[:, 1].mean()),              # 所有 Rejected 的平均隐式奖励
        "reward_margin": float(margins.mean()),                     # 平均奖励差
        "log_ratio_margin": float((logratios[:, 0] - logratios[:, 1]).mean()),              # 未缩放的对数概率比分差
        "policy_to_reference_kl_per_token": sum(sum(row["kl_sums"]) for row in records)
        / sum(sum(row["response_tokens"]) for row in records),                              # 每个 token 的平均 KL 散度
    }


def validate_generation(config: dict, adapters: list[Path], answers: Path) -> list[dict]:
    """核对同题生成使用的模型和题目，避免混入其他跑次的回答。

    输入
        config 固定 SFT 和测试来源。adapters 含本次评测的全部增量，answers 是原始生成文件。
    输出
        返回按原顺序读取的题目和回答。若同目录有 evaluation.json，按其种子回查抽题顺序。
    """
    rows = list(read_jsonl(answers))
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(rows):
        raise ValueError("同题生成文件为空或存在重复的样本 ID")
    paths = {path.resolve() for path in adapters}
    if len(paths) != len(adapters):
        raise ValueError("同题生成的 Adapter 路径必须互不相同")
    manifest = json.loads((PROJECT_DIR / config["data"]["manifest"]).read_text(encoding="utf-8"))
    test_path = manifest["datasets"]["sft"]["splits"]["test"]["file"]
    test = {row["id"]: row for row in read_jsonl(PROJECT_DIR / test_path)}
    metadata = answers.with_name("evaluation.json")
    use_last_turn = False
    if metadata.is_file():
        run = json.loads(metadata.read_text(encoding="utf-8"))
        model = config["model"]
        if (
            run["model"]["name_or_path"] != model["name_or_path"] or run["model"]["revision"] != model["revision"]
            or run["data_version"] != manifest["version"] or (PROJECT_DIR / run["test_file"]).resolve() != (PROJECT_DIR / test_path).resolve()
            or {Path(p).resolve() for p in run["adapters"]} != paths
        ):
            raise ValueError("生成设置中的 Base、Adapter 或测试集与本次评测不一致")
        if "adapter_records" in run:
            recorded = dict(zip((Path(p).resolve() for p in run["adapters"]), run["adapter_records"], strict=True))
            if recorded != {path: check_adapter(path, model) for path in paths}:
                raise ValueError("生成时的 Adapter 已变化，请用当前权重重新生成")
        expected = sample_evaluation_rows(list(test.values()), run["count"], run["seed"], run.get("stratified", False))
        use_last_turn = run.get("last_turn", False)
        if ids != [row["id"] for row in expected]:
            raise ValueError("同题生成的 ID、数量或顺序与抽样设置不符")

    generated_at = answers.stat().st_mtime
    for path in paths:
        run_path = path.parent / "run.json"
        if run_path.is_file():
            recorded_run = json.loads(run_path.read_text(encoding="utf-8"))
            check_adapter(path, config["model"])
            if datetime.fromisoformat(recorded_run["started_at_utc"]).timestamp() > generated_at:
                raise ValueError(f"{path} 已在同题回答生成后重训，请重新生成")

    for row in rows:
        sample_id = row["id"]
        if sample_id not in test:
            raise ValueError(f"{sample_id} 不属于当前 SFT 测试集")
        messages = test[sample_id]["messages"]
        turns = [i for i, message in enumerate(messages) if message["role"] == "user"]
        target = turns[-1] if use_last_turn else turns[0]
        if row["messages"] != messages[:target + 1]:
            raise ValueError(f"{sample_id} 的 Prompt 与原题不同")
        entries = row["adapters"]
        if len(entries) != len(paths) or {Path(entry["path"]).resolve() for entry in entries} != paths:
            raise ValueError(f"{sample_id} 缺少正确的 Adapter 回答")
        texts = [row["base"]] + [entry["answer"] for entry in entries]
        if any(not text.strip() for text in texts):
            raise ValueError(f"{sample_id} 有空回答，请先核对生成结果")
    return rows


def summarize_generation(path: Path, tokenizer) -> dict:
    """从已经保存的同题生成文本计算长度、重复和拒答线索。
    前面的评测都是基于固定偏好数据集进行 Teacher Forcing 评分。这个函数则分析模型实际生成的回答

    输入
        path 是 evaluate_models.py 写出的 answers.jsonl，tokenizer 用于重新编码纯回答。
    输出
        返回按 Base 和各 Adapter 汇总的条数及生成统计。
    """
    models = {}     # 按模型收集生成回答
    for row in read_jsonl(path):
        models.setdefault("base", []).append(row["base"])
        for adapter in row["adapters"]:
            models.setdefault(adapter["path"], []).append(adapter["answer"])
    summary = {}
    for name, answers in models.items():
        ids = tokenizer(answers, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        repetitions = []    # 四元组重复率
        for answer_ids in ids:
            ngrams = list(zip(answer_ids, answer_ids[1:], answer_ids[2:], answer_ids[3:]))
            repetitions.append(1 - len(set(ngrams)) / len(ngrams) if ngrams else 0.0)
        refusals = sum(bool(REFUSAL_OPENING.match(answer)) for answer in answers)
        summary[name] = {
            "answers": len(answers),
            "mean_answer_tokens": float(np.mean([len(seq) for seq in ids])),
            "mean_repeated_4gram_ratio": float(np.mean(repetitions)),
            "refusal_openings": refusals,
            "refusal_opening_rate": refusals / len(answers),
        }
    return summary


def evaluate_dpo(config: dict, adapters: list[Path], generation: Path, output_dir: Path, device: str, batch_size: int, projection_chunk: int) -> None:
    """给全部 Policy 计算固定偏好测试集指标，并汇总同题生成结果。

    输入
        config 指定测试数据和冻结参考来源。adapters 指向各组 Policy。
        generation 是固定题目的生成 JSONL，output_dir 是汇总文件所在目录。
        device、batch_size 和 projection_chunk 控制显存用量。
    输出
        返回 None，写出 metrics.json 与 scores.jsonl。
    """
    validate_generation(config, [PROJECT_DIR / config["model"]["sft_adapter"], *adapters], generation)

    # --- 步骤一：建立一份 Base 加 SFT Reference，编码完整独立测试集 ---
    base, tokenizer = load_causal_base(config["model"], device)
    # model = base + SFT adapter，在 PEFT 中挂载后默认名为 "default"
    model = PeftModel.from_pretrained(base, PROJECT_DIR / config["model"]["sft_adapter"]).to(device).eval()
    dataset, test = load_dpo_split(config, tokenizer, "test")
    # # collator 来自 DataCollatorForPreference()，规则为：先拼接全部 Chosen，再拼接全部 Rejected，最后进行 Padding。
    collator = DataCollatorForPreference(pad_token_id=tokenizer.pad_token_id, max_length=config["data"]["max_length"])
    runs = []
    scores = []

    # --- 步骤二：轮流重载 Policy，Reference 和测试 ID 始终固定 ---
    for adapter in adapters:
        run = json.loads((adapter.parent / "run.json").read_text(encoding="utf-8"))
        if run["config"]["model"] != config["model"]:
            raise ValueError(f"{adapter} 记录的 Base 或 SFT Reference 与评测配置不同")
        beta = run["config"]["beta"]
        # 在同一个 PeftModel 上再挂一个 Policy adapter，命名 "policy"，且不可训练。
        # 此时内存里有 default（ref）+ policy 两份 adapter，共享同一 base。
        model.load_adapter(adapter, adapter_name="policy", is_trainable=False)
        model.eval()
        records = score_dpo_policy(model, dataset, collator, device, batch_size, projection_chunk, beta)
        metrics = summarize_dpo_scores(records)
        runs.append({"adapter": str(adapter), "beta": beta, **metrics})
        scores.extend({"adapter": str(adapter), **row} for row in records)
        # 切回 Reference，并把该 adapter 设为推理模式（不置为可训练）。
        # 这是删除 policy 前的安全动作——避免当前激活的 adapter 正好是被删的那个。
        model.set_adapter("default", inference_mode=True)    # 激活指定 Adapter，inference_mode=True 表示激活 Adapter 时，不将该 Adapter 设置为可训练状态
        # 卸载临时 Policy，释放其参数显存，为下一个 adapter 腾位置。
        # Reference 始终不重载，省时省显存。
        model.delete_adapter("policy")
        print(f"Beta {beta:g} 已评测 {metrics['pairs']} 对，偏好准确率 {metrics['preference_accuracy']:.2%}", flush=True)

    # --- 步骤三：把同题生成统计与偏好排序结果写入一份报告 ---
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "scores.jsonl", scores)
    write_json(output_dir / "metrics.json", {
        "test": test,
        "reference": config["model"],
        "device": device,
        "batch_size": batch_size,
        "projection_chunk": projection_chunk,
        "generation_file": str(generation),
        "generation": summarize_generation(generation, tokenizer),
        "runs": runs,
    })
