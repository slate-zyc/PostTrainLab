"""
独立重载 DPO Policy，对固定偏好测试集和同题生成结果做 E4 统计。

输入
    DPO 配置、三组 Policy Adapter、原 SFT Adapter 和固定生成评测的 answers.jsonl。
输出
    偏好测试逐对分数、DPO 指标、逐 token KL 与生成长度、重复和拒答统计。
"""

import json
import re
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from trl.trainer.dpo_trainer import DataCollatorForPreference

from posttrainlab.data.sources import PROJECT_DIR, read_jsonl, write_json, write_jsonl
from posttrainlab.dpo import load_dpo_base, load_dpo_split
from posttrainlab.dpo_loss import dpo_loss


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
        batch 含输入和注意力掩码，mask 标记因果移位后的有效答案目标。
    输出
        返回形状为 [答案 token 总数, hidden_size] 的张量。
    """
    model.set_adapter(adapter, inference_mode=True)
    backbone = model.get_base_model().model  # Qwen2ForCausalLM 的 Decoder，省去整个词表的投影。
    hidden = backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    return hidden.last_hidden_state[:, :-1][mask]  # 第 t 个隐藏状态预测第 t+1 个目标。


@torch.inference_mode()
def score_dpo_batch(model, batch: dict, projection_chunk: int) -> tuple[torch.Tensor, ...]:
    """在共同的答案前缀下计算序列 log probability 和词表 KL。

    输入
        model 有名为 default 的 SFT Reference 和名为 policy 的 DPO Adapter。
        batch 按 Chosen 后接 Rejected 排列，projection_chunk 限制每次投影的 token 数。
    输出
        返回 (Policy 序列 logp, Reference 序列 logp, 逐序列 KL 总和, 有效 token 数)。
    """
    # --- 步骤一：在两个 Adapter 下取同一组目标位置 ---
    mask = batch["completion_mask"][:, 1:].bool()
    targets = batch["input_ids"][:, 1:][mask]
    sequence_indices = mask.nonzero(as_tuple=True)[0]
    ref_states = completion_states(model, "default", batch, mask)
    policy_states = completion_states(model, "policy", batch, mask)
    head = model.get_output_embeddings()
    size = mask.size(0)
    stats = torch.zeros((3, size), device=targets.device, dtype=torch.float32)

    # --- 步骤二：按 token 分块投影，把目标的 logp 和整词表 KL 累加回各序列 ---
    for start in range(0, targets.numel(), projection_chunk):
        sl = slice(start, start + projection_chunk)
        policy = head(policy_states[sl]).float().log_softmax(dim=-1)
        reference = head(ref_states[sl]).float().log_softmax(dim=-1)
        labels = targets[sl].unsqueeze(-1)
        per_token = torch.stack((
            policy.gather(-1, labels).squeeze(-1),
            reference.gather(-1, labels).squeeze(-1),
            (policy.exp() * (policy - reference)).sum(dim=-1),  # KL(Policy || Reference)。
        ))
        stats.index_add_(1, sequence_indices[sl], per_token)
    return (*stats, mask.sum(dim=1))


def score_dpo_policy(model, dataset, collator, device: str, batch_size: int, projection_chunk: int, beta: float) -> list[dict]:
    """用固定数据顺序逐对比较一个已加载的 DPO Policy。

    输入
        dataset 是同训练编码的测试集，collator 构造 Prompt、答案和 padding 掩码。
        device、batch_size、projection_chunk 控制评测资源，beta 用于计算隐式奖励。
    输出
        返回含 ID、两侧序列 log probability、隐式奖励、KL 和 token 数的记录。
    """
    batches = DataLoader(dataset, batch_size=batch_size, collate_fn=collator, shuffle=False)
    records = []
    for batch in batches:
        batch = {key: value.to(device) for key, value in batch.items()}
        policy, reference, kl, tokens = score_dpo_batch(model, batch, projection_chunk)
        sides = [torch.stack(value.chunk(2), dim=-1) for value in (policy, reference, kl, tokens)]
        policy, reference, kl, tokens = sides
        losses, rewards = dpo_loss(policy, reference, beta)
        for p, r, k, t, loss, reward in zip(
            policy.tolist(), reference.tolist(), kl.tolist(), tokens.tolist(), losses.tolist(), rewards.tolist(), strict=True,
        ):
            records.append({
                "id": dataset[len(records)]["id"],
                "policy_logps": p,
                "reference_logps": r,
                "response_tokens": t,
                "kl_sums": k,
                "rewards": reward,
                "margin": reward[0] - reward[1],
                "loss": loss,
            })
    return records


def summarize_dpo_scores(records: list[dict]) -> dict:
    """按偏好对汇总损失、排序和隐式奖励，按答案 token 汇总 KL。

    输入
        records 是一个 Policy 的逐对评测记录，数组位置固定为 Chosen、Rejected。
    输出
        返回样本数、排序指标、奖励、未缩放分差和 token 加权的 KL。
    """
    reward = np.asarray([row["rewards"] for row in records])
    margins = reward[:, 0] - reward[:, 1]
    logratios = np.asarray([row["policy_logps"] for row in records]) - np.asarray(
        [row["reference_logps"] for row in records],
    )
    return {
        "pairs": len(records),
        "loss": float(np.mean([row["loss"] for row in records])),
        "preference_accuracy": float(np.mean(margins > 0)),
        "ties": int(np.count_nonzero(margins == 0)),
        "chosen_reward": float(reward[:, 0].mean()),
        "rejected_reward": float(reward[:, 1].mean()),
        "reward_margin": float(margins.mean()),
        "log_ratio_margin": float((logratios[:, 0] - logratios[:, 1]).mean()),
        "policy_to_reference_kl_per_token": sum(sum(row["kl_sums"]) for row in records)
        / sum(sum(row["response_tokens"]) for row in records),
    }


def summarize_generation(path: Path, tokenizer) -> dict:
    """从已经保存的同题生成文本计算长度、重复和拒答线索。

    输入
        path 是 evaluate_models.py 写出的 answers.jsonl，tokenizer 用于重新编码纯回答。
    输出
        返回按 Base 和各 Adapter 汇总的条数及生成统计。
    """
    models = {}
    for row in read_jsonl(path):
        models.setdefault("base", []).append(row["base"])
        for adapter in row["adapters"]:
            models.setdefault(adapter["path"], []).append(adapter["answer"])
    summary = {}
    for name, answers in models.items():
        ids = tokenizer(answers, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        repetitions = []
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
    # --- 步骤一：建立一份 Base 加 SFT Reference，编码完整独立测试集 ---
    base, tokenizer = load_dpo_base(config["model"], device)
    model = PeftModel.from_pretrained(base, PROJECT_DIR / config["model"]["sft_adapter"]).to(device).eval()
    dataset, test = load_dpo_split(config, tokenizer, "test")
    collator = DataCollatorForPreference(pad_token_id=tokenizer.pad_token_id, max_length=config["data"]["max_length"])
    runs = []
    scores = []

    # --- 步骤二：轮流重载 Policy，Reference 和测试 ID 始终固定 ---
    for adapter in adapters:
        run = json.loads((adapter.parent / "run.json").read_text(encoding="utf-8"))
        if run["config"]["model"] != config["model"]:
            raise ValueError(f"{adapter} 记录的 Base 或 SFT Reference 与评测配置不同")
        beta = run["config"]["beta"]
        model.load_adapter(adapter, adapter_name="policy", is_trainable=False)
        model.eval()
        records = score_dpo_policy(model, dataset, collator, device, batch_size, projection_chunk, beta)
        metrics = summarize_dpo_scores(records)
        runs.append({"adapter": str(adapter), "beta": beta, **metrics})
        scores.extend({"adapter": str(adapter), **row} for row in records)
        model.set_adapter("default", inference_mode=True)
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
