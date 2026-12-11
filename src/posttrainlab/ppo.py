"""
在真实或 Tiny 模型上完成 PPO rollout、奖励塑形和小批次更新。

输入
    同初值的 Policy 和冻结 Reference、评分模型、Value Head、编码后的训练 Prompt 和 PPO 配置。
输出
    更新后的 Policy 与 Value、逐批训练指标、生成轨迹和冻结权重核对结果。
"""

import math
from random import Random
from statistics import mean
from time import perf_counter

import torch
from peft import PeftModel
from torch.nn.utils.rnn import pad_sequence
from transformers import GenerationConfig

from posttrainlab.dpo import adapter_snapshot
from posttrainlab.ppo_loss import clipped_objective, generalized_advantages, terminal_rewards


def pack_responses(prompts, responses, pad_id, device):
    """把不同长度的回答转换为可批量前向的序列和动作掩码。

    输入
        prompts 和 responses 按同一顺序排列，每条至少一个 token。pad_id 用于右补位。
    输出
        返回输入 ID、注意力掩码和因果移位后的回答动作掩码。
    """
    sequences = [torch.tensor(p + r, device=device) for p, r in zip(prompts, responses, strict=True)]
    ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    ends = torch.tensor([len(seq) for seq in sequences], device=device).unsqueeze(1)
    starts = torch.tensor([len(p) for p in prompts], device=device).unsqueeze(1)
    positions = torch.arange(ids.size(1), device=device)
    attention = positions < ends
    action_mask = (attention & (positions >= starts))[:, 1:]  # 目标位置 t+1 对应位置 t 的预测。
    return {"input_ids": ids, "attention_mask": attention, "action_mask": action_mask}


@torch.no_grad()
def sample_responses(policy, prompts, pad_id, eos_id, max_new_tokens, device):
    """以当前 Policy 原始词表分布采样一批回答。

    输入
        已激活 Policy 的模型、长度可变的 Prompt、补位和终止 ID、生成预算。
    输出
        返回各条实际采样的回答 token。首个 EOS 属于动作，后续补位不计入。
    """
    tensors = [torch.tensor(p, device=device) for p in prompts]
    padded = pad_sequence(tensors, batch_first=True, padding_value=pad_id, padding_side="left")
    masks = pad_sequence([torch.ones_like(p) for p in tensors], batch_first=True, padding_side="left")
    generation = GenerationConfig(
        do_sample=True,
        top_k=0,
        top_p=1.0,  # 训练和旧 log probability 都使用未重加权的分布。
        temperature=1.0,
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        use_cache=True,
    )
    tails = policy.generate(input_ids=padded, attention_mask=masks, generation_config=generation)
    responses = tails[:, padded.size(1):].tolist()
    return [row[:row.index(eos_id) + 1] if eos_id in row else row for row in responses]


def action_predictions(policy, batch):
    """只对实际回答动作的因果状态投影到词表。

    输入
        policy 当前装载了所需的 Adapter。batch 由 pack_responses 产生。
    输出
        返回 (动作隐藏状态, 整词表 log probabilities, 真实采样 token 的 logp)。
    """
    mask = batch["action_mask"]
    base = policy.get_base_model()
    states = base.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False,
    ).last_hidden_state
    selected = states[:, :-1][mask]  # 首个回答 token 的状态来自最后一个 Prompt token。
    log_dist = base.get_output_embeddings()(selected).float().log_softmax(dim=-1)
    labels = batch["input_ids"][:, 1:][mask].unsqueeze(-1)
    return selected, log_dist, log_dist.gather(-1, labels).squeeze(-1)


@torch.no_grad()
def score_responses(reward, prompts, responses, pad_id, eos_id, max_length, device):
    """按此前 RM 的标记与长度口径给每个回答打分。

    输入
        reward 是冻结序列评分模型，prompts 已截到最多半个序列预算。
        responses 是采样或再编码的回答 token，末尾可能包含 EOS。
    输出
        返回一条序列一个标量。先给回答保留一个结束标记位置。
    """
    answers = []
    for p, r in zip(prompts, responses, strict=True):
        body = r[:r.index(eos_id)] if eos_id in r else r
        answers.append(body[:max_length - len(p) - 1] + [eos_id])
    batch = pack_responses(prompts, answers, pad_id, device)
    return reward(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, 0].float()


@torch.no_grad()
def collect_rollout(policy, value, reward, prompts, pad_id, eos_id, config, device):
    """在更新前固定旧 Policy、Reference、Value 和塑形奖励。

    输入
        四个组件和一批训练 Prompt，config 含采样长度、GAE 与 KL 参数。
    输出
        返回更新所用张量、原始采样回答、RM 分数、塑形奖励及采样 KL。
    """
    settings = config["training"]
    # --- 步骤一：用这一轮更新前的 Policy 采样，并按实际 token 对齐 ---
    responses = sample_responses(policy, prompts, pad_id, eos_id, settings["max_new_tokens"], device)
    batch = pack_responses(prompts, responses, pad_id, device)
    mask = batch["action_mask"]
    zeros = torch.zeros_like(mask, dtype=torch.float32)
    state, _, old_logp = action_predictions(policy, batch)
    old_logps = zeros.masked_scatter(mask, old_logp)
    old_values = zeros.masked_scatter(mask, value(state.float()).squeeze(-1))

    # --- 步骤二：切换同一 Base 上的冻结 SFT Adapter，再恢复可训练分支 ---
    policy.set_adapter("ref", inference_mode=True)
    _, _, ref_logp = action_predictions(policy, batch)
    policy.set_adapter("default", inference_mode=False)
    ref_logps = zeros.masked_scatter(mask, ref_logp)
    scores = score_responses(reward, prompts, responses, pad_id, eos_id, config["data"]["max_length"], device)

    # --- 步骤三：计算 GAE，整批归一化实际动作的优势 ---
    rewards, logratios = terminal_rewards(old_logps, ref_logps, scores, mask, settings["kl_coef"])
    a, returns = generalized_advantages(rewards, old_values, mask, settings["gamma"], settings["gae_lambda"])
    sampled = a[mask]
    normalized = (sampled - sampled.mean()) / sampled.std(unbiased=False).clamp_min(1e-8)
    batch.update(
        old_logps=old_logps,
        advantages=zeros.masked_scatter(mask, normalized),
        returns=returns,
    )
    return batch, responses, scores, rewards, logratios


def update_policy(policy, value, optimizer, rollout, settings, sampler):
    """复用固定的 rollout 做若干轮小批次 PPO 更新。

    输入
        rollout 是已固定旧概率、优势和回报的张量。sampler 决定每轮小批次顺序。
        optimizer 同时包含 Policy LoRA 与 Value Head。
    输出
        返回每次优化器更新的损失、熵、梯度范数和剪切比例。
    """
    indices = list(range(rollout["input_ids"].size(0)))
    logs = []
    for _ in range(settings["ppo_epochs"]):
        sampler.shuffle(indices)
        for start in range(0, len(indices), settings["minibatch_size"]):
            row_ids = indices[start:start + settings["minibatch_size"]]
            batch = {key: value[row_ids] for key, value in rollout.items()}
            mask = batch["action_mask"]
            state, log_dist, logp = action_predictions(policy, batch)
            zeros = torch.zeros_like(mask, dtype=torch.float32)
            predicted_values = zeros.masked_scatter(mask, value(state.float()).squeeze(-1))
            policy_loss, value_loss, clip_fraction = clipped_objective(
                zeros.masked_scatter(mask, logp), batch["old_logps"], batch["advantages"],
                predicted_values, batch["returns"], mask, settings["clip_range"],
            )
            entropy = -(log_dist.exp() * log_dist).sum(dim=-1).mean()
            loss = policy_loss + settings["value_coef"] * value_loss - settings["entropy_coef"] * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]],
                settings["max_grad_norm"], error_if_nonfinite=True,
            )
            optimizer.step()
            logs.append({
                "policy_loss": policy_loss.item(), "value_loss": value_loss.item(), "loss": loss.item(),
                "entropy": entropy.item(), "clip_fraction": clip_fraction.item(), "grad_norm": grad_norm.item(),
            })
    return logs


def reward_snapshot(model):
    """复制评分权重，供训练前后精确比较。

    输入
        model 是正式 PEFT RM 或 Tiny 的小型评分模型。
    输出
        返回独立 CPU 张量字典。正式 RM 取 LoRA 与标量头，Tiny 取全部张量。
    """
    if isinstance(model, PeftModel):
        return adapter_snapshot(model, "default")
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters()}


def optimize_ppo(policy, value, reward, examples, pad_id, eos_id, config, device, tokenizer=None):
    """执行完整的采样与更新循环，并验证四个组件的训练状态。

    输入
        policy 持有同初值的 default 和 ref，value 是共享隐藏状态的线性估计头。
        reward 已加载，examples 是限定采样顺序的 Prompt 记录。tokenizer 可用于还原回答。
    输出
        返回 (训练统计, 逐条 rollout)，包含采样分数、长度、更新与冻结证据。
    """
    # --- 步骤一：只把可训练的 Policy LoRA 与 Value 放进 Optimizer ---
    settings = config["training"]
    policy.set_adapter("default", inference_mode=False)
    policy.eval()  # 保持 Dropout 关闭，前向仍在 update_policy 中追踪梯度。
    reward.requires_grad_(False).eval()
    named_policy = [(name, param) for name, param in policy.named_parameters() if param.requires_grad]
    value_params = list(value.parameters())
    policy_before = adapter_snapshot(policy, "default")
    reference = adapter_snapshot(policy, "ref")
    rm_before = reward_snapshot(reward)
    value_before = {name: param.detach().cpu().clone() for name, param in value.named_parameters()}
    if (
        not named_policy or any(".default." not in name for name, _ in named_policy)
        or not all(p.requires_grad for p in value_params)
        or policy_before.keys() != reference.keys()
        or any(not torch.equal(policy_before[k], reference[k]) for k in policy_before)
    ):
        raise RuntimeError("PPO 初始化检查失败")
    optimizer = torch.optim.AdamW([
        {"params": [p for _, p in named_policy], "lr": settings["learning_rate"]},
        {"params": value_params, "lr": settings["value_learning_rate"]},
    ], weight_decay=0.0)

    # --- 步骤二：按固定顺序滚动采样，一批只优化它自己的旧轨迹 ---
    start_time = perf_counter()
    sampler = Random(settings["seed"])
    rows = []
    history = []
    opt_steps = 0
    for start in range(0, len(examples), settings["rollout_batch_size"]):
        batch = examples[start:start + settings["rollout_batch_size"]]
        prompts = [example["prompt_ids"] for example in batch]
        rollout, replies, score, reward_tokens, kl = collect_rollout(
            policy, value, reward, prompts, pad_id, eos_id, config, device,
        )
        logs = update_policy(policy, value, optimizer, rollout, settings, sampler)
        opt_steps += len(logs)
        mask = rollout["action_mask"]
        signed_kl = kl[mask]
        if not history and signed_kl.abs().max().item() > 1e-4:
            raise RuntimeError("同初值 Policy 与 Reference 的初次采样 log ratio 不为零")
        stats = {
            "rollout": len(history) + 1,
            "optimizer_steps": opt_steps,
            "mean_reward": score.mean().item(),
            "mean_shaped_reward": reward_tokens.sum(dim=1).mean().item(),
            "sampled_kl_per_token": signed_kl.mean().item(),
            "kl_k3_per_token": (torch.expm1(-signed_kl) + signed_kl).mean().item(),
            "mean_response_tokens": mean(map(len, replies)),
            **{key: mean(row[key] for row in logs) for key in logs[0]},
        }
        if not all(math.isfinite(v) for v in stats.values()):
            raise RuntimeError("PPO rollout 或更新出现非有限值")
        history.append(stats)
        print(
            f"Rollout {stats['rollout']} | step {opt_steps} | reward {stats['mean_reward']:.4f} | "
            f"KL(k3) {stats['kl_k3_per_token']:.6f} | length {stats['mean_response_tokens']:.1f} | "
            f"policy {stats['policy_loss']:.4f} | value {stats['value_loss']:.4f}",
            flush=True,
        )
        if tokenizer is not None:
            texts = tokenizer.batch_decode(replies, skip_special_tokens=True)
            for ex, response, tokens, reward_score in zip(batch, texts, replies, score.tolist(), strict=True):
                rows.append({
                    "rollout": stats["rollout"], "id": ex["id"], "answer": response,
                    "response_tokens": len(tokens), "ended_with_eos": tokens[-1] == eos_id, "reward": reward_score,
                })

    # --- 步骤三：用实际张量核对 Policy、Value 更新和 Reference、RM 冻结 ---
    policy_after = adapter_snapshot(policy, "default")
    ref_after = adapter_snapshot(policy, "ref")
    rm_after = reward_snapshot(reward)
    changed_policy = sum(not torch.equal(old, policy_after[name]) for name, old in policy_before.items())
    changed_value = sum(not torch.equal(value_before[name], p.detach().cpu()) for name, p in value.named_parameters())
    if (
        not changed_policy or not changed_value
        or any(not torch.equal(before, ref_after[key]) for key, before in reference.items())
        or any(not torch.equal(before, rm_after[key]) for key, before in rm_before.items())
        or any(param.requires_grad or param.grad is not None for param in reward.parameters())
    ):
        raise RuntimeError("PPO 更新检查失败")
    return {
        "optimizer_steps": opt_steps,
        "prompt_count": len(examples),
        "training_seconds": perf_counter() - start_time,
        "checked_policy_tensors": len(policy_before),
        "changed_policy_tensors": changed_policy,
        "changed_value_tensors": changed_value,
        "frozen_reference_tensors": len(reference),
        "frozen_reward_tensors": len(rm_before),
        "history": history,
    }, rows
