"""
在真实或 Tiny 模型上完成 PPO rollout、奖励塑形和小批次更新。

输入
    同初值的 Policy 和冻结 Reference、评分模型、Value Head、编码后的训练 Prompt 和 PPO 配置。
输出
    更新后的 Policy 与 Value、逐批训练指标、生成轨迹和冻结权重核对结果。
"""

import math
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from peft import PeftModel, set_peft_model_state_dict
from torch.nn.utils.rnn import pad_sequence     # 序列补齐
from transformers import GenerationConfig

from posttrainlab.dpo import adapter_snapshot
from posttrainlab.ppo_loss import clipped_objective, generalized_advantages, terminal_rewards
from posttrainlab.sft_data import TURN_END


def stop_token_ids(tokenizer) -> list[int]:
    """取与同题生成一致的两种停止标记。

    输入
        tokenizer 是 Policy 和 RM 共用的 Qwen 分词器。
    输出
        返回去重后的 ID 列表。首项是 RM 训练使用的回合结束标记。
    """
    turn_end = tokenizer.convert_tokens_to_ids(TURN_END)
    return list(dict.fromkeys([turn_end, tokenizer.eos_token_id]))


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


def pack_responses(
    prompts: list[list[int]], responses: list[list[int]], pad_id: int, device: str,
) -> dict[str, torch.Tensor]:
    """把不同长度的回答转换为可批量前向的序列和动作掩码。

    将不同长度的 Prompt 和 Response 拼接起来，并进行 Padding，最终得到模型可以批量处理的数据。

    输入
        prompts 和 responses 按同一顺序排列，每条至少一个 token。pad_id 用于右补位。
    输出
        返回输入 ID、注意力掩码和因果移位后的回答动作掩码。
    """
    sequences = [torch.tensor(p + r, device=device) for p, r in zip(prompts, responses, strict=True)]
    ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)   # [B, L]  L 为补齐后的最大序列长度
    # Qwen 的 <|endoftext|> 同时用作 padding。根据实际长度区分采样的 EOS 和补位。
    # - 为什么不直接通过 input_ids == pad_id 判断？
    # 因为 Qwen 中可能使用 <|endoftext|> 同时作为 EOS 和 Padding。
    # 真实生成的 EOS 也可能恰好等于 pad_id。
    # 所以不能通过 Token ID 判断一个位置是否为 Padding，而应该通过真实序列长度判断。

    # 计算每条序列的真实长度，确定真实序列在哪里结束
    ends = torch.tensor([len(seq) for seq in sequences], device=device).unsqueeze(1)    # [B, 1]
    # 保存每条 Prompt 的长度，确定回答从哪里开始
    starts = torch.tensor([len(p) for p in prompts], device=device).unsqueeze(1)
    # 生成位置索引
    positions = torch.arange(ids.size(1), device=device)
    # Attention Mask
    attention = positions < ends    # 广播机制
    # action_mask.shape == [B, L-1]
    # action_mask 标记的是被预测的回答 Token，而不是预测它的隐藏状态所在位置。
    action_mask = (attention & (positions >= starts))[:, 1:]  # 目标位置 t+1 对应位置 t 的预测。
    return {"input_ids": ids, "attention_mask": attention, "action_mask": action_mask}


@torch.no_grad()
def sample_responses(
    policy, prompts: list[list[int]], pad_id: int, eos_id: int | list[int], max_new_tokens: int,
    device: str, *, return_logps: bool = False,
) -> list[list[int]] | tuple[list[list[int]], torch.Tensor]:
    """以当前 Policy 原始词表分布采样一批回答。即使用 Policy 生成回答。

    输入
        eos_id 可为单个 ID 或多个终止 ID。return_logps 决定是否保留采样概率。
    输出
        默认返回实际回答 token 列表。训练时额外返回按行拼接的有效动作 logp。
    """
    # --- 步骤一：生成时在左侧补位，让每行最后一列都是有效 Prompt ---
    stops = [eos_id] if isinstance(eos_id, int) else list(eos_id)
    tensors = [torch.tensor(p, device=device) for p in prompts]     # 将每条 Prompt 转成 Tensor。
    padded = pad_sequence(tensors, batch_first=True, padding_value=pad_id, padding_side="left")     # 左侧 Padding
    masks = pad_sequence([torch.ones_like(p) for p in tensors], batch_first=True, padding_side="left")  # 生成对应的 Attention Mask
    # 配置生成参数
    generation = GenerationConfig(
        do_sample=True,
        top_k=0,
        top_p=1.0,  # 训练和旧 log probability 都使用未重加权的分布。
        temperature=1.0,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_id,
        eos_token_id=stops,
        use_cache=True,     # 开启 KV Cache
        return_dict_in_generate=return_logps,
        output_scores=return_logps,  # 是否保存每步词表分数，scores[t] 是 generate 在第 t 步采样使用的词表分数。
    )
    # - 为什么不使用常见的 Top-P、Temperature？
    # 因为 PPO 需要知道实际采样时使用的 Policy 概率分布。
    # 如果生成时使用了额外的概率截断或重加权，那么采样分布就不再是原始 Policy 分布。
    # 这里将这些参数设置为中性值，目的是让训练采样与 Policy 的原始概率分布保持一致。
    generated = policy.generate(input_ids=padded, attention_mask=masks, generation_config=generation)
    # 返回包含生成序列和每一步预测分数的对象 与 直接返回生成序列
    sequences = generated.sequences if return_logps else generated
    tails = sequences[:, padded.size(1):]   # 去掉原来的 Prompt，只保留生成部分。

    # --- 步骤二：只保留第一个停止标记及其之前的动作 ---
    # 把累计终止次数右移一位。即使第一步就生成 EOS，这个动作也会留下。
    # .isin() 判断每个 Token 是否属于停止标记。.cumsum(dim=1) 沿序列维度计算累计和，遇到停止标记后，后续位置都会保持大于 0。
    finished = torch.isin(tails, tails.new_tensor(stops)).cumsum(dim=1)
    # 创建全 True 掩码
    active = torch.ones_like(tails, dtype=torch.bool)
    # 第一个停止 Token 本身保留；停止 Token 后面的内容全部删除。
    active[:, 1:] = finished[:, :-1] == 0
    # 根据有效 Token 数量截取每条回答
    responses = [row[:length] for row, length in zip(tails.tolist(), active.sum(1).tolist(), strict=True)]
    if not return_logps:
        return responses

    # --- 步骤三：从当时的采样分布中取旧策略概率，按序列顺序排列 ---
    # 逐步 gather 避免再拼一份 [B, T, V] 的大词表张量。
    # 从完整词表概率中取出实际生成 Token 对应的概率
    # token[:, None] 用于增加一个维度
    logps = [
        scores.float().log_softmax(-1).gather(1, token[:, None]).squeeze(1)
        for scores, token in zip(generated.scores, tails.unbind(dim=1), strict=True)
    ]   # [B]
    return responses, torch.stack(logps, dim=1)[active]


def action_predictions(policy, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """只对实际回答动作的因果状态投影到词表。

    输入
        policy 当前装载了所需的 Adapter。batch 由 pack_responses 产生。
    输出
        返回 (动作隐藏状态, 完整词表 log probabilities, 真实采样 token 的 logp)。
    """
    mask = batch["action_mask"]     # [B, L-1]
    base = policy.get_base_model()  # 获取底层模型
    # 获取隐藏状态 [B, L, H]
    states = base.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False,
    ).last_hidden_state
    # 去掉最后一个位置。因为最后一个 Token 没有下一个 Token 需要预测。
    # [N, H] N 是所有有效回答 Token 的数量
    selected = states[:, :-1][mask]  # 首个回答 token 的状态来自最后一个 Prompt token。
    # 计算完整词表的对数概率分布 [N, V]
    log_dist = base.get_output_embeddings()(selected).float().log_softmax(dim=-1)
    # 计算实际采样 Token 的概率 [N, 1]
    labels = batch["input_ids"][:, 1:][mask].unsqueeze(-1)
    return selected, log_dist, log_dist.gather(-1, labels).squeeze(-1)


@torch.no_grad()
def score_responses(reward, prompts, responses, pad_id, eos_id, max_length, device) -> torch.Tensor:
    """按此前 RM 的标记与长度口径给每个回答打分。

    输入
        prompts 是已按预算准备好的输入。responses 是采样或再编码的回答。
        eos_id 可以是单个回合结束 ID，或首项为回合结束 ID 的停止列表。
    输出
        返回一条序列一个标量。先给回答保留一个结束标记位置。
    """
    stops = [eos_id] if isinstance(eos_id, int) else list(eos_id)
    answers = []
    for p, r in zip(prompts, responses, strict=True):
        # 寻找第一个停止标记的位置。如果没有停止标记，end = len(r)
        end = next((i for i, token in enumerate(r) if token in stops), len(r))
        # 计算回答长度预算。减 1 是需要给结束标记预留一个位置。
        body_limit = max_length - len(p) - 1
        if body_limit < 0:
            raise ValueError("RM 输入超出长度预算，无法容纳回合结束标记")
        # 评分统一使用 <|im_end|>。长度截断时补的标记仅供 RM 使用，不参与 Policy 更新。
        # 去掉原回答中的停止标记及其后面的内容。在末尾统一添加结束标记 stops[0]，因为 RM 训练时使用的是统一的回合结束标记。
        # 即使回答因为最大长度被截断，也会补上这个标记。这个补充的结束标记只用于 Reward Model 评分，不参与 Policy 更新。
        answers.append(r[:min(end, body_limit)] + [stops[0]])
    batch = pack_responses(prompts, answers, pad_id, device)
    return reward(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, 0].float()    # 每条完整回答对应一个标量分数。


@torch.no_grad()
def collect_rollout(
    policy, value, reward, prompts: list[list[int]], pad_id: int, eos_id: int | list[int], config: dict, device: str,
) -> tuple[dict, list[list[int]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """在更新前固定旧 Policy、Reference、Value 和塑形奖励。

    输入
        四个组件和一批训练 Prompt，config 含采样长度、GAE 与 KL 参数。
    输出
        返回训练批次、实际回答 token、RM 分数、逐步奖励及旧策略相对 Reference 的 log ratio。
        批次中的 sampling_logps 来自逐步生成，old_logps 来自更新前的整段重放。
    """
    settings = config["training"]
    # --- 步骤一：用这一轮更新前的 Policy 采样，并按实际 token 对齐 ---
    responses, sampled_logps = sample_responses(
        policy, prompts, pad_id, eos_id, settings["max_new_tokens"], device, return_logps=True,
    )
    batch = pack_responses(prompts, responses, pad_id, device)
    mask = batch["action_mask"]
    # 后面计算得到的概率和价值是一维的，后续通过 masked_scatter 把一维结果重新放回对应的位置(广播)
    zeros = torch.zeros_like(mask, dtype=torch.float32)
    state, distribution, replay_logps = action_predictions(policy, batch)
    del distribution  # Value 只需要隐藏状态，及时释放完整词表分布。
    # 采样用 KV Cache，优化用整段前向。固定更新前的重放概率作为分母，避免把两条
    # 计算路径的 BF16 舍入差异算作策略更新，生成时真实抽到的概率单独用于核查。
    # 使用重放概率作为 PPO 的旧策略概率
    old_logps = zeros.masked_scatter(mask, replay_logps)
    # 旧 Value
    old_values = zeros.masked_scatter(mask, value(state.float()).squeeze(-1))

    # --- 步骤二：切换同一 Base 上的冻结 SFT Adapter，再恢复可训练分支 ---
    policy.set_adapter("ref", inference_mode=True)
    try:
        ref_logp = action_predictions(policy, batch)[2]
    finally:
        policy.set_adapter("default", inference_mode=False)
    # 将参考概率恢复成二维矩阵
    ref_logps = zeros.masked_scatter(mask, ref_logp)
    # Reward Model 评分
    scores = score_responses(reward, prompts, responses, pad_id, eos_id, config["data"]["max_length"], device)

    # --- 步骤三：计算 GAE，整批归一化实际动作的优势 ---
    # rewards 是即时奖励，即 KL 惩罚，只有最后一个动作额外获得 RM 分数
    rewards, logratios = terminal_rewards(old_logps, ref_logps, scores, mask, settings["kl_coef"])
    advantages, returns = generalized_advantages(rewards, old_values, mask, settings["gamma"], settings["gae_lambda"])
    sampled = advantages[mask]  # [N]
    # 单动作没有可估计的方差，保留它的原始优势，避免减均值后学习信号变成零。
    normalized = sampled
    if sampled.numel() > 1:     # 避免单个动作归一化后直接变成 0，丢失学习信号
        # 归一化
        # unbiased=False 使用总体标准差，而不是无偏样本标准差。
        # clamp_min(1e-8) 防止标准差为 0 时出现除零问题。
        # - 为什么需要归一化？
        # 因为不同 Rollout 中 Advantage 的数值范围可能差异很大。
        # 归一化可以让 Policy 更新更加稳定。
        normalized = (sampled - sampled.mean()) / sampled.std(unbiased=False).clamp_min(1e-8)
    batch.update(
        old_logps=old_logps,
        sampling_logps=zeros.masked_scatter(mask, sampled_logps),
        advantages=zeros.masked_scatter(mask, normalized),
        returns=returns,
    )
    return batch, responses, scores, rewards, logratios


def update_policy(policy, value, optimizer, rollout, settings, sampler: Random) -> list[dict]:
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
            batch = {key: tensor[row_ids] for key, tensor in rollout.items()}
            mask = batch["action_mask"]
            state, log_dist, logp = action_predictions(policy, batch)
            zeros = torch.zeros_like(mask, dtype=torch.float32)
            predicted_values = zeros.masked_scatter(mask, value(state.float()).squeeze(-1))
            policy_loss, value_loss, clip_fraction = clipped_objective(
                zeros.masked_scatter(mask, logp), batch["old_logps"], batch["advantages"],
                predicted_values, batch["returns"], mask, settings["clip_range"],
            )
            entropy = -(log_dist.exp() * log_dist).sum(dim=-1).mean()
            # 最小化策略与价值误差，并用熵奖励保留探索。和 Reference 的 KL 惩罚已计入回报。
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


def reward_snapshot(model) -> dict[str, torch.Tensor]:
    """复制评分权重，供训练前后精确比较。

    输入
        model 是正式 PEFT RM 或 Tiny 的小型评分模型。
    输出
        返回独立 CPU 张量字典。正式 RM 取 LoRA 与标量头，Tiny 取全部张量。
    """
    if isinstance(model, PeftModel):
        return adapter_snapshot(model, "default")
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters()}


def save_ppo_checkpoint(path: Path, policy, value, optimizer, sampler: Random, progress: dict, device: str) -> None:
    """在一批 rollout 全部更新完成后保存可恢复的训练状态。

    输入
        path 指定检查点文件，progress 含配置、样本顺序、历史指标和已完成的轨迹。
        其余参数提供当前 Policy、Value、优化器和采样随机状态。
    输出
        返回 None。先写临时文件，再用完整的新检查点替换旧文件。
    """
    checkpoint = {
        **progress,
        "policy": adapter_snapshot(policy, "default"),
        "value": value.state_dict(),
        "optimizer": optimizer.state_dict(),
        "sampler": sampler.getstate(),  # 控制每轮 mini-batch 的洗牌顺序。
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # 临时文件与目标在同一目录，多个写入者也各自持有独立的临时文件。
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def optimize_ppo(
    policy, value, reward, examples, pad_id, eos_id, config, device, tokenizer=None,
    *, checkpoint_file: Path | None = None, resume: bool = False,
) -> tuple[dict, list[dict]]:
    """执行完整的采样与更新循环，并验证四个组件的训练状态。

    输入
        policy 持有同初值的 default 和 ref，value 是共享隐藏状态的线性估计头。
        reward 已加载，examples 是固定顺序的 Prompt 记录。tokenizer 可用于还原回答。
        checkpoint_file 可指定滚动检查点，resume 表示从该文件的下一批继续。
    输出
        返回 (训练统计, 逐条 rollout)，包含采样分数、长度、更新与冻结证据。
    """
    # --- 步骤一：只把可训练的 Policy LoRA 与 Value 放进 Optimizer ---
    settings = config["training"]
    stops = [eos_id] if isinstance(eos_id, int) else list(eos_id)
    if min(settings["ppo_epochs"], settings["rollout_batch_size"], settings["minibatch_size"]) < 1:
        raise ValueError("PPO 轮数、采样批量和更新批量都必须为正数")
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

    # --- 步骤二：按已完成的 Prompt 数恢复，Reference 仍是原始 SFT ---
    sampler = Random(settings["seed"])
    rows = []
    history = []
    opt_steps = 0
    completed = 0
    elapsed = 0.0
    if resume:
        if checkpoint_file is None:
            raise ValueError("续训需要指定 PPO 检查点文件")
        saved = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
        if saved["config"] != config or saved["examples"] != examples or saved["device"] != device:
            raise ValueError("续训需要相同的 PPO 配置、Prompt 与设备类型")
        if saved["stops"] != stops or saved["pad_id"] != pad_id:
            raise ValueError("续训的停止或补位标记发生变化")
        # 即使目录名相同，SFT 和 RM 也可能已被另一次训练覆盖。
        for name, current in (("reference", reference), ("reward", rm_before)):
            original = saved[name]
            if original.keys() != current.keys() or any(not torch.equal(original[k], v) for k, v in current.items()):
                raise ValueError(f"续训依赖的 {name} 权重与检查点不符")
        set_peft_model_state_dict(policy, saved["policy"], adapter_name="default")
        value.load_state_dict(saved["value"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler.setstate(saved["sampler"])
        torch.set_rng_state(saved["cpu_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        history, rows = saved["history"], saved["rows"]
        completed, elapsed = saved["completed"], saved["elapsed"]
        opt_steps = history[-1]["optimizer_steps"]

    # --- 步骤三：按固定顺序滚动采样，一批只优化它自己的旧轨迹 ---
    start_time = perf_counter()
    for start in range(completed, len(examples), settings["rollout_batch_size"]):
        batch = examples[start:start + settings["rollout_batch_size"]]
        prompts = [example["prompt_ids"] for example in batch]
        rollout, replies, score, reward_tokens, kl = collect_rollout(
            policy, value, reward, prompts, pad_id, eos_id, config, device,
        )
        mask = rollout["action_mask"]
        signed_kl = kl[mask]
        # 生成用左补位与 KV Cache，重放用右补位。验证初始权重时让两套模型走相同的重放路径。
        if not history and signed_kl.abs().max().item() > 1e-4:
            raise RuntimeError("相同权重在初始 rollout 上的 KL 应接近零")
        sample_gap = (rollout.pop("sampling_logps")[mask] - rollout["old_logps"][mask]).abs()
        logs = update_policy(policy, value, optimizer, rollout, settings, sampler)
        opt_steps += len(logs)
        stopped = [tokens[-1] in stops for tokens in replies]
        stats = {
            "rollout": len(history) + 1,
            "optimizer_steps": opt_steps,
            "mean_reward": score.mean().item(),
            "mean_shaped_reward": reward_tokens.sum(dim=1).mean().item(),
            "sampled_kl_per_token": signed_kl.mean().item(),
            "kl_k3_per_token": (torch.expm1(-signed_kl) + signed_kl).mean().item(),
            "mean_response_tokens": mean(map(len, replies)),
            "eos_count": sum(stopped),
            "length_limit_count": len(stopped) - sum(stopped),
            "mean_sampling_logp_gap": sample_gap.mean().item(),  # 比较生成与重放的数值差，独立于 KL 指标。
            "max_sampling_logp_gap": sample_gap.max().item(),
            **{key: mean(row[key] for row in logs) for key in logs[0]},
        }
        if not all(math.isfinite(v) for v in stats.values()):
            raise RuntimeError("PPO rollout 或更新出现非有限值")
        history.append(stats)
        print(
            f"Rollout {stats['rollout']} | step {opt_steps} | reward {stats['mean_reward']:.4f} | "
            f"KL(k3) {stats['kl_k3_per_token']:.6f} | length {stats['mean_response_tokens']:.1f} | "
            f"EOS {sum(stopped)}/{len(replies)} | policy {stats['policy_loss']:.4f} | value {stats['value_loss']:.4f}",
            flush=True,
        )
        texts = tokenizer.batch_decode(replies, skip_special_tokens=True) if tokenizer is not None else [None] * len(replies)
        for ex, text, tokens, ended, rm_score in zip(batch, texts, replies, stopped, score.tolist(), strict=True):
            rows.append({
                "rollout": stats["rollout"], "id": ex["id"], "answer": text,
                "response_ids": tokens, "response_tokens": len(tokens), "reward": rm_score,
                "ended_with_eos": ended, "stop_reason": "eos" if ended else "length",
                "stop_token_id": tokens[-1] if ended else None,
                "prompt_tokens": len(ex["prompt_ids"]),
                "original_prompt_tokens": ex.get("original_prompt_tokens", len(ex["prompt_ids"])),
            })
        if checkpoint_file is not None:
            progress = {
                "config": config, "examples": examples, "device": device, "stops": stops, "pad_id": pad_id,
                "reference": reference, "reward": rm_before,
                "completed": start + len(batch), "elapsed": elapsed + perf_counter() - start_time,
                "history": history, "rows": rows,
            }
            save_ppo_checkpoint(checkpoint_file, policy, value, optimizer, sampler, progress, device)

    # --- 步骤四：用实际张量核对 Policy、Value 更新和 Reference、RM 冻结 ---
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
        "training_seconds": elapsed + perf_counter() - start_time,
        "eos_count": sum(row["ended_with_eos"] for row in rows),
        "length_limit_count": sum(not row["ended_with_eos"] for row in rows),
        "length_limit_rate": mean(not row["ended_with_eos"] for row in rows),
        "checked_policy_tensors": len(policy_before),
        "changed_policy_tensors": changed_policy,
        "changed_value_tensors": changed_value,
        "frozen_reference_tensors": len(reference),
        "frozen_reward_tensors": len(rm_before),
        "history": history,
    }, rows
