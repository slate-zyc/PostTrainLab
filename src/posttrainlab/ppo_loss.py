"""
计算 PPO 的逐 token KL 惩罚、GAE 和剪切目标。

输入
    rollout 保存的旧概率、参考概率、价值、分数和回答掩码，以及当前 Policy 的预测。
输出
    逐 token 奖励和优势，及参与反向传播的 Policy Loss、Value Loss。
"""

import torch


def terminal_rewards(old_logps, ref_logps, scores, mask, kl_coef):
    """把逐步 KL 惩罚和每条回答的终点分数合并。

    输入
        两套 log probability 与 mask 均为 [B, T]。mask 标记实际生成的动作。
        scores 是 [B] 的 RM 分数，kl_coef 缩放采样 log ratio。
    输出
        返回 (逐动作奖励, 采样 log ratio)。Prompt 与补位位置均为零。
    """
    log_ratio = (old_logps - ref_logps).masked_fill(~mask, 0)
    rewards = -kl_coef * log_ratio
    positions = torch.arange(mask.size(1), device=mask.device).expand_as(mask)
    last_action = positions.masked_fill(~mask, -1).amax(dim=1, keepdim=True)
    rewards = rewards.scatter_add(1, last_action, scores.unsqueeze(1))  # RM 分数只加到最后一个有效动作。
    return rewards, log_ratio


def generalized_advantages(rewards, values, mask, gamma, gae_lambda):
    """从每条完整回答末尾反推 GAE 和 Critic 的回报目标。

    输入
        rewards、旧 values、mask 均为 [B, T]。终止处的下一状态价值为零。
        gamma 控制折扣，gae_lambda 控制 TD 误差向前传播的权重。
    输出
        返回 (advantages, returns)，两者的非回答位置均为零。
    """
    advantages = torch.zeros_like(rewards)
    following_value = torch.zeros_like(values[:, 0])
    following_advantage = torch.zeros_like(following_value)
    for step in range(rewards.size(1) - 1, -1, -1):
        active = mask[:, step]
        delta = rewards[:, step] + gamma * following_value - values[:, step]
        following_advantage = (delta + gamma * gae_lambda * following_advantage).masked_fill(~active, 0)
        advantages[:, step] = following_advantage
        following_value = values[:, step].masked_fill(~active, 0)
    return advantages, (advantages + values).masked_fill(~mask, 0)


def clipped_objective(new_logps, old_logps, advantages, values, returns, mask, clip_range):
    """计算当前更新批次的 PPO Policy Loss 和 Value Loss。

    输入
        概率和价值张量均按同一批实际生成动作对齐。mask 排除 Prompt 和 padding。
        clip_range 是概率比裁剪半径。旧概率、优势和回报在 rollout 后冻结。
    输出
        返回 Policy Loss、半均方 Value Loss 和超出剪切区间的比例。
    """
    ratio = (new_logps[mask] - old_logps[mask]).exp()  # π_new / π_old，分母固定为采样时的 Policy。
    advantage = advantages[mask]
    clipped = ratio.clamp(1 - clip_range, 1 + clip_range)
    # L_policy = -mean(min(ratio × A, clip(ratio) × A))，对正负优势都用同一个下界。
    policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    value_loss = 0.5 * (values[mask] - returns[mask]).square().mean()
    clip_fraction = ((ratio - 1).abs() > clip_range).float().mean()
    return policy_loss, value_loss, clip_fraction
