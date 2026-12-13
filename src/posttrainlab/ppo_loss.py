"""
计算 PPO 的逐 token KL 惩罚、GAE 和剪切目标。

输入
    rollout 保存的旧概率、参考概率、价值、分数和回答掩码，以及当前 Policy 的预测。
输出
    逐 token 奖励和优势，及参与反向传播的 Policy Loss、Value Loss。
"""

import torch


# 计算逐 token 奖励
def terminal_rewards(
    old_logps: torch.Tensor, ref_logps: torch.Tensor, scores: torch.Tensor,
    mask: torch.Tensor, kl_coef: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把逐步 KL 惩罚和每条回答的终点分数合并。

    这个函数主要做两件事：
        1. 计算 Policy 与 Reference Model 之间的 KL 惩罚。
        2. 将 Reward Model 对完整回答的评分加到最后一个有效 Token 上。
           - 如果 mask 包含 EOS，那么评分加在 EOS 上；如果不包含 EOS，就加在最后一个有效内容 Token 上。

    输入
        两套 log probability 与 mask 均为 [B, T]。mask 标记实际生成的动作。
        scores 是 [B] 的 RM 分数，kl_coef 缩放采样 log ratio。
    输出
        返回 (逐动作奖励, 采样 log ratio)。Prompt 与补位位置均为零。
    """
    # --- 步骤一：按动作计算 KL 惩罚 ---
    # 每个采样动作的 log ratio 可正可负，在旧 Policy 分布下取期望才是 KL。
    log_ratio = (old_logps - ref_logps).masked_fill(~mask, 0)   # [B, T]
    rewards = -kl_coef * log_ratio

    # --- 步骤二：定位各自的最后一个动作，再加一次完整回答的评分 ---
    # mask 包含前面的 Prompt 空位，最后动作的位置不能直接用回答长度减一计算。
    positions = torch.arange(mask.size(1), device=mask.device).expand_as(mask)  # .expand_as(mask): 将其扩展到与 mask 相同的形状。
    # 每条回答最后一个有效 Token 的位置（直接根据 mask 找最后一个有效动作）
    last_action = positions.masked_fill(~mask, -1).amax(dim=1, keepdim=True)    # [B, 1]  amax 表示求最大值，keepdim=True 表示保留被压缩的维度。
    # 将 Reward Model 的评分加到最后一个 Token
    # scores.unsqueeze(1) --> [B, 1]
    # .scatter_add: 根据指定的位置，将对应的数值累加到目标张量中。
    rewards = rewards.scatter_add(1, last_action, scores.unsqueeze(1))  # RM 分数只加到最后一个有效动作。
    return rewards, log_ratio   # 形状均为 [B,T]


# 计算 GAE
def generalized_advantages(
    rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, gamma: float, gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从每条完整回答末尾反推 GAE 和 Critic 的回报目标。

    这个函数负责：
        1. 根据奖励和 Critic 的价值估计计算 Advantage。
        2. 根据 Advantage 计算 Critic 的训练目标 Returns。

    输入
        rewards、旧 values、mask 均为 [B, T]。终止处的下一状态价值为零。
        - 这里不是直接使用 Reward Model 的评分，而是使用 KL 惩罚与 RM 评分合并后的逐 Token 奖励。
        - 这个函数的 values 是 Rollout 阶段保存的旧 Critic (Value Model) 预测值
        gamma 控制折扣，gae_lambda 控制 TD 误差向前传播的权重。
    输出
        返回 (advantages, returns)，两者的非回答位置均为零。
    """
    # --- 步骤一：从序列右端开始。EOS 或本实验的有限长度终点之后，后续回报为零 ---
    advantages = torch.zeros_like(rewards)  # 初始化 [B, T]，后面会逐个位置填入计算好的 Advantage
    # 当回答生成结束后，不再有下一状态的价值。即 V(S_{T+1})=0
    following_value = torch.zeros_like(values[:, 0])    # [B]
    # 保存下一时间步已经计算完成的 Advantage，因为 GAE 采用从后向前的递推计算。
    following_advantage = torch.zeros_like(following_value)  # [B]
    # --- 步骤二：逐步向前传播 TD 误差，阻断 Prompt 和 padding 的影响 ---
    # TD error: δ_t = r_t + γ × V_old(s_{t+1}) − V_old(s_t)
    # GAE: A_t = δ_t + γ × λ × A_{t+1}
    # Critic 的目标为 A_t + V_old(s_t)（Q 的估计，A = Q - V）

    # 从右向左计算 GAE
    for step in range(rewards.size(1) - 1, -1, -1):
        # 取出当前时间步所有样本的有效动作掩码
        active = mask[:, step]
        # 计算 TD Error
        delta = rewards[:, step] + gamma * following_value - values[:, step]
        # 递推计算 GAE
        following_advantage = (delta + gamma * gae_lambda * following_advantage).masked_fill(~active, 0)
        advantages[:, step] = following_advantage   # 将刚刚计算出来的 Advantage 存入对应的位置
        # 更新下一时间步的价值: 将当前时间步的价值保存起来，供下一轮反向循环使用
        following_value = values[:, step].masked_fill(~active, 0)
    return advantages, (advantages + values).masked_fill(~mask, 0)


# 计算 PPO 损失
def clipped_objective(
    new_logps: torch.Tensor, old_logps: torch.Tensor, advantages: torch.Tensor,
    values: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor, clip_range: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算当前更新批次的 PPO Policy Loss 和 Value Loss。

    输入
        概率和价值张量均按同一批实际生成动作对齐。mask 排除 Prompt 和 padding。
        - 前一个函数中的 values 是旧 Critic 在 Rollout 阶段保存的价值。
        - 当前函数中的 values 应当是当前正在更新的 Critic 所预测的价值
        returns 为 GAE 得到的价值训练目标
        clip_range 是概率比裁剪半径。旧概率、优势和回报在 rollout 后冻结。
    输出
        返回 Policy Loss、半均方 Value Loss 和超出剪切区间的比例。
    """
    # --- 步骤一：只在回答动作上比较更新前后的 Policy ---
    # 布尔索引会将选中的元素展开成一维张量
    # 策略概率比率
    ratio = (new_logps[mask] - old_logps[mask]).exp()  # π_new / π_old，分母在整个 rollout 内固定。
    advantage = advantages[mask]    # ratio.shape == advantage.shape == [N], 其中 N 是整个 Batch 中有效动作 Token 的总数量
    clipped = ratio.clamp(1 - clip_range, 1 + clip_range)
    # L_policy = -mean(min(ratio × A, clip(ratio) × A))，对正负优势都用同一个下界。
    policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    # --- 步骤二：回归未做优势归一化的回报，同时统计超出剪切范围的动作比例 ---
    # Critic 的训练目标
    value_loss = 0.5 * (values[mask] - returns[mask]).square().mean()
    # 超出剪切范围的动作比例
    clip_fraction = ((ratio - 1).abs() > clip_range).float().mean()
    return policy_loss, value_loss, clip_fraction
