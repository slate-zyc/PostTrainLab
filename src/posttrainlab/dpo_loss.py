"""
演示 DPO 的答案序列对数概率和成对损失，供数值核对与独立评测使用。

输入
    因果语言模型的 logits、输入 token、答案掩码，以及 Policy 和 Reference 的序列分数。
输出
    每条答案的 log probability、隐式奖励以及每对样本的 DPO 损失。
"""

import torch
from torch.nn import functional as F


def completion_log_probs(
    logits: torch.Tensor, input_ids: torch.Tensor, completion_mask: torch.Tensor,
) -> torch.Tensor:
    """把答案 token 的条件对数概率按序列求和。

    计算公式
        π_θ(y|x) = ∏_{t=1}^{T} π_θ(y_t|x,y_{<t})
        两边取对数：
        log π_θ(y|x) = Σ_{t=1}^{T} log π_θ(y_t|x,y_{<t})
        - x：Prompt，即用户输入及其上下文。
        - y：Completion，即模型回答。
        - π_θ：语言模型，可以是 Policy Model，也可以是 Reference Model。

    输入
        logits 形状为 [B, L, V]，input_ids 和 completion_mask 形状为 [B, L]。
        completion_mask 在实际答案 token 处为 1，在 Prompt 和 padding 处为 0。
        注意：completion_mask 与 attention_mask 是两个不同的概念。区别在于
        Prompt 虽然不参与序列对数概率的求和 (completion_mask)，但是模型预测回答时仍然需要关注 Prompt (attention_mask)。
        - B：Batch Size，批次中的序列数量。
        - L：Sequence Length，序列长度。
        - V：Vocabulary Size，词表大小。
    输出
        返回形状为 [B] 的 FP32 张量。答案结束标记按掩码纳入。
    """
    # --- 步骤一：位置 t 的 logits 预测位置 t+1 的 token ---
    # 预测下一个 token，所以最后一个 logits 没有对应的下一个真实 token。
    # 第一个 logits 预测第二个真实 token，第一个真实 token 也无法被预测。
    shifted = logits[:, :-1].float()
    targets = input_ids[:, 1:]
    mask = completion_mask[:, 1:].bool()

    # --- 步骤二：从词表分布取实际 token 的概率，再排除 Prompt 和 padding ---
    log_probs = shifted.log_softmax(dim=-1)
    # selected 中保存的就是模型对每个位置真实 token 的条件对数概率
    selected = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # torch.gather() 要求输入张量与索引张量具有相同的维度数量
    # ~mask：对布尔掩码取反，因为 masked_fill() 会填充掩码中为 True 的位置，所以这里需要取反。
    return selected.masked_fill(~mask, 0).sum(dim=-1)  # 整段答案求和，保持 DPO 比值的序列口径。


def dpo_loss(
    policy_logps: torch.Tensor, reference_logps: torch.Tensor, beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用 Policy 相对冻结 Reference 的变化计算标准 Sigmoid DPO 损失。

    输入
        两个张量均为 [B, 2]，第一列是 Chosen，第二列是 Rejected。
        beta 缩放两个分支的对数概率比。
    输出
        返回 (逐对损失, 两列隐式奖励)。Reference 分数与梯度图分离。
    """
    # 对同一 Prompt x，令 Δ(y) = log π_policy(y | x) − log π_ref(y | x)。
    # 单对损失 = −log σ(β × [Δ(y_chosen) − Δ(y_rejected)])。
    # 这里保留每对的损失，训练和评测再按偏好对取平均。

    # .detach(): DPO 中的 Reference Model 是固定的参考模型，不参与训练，因此需要阻止梯度通过 Reference 分支传播。
    rewards = beta * (policy_logps.float() - reference_logps.detach().float())
    margin = rewards[:, 0] - rewards[:, 1]
    return -F.logsigmoid(margin), rewards  # 同一 Prompt 的共同项在两侧相减时消去。
