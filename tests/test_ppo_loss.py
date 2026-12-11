"""
核对 PPO 端到端流程中容易出现位置错位的计算。

输入
    简短 token、掩码与可手算的概率和价值。
输出
    unittest 对动作位置、终点奖励、GAE 和剪切目标的检查结果。
"""

import unittest

import torch

from posttrainlab.ppo import pack_responses
from posttrainlab.ppo_loss import clipped_objective, generalized_advantages, terminal_rewards


class PPOTest(unittest.TestCase):
    """在两条变长回答和少量数值上检查训练目标。"""

    def test_actions_begin_at_last_prompt_state(self):
        """检查 Prompt、回答和 padding 的因果对齐。

        输入
            两条 Prompt 与两条带结束标记的回答。
        输出
            断言首个回答由 Prompt 的最后状态预测，补位从掩码中排除。
        """
        batch = pack_responses([[3, 4], [8]], [[6, 2], [2]], pad_id=0, device="cpu")
        self.assertEqual(batch["input_ids"].tolist(), [[3, 4, 6, 2], [8, 2, 0, 0]])
        self.assertEqual(batch["attention_mask"].tolist(), [[True, True, True, True], [True, True, False, False]])
        self.assertEqual(batch["action_mask"].tolist(), [[False, True, True], [True, False, False]])

    def test_reward_goes_to_each_terminal_action(self):
        """检查变长序列的终点分数分配。

        输入
            两条终止位置不同的回答，分数分别为 3 与 4。
        输出
            断言终点分数各自只加一次，普通动作只承受采样 KL 惩罚。
        """
        mask = torch.tensor([[False, True, True], [True, False, False]])
        old = torch.tensor([[9.0, 0.4, 0.2], [-0.2, 9.0, 9.0]])
        rewards, ratio = terminal_rewards(old, torch.zeros_like(old), torch.tensor([3.0, 4.0]), mask, 0.1)
        torch.testing.assert_close(ratio, torch.tensor([[0.0, 0.4, 0.2], [-0.2, 0.0, 0.0]]))
        torch.testing.assert_close(rewards, torch.tensor([[0.0, -0.04, 2.98], [4.02, 0.0, 0.0]]))

    def test_gae_propagates_only_inside_response(self):
        """检查 GAE 递推在非回答位置和终止处清零。

        输入
            各含两个动作的回答，未参与计算的价值位置故意放入 100。
        输出
            断言手算优势和回报与向后递推一致。
        """
        rewards = torch.tensor([[0.0, 0.0, 4.0, 0.0], [0.0, 3.0, 0.0, 0.0]])
        values = torch.tensor([[100.0, 1.0, 2.0, 100.0], [2.0, 1.0, 100.0, 100.0]])
        mask = torch.tensor([[False, True, True, False], [True, True, False, False]])
        advantages, returns = generalized_advantages(rewards, values, mask, 0.5, 0.5)
        torch.testing.assert_close(advantages, torch.tensor([[0.0, 0.5, 2.0, 0.0], [-1.0, 2.0, 0.0, 0.0]]))
        torch.testing.assert_close(returns, torch.tensor([[0.0, 1.5, 4.0, 0.0], [1.0, 3.0, 0.0, 0.0]]))

    def test_clipping_uses_correct_boundary_for_signed_advantage(self):
        """检查剪切目标对正优势和负优势的方向。

        输入
            比值为 1.5、0.5、0.9，优势依次为 2、-2、1，最后一格为补位。
        输出
            断言前两项按对应边界裁剪，第三项保留，补位不给梯度。
        """
        new = torch.tensor([[1.5, 0.5, 0.9, 0.1]]).log().requires_grad_()
        old = torch.zeros_like(new)
        advantages = torch.tensor([[2.0, -2.0, 1.0, 0.0]])
        values = torch.tensor([[1.0, 0.0, 1.0, 100.0]], requires_grad=True)
        returns = torch.tensor([[0.0, 2.0, 1.0, 0.0]])
        mask = torch.tensor([[True, True, True, False]])
        policy, value, fraction = clipped_objective(new, old, advantages, values, returns, mask, 0.2)
        torch.testing.assert_close(policy, torch.tensor(-(2.4 - 1.6 + 0.9) / 3))
        torch.testing.assert_close(value, torch.tensor(5 / 6))
        torch.testing.assert_close(fraction, torch.tensor(2 / 3))
        (policy + value).backward()
        self.assertEqual(new.grad[0, 3].item(), 0.0)
        self.assertEqual(values.grad[0, 3].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
