"""
验证 DPO 的因果移位、掩码、成对损失和独立评测的分块计算。

输入
    人工构造的 token、logits 和小型随机 Qwen 模型。
输出
    unittest 核对结果。所有测试在 CPU 上完成。
"""

import math
import unittest

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM
from trl.trainer.dpo_trainer import DataCollatorForPreference

from posttrainlab.dpo import to_dpo_pair
from posttrainlab.dpo_eval import score_dpo_batch
from posttrainlab.dpo_loss import completion_log_probs, dpo_loss


class DPOTest(unittest.TestCase):
    """将关键张量与可单独核对的计算对应。"""

    def test_causal_shift_and_completion_mask(self) -> None:
        """核对首个答案 token 的预测位置及答案求和口径。

        输入
            两个 Prompt token、两个 Completion token 和一个 padding。
        输出
            断言只汇总前一位置 logits 对两个答案 token 的预测结果。
        """
        logits = torch.arange(20, dtype=torch.float32).reshape(1, 5, 4)
        ids = torch.tensor([[3, 2, 1, 3, 0]])
        mask = torch.tensor([[0, 0, 1, 1, 0]])
        actual = completion_log_probs(logits, ids, mask)
        expected = logits[0, 1].log_softmax(dim=-1)[1] + logits[0, 2].log_softmax(dim=-1)[3]
        torch.testing.assert_close(actual, expected.unsqueeze(0))
        logits[:, [0, 3, 4]] += torch.tensor([0, 1, 5, 10])  # 只改变预测 Prompt 和 padding 的位置。
        torch.testing.assert_close(completion_log_probs(logits, ids, mask), actual)

    def test_dpo_loss_references_and_order(self) -> None:
        """对照二元交叉熵，核对同初值、对调分支和梯度。

        输入
            两对序列 log probability，第二对的 Policy 与 Reference 完全相同。
        输出
            断言损失等价、对调顺序后分差翻转，并确认 Reference 梯度为空。
        """
        policy = torch.tensor([[-3.0, -5.0], [-4.0, -8.0]], requires_grad=True)
        reference = torch.tensor([[-4.0, -4.0], [-4.0, -8.0]], requires_grad=True)
        losses, rewards = dpo_loss(policy, reference, 0.2)
        margin = torch.tensor([0.4, 0.0])
        expected = F.binary_cross_entropy_with_logits(margin, torch.ones(2), reduction="none")
        torch.testing.assert_close(losses, expected)
        self.assertAlmostEqual(losses[1].item(), math.log(2), places=6)
        swapped, swapped_rewards = dpo_loss(policy.flip(1), reference.flip(1), 0.2)
        torch.testing.assert_close(swapped - losses, margin)
        torch.testing.assert_close(swapped_rewards, rewards.flip(1))
        losses.sum().backward()
        self.assertIsNone(reference.grad)
        self.assertLess(policy.grad[0, 0].item(), 0)
        self.assertGreater(policy.grad[0, 1].item(), 0)

    def test_collator_shares_prefix_and_masks_padding(self) -> None:
        """核对项目预编码数据进入 TRL 时的批次布局。

        输入
            同一 Prompt 开头和长度不同的两份答案，0 是 padding ID。
        输出
            断言两侧共用 Prompt，补位和 Prompt 都没有答案标签。
        """
        pair = to_dpo_pair({"id": "test", "prompt_tokens": 2, "chosen_input_ids": [1, 2, 4, 6], "rejected_input_ids": [1, 2, 6]})
        batch = DataCollatorForPreference(pad_token_id=0)([pair])
        self.assertEqual(batch["input_ids"].tolist(), [[1, 2, 4, 6], [1, 2, 6, 0]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        self.assertEqual(batch["completion_mask"].tolist(), [[0, 0, 1, 1], [0, 0, 1, 0]])

    def test_chunked_log_probs_and_kl_match_full_logits(self) -> None:
        """核对独立评测的分块方式与完整词表计算。

        输入
            小型 Qwen 上两套 LoRA、两对长度不同的偏好序列，投影块最多含 3 个 token。
        输出
            断言 Policy 和 Reference 的序列 logp、KL 和 token 数均与直接计算一致。
        """
        # --- 步骤一：构造同一个 Base 上有不同增量的两个 Adapter ---
        torch.manual_seed(42)
        base = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=24, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=6,
        ))
        lora = LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM)
        model = get_peft_model(base, lora)
        model.add_adapter("policy", lora)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B.policy" in name:
                    param.fill_(0.2)
        model.eval()
        pairs = [
            {"prompt_ids": [1, 2], "chosen_ids": [4, 6], "rejected_ids": [3, 5, 6]},
            {"prompt_ids": [1], "chosen_ids": [5, 6], "rejected_ids": [3, 6]},
        ]
        batch = DataCollatorForPreference(pad_token_id=0)(pairs)
        actual = score_dpo_batch(model, batch, projection_chunk=3)

        # --- 步骤二：独立取两套完整 logits，直接计算整词表结果 ---
        logits = []
        with torch.no_grad():
            for name in ("policy", "default"):
                model.set_adapter(name, inference_mode=True)
                logits.append(model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits)
        ids, mask = batch["input_ids"], batch["completion_mask"]
        for logit, logp in zip(logits, actual[:2], strict=True):
            torch.testing.assert_close(completion_log_probs(logit, ids, mask), logp)
        policy, reference = [item[:, :-1].log_softmax(dim=-1) for item in logits]
        kl = (policy.exp() * (policy - reference)).sum(dim=-1)
        torch.testing.assert_close((kl * mask[:, 1:]).sum(dim=1), actual[2], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(mask.sum(dim=1), actual[3])


if __name__ == "__main__":
    unittest.main()
