"""验证评分分支的排列、截断、排序损失和梯度累积计数。

输入
    固定版本的 Qwen Tokenizer，以及人工构造的对话和分数。
输出
    unittest 测试结果。
"""

import math
import unittest
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from posttrainlab.data.sources import PROJECT_DIR, read_yaml

from posttrainlab.reward import bradley_terry_loss, compute_reward_loss, compute_reward_metrics, pair_scores
from posttrainlab.reward_data import TURN_END, collate_reward_pairs, encode_reward_pair


class RewardLossTest(unittest.TestCase):
    """用可手算的两对分数验证训练和评测使用同一种排列方式。"""

    def test_pair_order_and_swapped_preferences(self) -> None:
        """检查分支交换后的损失和梯度。

        输入
            两对标量分数，其中一对分差为 2，另一对同分。
        输出
            断言分差方向翻转后损失按预期变化，且梯度鼓励提高原 Chosen 的分数。
        """
        # --- 步骤一：模拟一次前向，张量前半是 Chosen，后半是 Rejected ---
        logits = torch.tensor([[2.0], [-1.0], [0.0], [-1.0]], requires_grad=True)
        scores = pair_scores(logits)
        torch.testing.assert_close(scores, torch.tensor([[2.0, 0.0], [-1.0, -1.0]]))

        # --- 步骤二：交换两列代表交换胜者和败者，同分的损失保持 ln(2) ---
        loss = bradley_terry_loss(scores)
        swapped = bradley_terry_loss(scores.flip(1))
        torch.testing.assert_close(swapped - loss, torch.tensor([2.0, 0.0]))
        self.assertAlmostEqual(loss[1].item(), math.log(2), places=6)
        # 胜者始终排在批次前半。交换两组分数后，标签仍是每对一个零，供 Trainer 计数。
        labels = torch.zeros(2, dtype=torch.long)
        swapped_logits = torch.cat((logits[2:], logits[:2]))
        torch.testing.assert_close(
            compute_reward_loss(SimpleNamespace(logits=swapped_logits), labels),
            swapped.mean(),
        )

        # --- 步骤三：下降方向应抬高原 Chosen 的分数，压低对应 Rejected ---
        loss.sum().backward()
        self.assertLess(logits.grad[0, 0].item(), 0.0)
        self.assertGreater(logits.grad[2, 0].item(), 0.0)

    def test_gradient_accumulation_counts_preference_pairs(self) -> None:
        """检查梯度累积时按偏好对数归一化。

        输入
            同样两对分数，分别作为一个整批和两个微批输入。
        输出
            断言两个微批按窗口总对数计算的损失之和等于整批损失。
        """
        logits = torch.tensor([[2.0], [-1.0], [0.0], [-1.0]])
        labels = torch.zeros(2, dtype=torch.long)
        full_batch = compute_reward_loss(SimpleNamespace(logits=logits), labels)
        first_pair = compute_reward_loss(SimpleNamespace(logits=logits[[0, 2]]), labels[:1], num_items_in_batch=2)
        last_pair = compute_reward_loss(SimpleNamespace(logits=logits[[1, 3]]), labels[1:], num_items_in_batch=2)
        torch.testing.assert_close(first_pair + last_pair, full_batch)

    def test_metrics_count_ties_separately(self) -> None:
        """检查同分在准确率中的统计方式。

        输入
            一对 Chosen 胜出、一对同分。
        输出
            断言严格胜率和同分率均为一半，平均分差为 1。
        """
        prediction = SimpleNamespace(
            predictions=torch.tensor([[2.0, 0.0], [-1.0, -1.0]]).numpy(),
            label_ids=torch.zeros(2, dtype=torch.long).numpy(),
        )
        metrics = compute_reward_metrics(prediction)
        self.assertEqual(metrics["pairwise_accuracy"], 0.5)
        self.assertEqual(metrics["mean_margin"], 1.0)
        self.assertEqual(metrics["tie_rate"], 0.5)


class RewardBatchTest(unittest.TestCase):
    """使用正式 Tokenizer 核对长对话在评分批次中的布局。"""

    def test_shared_prefix_truncation_and_right_padding(self) -> None:
        """检查两个回答是否共用截断后的 Prompt 和长度预算。

        输入
            一个长 Prompt、一个长回答和一个短回答，单侧上限为 32 token。
        输出
            断言共享前缀、回合结束符、实际正文长度、右侧补位和成对标签正确。
        """
        # --- 步骤一：加载正式 Tokenizer，构造会触发截断和补位的偏好对 ---
        model = read_yaml(PROJECT_DIR / "configs/reward.yaml")["model"]
        tokenizer = AutoTokenizer.from_pretrained(model["name_or_path"], revision=model["revision"], token=False)
        row = {
            "id": "test-pair",
            "prompt": [{"role": "user", "content": "hello " * 80}],
            "chosen": [{"role": "assistant", "content": "explanation " * 80}],
            "rejected": [{"role": "assistant", "content": "Blue"}],
        }
        features, truncated = encode_reward_pair(row, tokenizer, max_length=32)

        # --- 步骤二：两边保留完全相同的 16 个 Prompt token，再各自接正文和回合结束符 ---
        chosen = features["chosen_input_ids"]
        rejected = features["rejected_input_ids"]
        self.assertTrue(truncated)
        self.assertEqual(features["prompt_tokens"], 16)
        self.assertEqual(chosen[:16], rejected[:16])
        self.assertEqual((len(chosen), features["chosen_tokens"]), (32, 15))
        end_id = tokenizer.convert_tokens_to_ids(TURN_END)
        self.assertEqual((chosen[-1], rejected[-1]), (end_id, end_id))

        # --- 步骤三：短回答只在结束符后补位，整个批次只需一个偏好标签 ---
        batch = collate_reward_pairs([features], tokenizer)
        self.assertEqual(batch["input_ids"][0].tolist(), chosen)
        self.assertEqual(batch["input_ids"][1, :len(rejected)].tolist(), rejected)
        self.assertTrue(batch["input_ids"][1, len(rejected):].eq(tokenizer.pad_token_id).all())
        self.assertEqual(batch["attention_mask"].sum(dim=1).tolist(), [len(chosen), len(rejected)])
        self.assertEqual(batch["labels"].tolist(), [0])


if __name__ == "__main__":
    unittest.main()
