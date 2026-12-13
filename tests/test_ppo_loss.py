"""
核对 PPO 端到端流程中容易出现位置错位的计算。

输入
    简短 token、掩码与可手算的概率和价值。
输出
    unittest 对动作位置、终点奖励、GAE 和剪切目标的检查结果。
"""

import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2ForSequenceClassification

from posttrainlab.data.sources import PROJECT_DIR, read_yaml, write_json, write_jsonl
from posttrainlab.dpo import adapter_snapshot
from posttrainlab.ppo import (
    action_predictions, collect_rollout, fit_prompt, optimize_ppo, pack_responses, sample_responses, score_responses,
)
from posttrainlab.ppo_loss import clipped_objective, generalized_advantages, terminal_rewards
from scripts.evaluate_gsm8k import extract_number
from scripts.evaluate_ppo import read_generation
from scripts.train_ppo import value_head


class PPOTest(unittest.TestCase):
    """在两条变长回答和少量数值上检查训练目标。"""

    def test_two_stops_and_shared_padding(self) -> None:
        """验证两种 EOS、同 ID 补位和生成预算耗尽。

        输入
            ID 2 同时是终止与补位，ID 6 是回合结束。最后一行没有提前终止。
        输出
            只保留首个有效结束动作，RM 每条都以回合结束符收尾。
        """
        prompts = [[7], [7, 8], [9], [5]]
        model = Mock()
        model.generate.return_value = torch.tensor([
            [2, 7, 2, 2, 2], [7, 8, 3, 6, 2], [2, 9, 3, 4, 5], [2, 5, 4, 3, 2],
        ])
        responses = sample_responses(model, prompts, 2, [6, 2], 3, "cpu")
        self.assertEqual(responses, [[2], [3, 6], [3, 4, 5], [4, 3, 2]])
        self.assertEqual(model.generate.call_args.kwargs["generation_config"].eos_token_id, [6, 2])
        batch = pack_responses(prompts, responses, 2, "cpu")
        self.assertEqual(batch["action_mask"].sum(1).tolist(), [1, 2, 3, 3])
        self.assertEqual(batch["attention_mask"][0].tolist(), [True, True, False, False])

        reward = Mock(return_value=SimpleNamespace(logits=torch.zeros(4, 1)))
        score_responses(reward, prompts, responses, 2, [6, 2], 8, "cpu")
        scored = reward.call_args.kwargs
        effective = [ids[mask].tolist() for ids, mask in zip(scored["input_ids"], scored["attention_mask"], strict=True)]
        self.assertEqual(effective, [[7, 6], [7, 8, 3, 6], [9, 3, 4, 5, 6], [5, 4, 3, 6]])

    def test_prompt_budget_preserves_both_ends(self) -> None:
        """确认长材料保留题首与 Assistant 头。

        输入
            一段十个 token 的模拟 Prompt，以及奇数、偶数和足够长的预算。
        输出
            断言只移除中间部分，保留长度符合预算。
        """
        ids = list(range(10))
        self.assertEqual(fit_prompt(ids, 5), [0, 1, 7, 8, 9])
        self.assertEqual(fit_prompt(ids, 6), [0, 1, 2, 7, 8, 9])
        self.assertEqual(fit_prompt(ids, 10), ids)

    def test_answer_extraction_rejects_incomplete_arithmetic(self) -> None:
        """防止 GSM8K 第 407 题的截断算式被判为正确答案。

        输入
            旧回答的残缺结尾、常见正式答案格式和独立数值行。
        输出
            断言截断和有歧义的答案无法判定，其余正确提取。
        """
        self.assertEqual(extract_number("20,000 + 1,000 (with friend) + 2,000 (j"), (None, False))
        self.assertEqual(extract_number("Final answer: 18 + 3"), (None, False))
        self.assertEqual(extract_number("The final answer is: 60."), (Decimal(60), True))
        self.assertEqual(extract_number("Final answer: There are 60 students."), (Decimal(60), True))
        self.assertEqual(extract_number("9 + 9 = 18\n#### 1,234"), (Decimal(1234), True))
        self.assertEqual(extract_number("Solution\n−2.5"), (Decimal("-2.5"), False))

    def test_generation_must_match_source_and_adapters(self) -> None:
        """检查 E5 是否会把其他模型或其他题目的回答算进本次结果。

        输入
            一条合法首轮提问及四个模型的回答，再分别替换 Adapter、原题或重复整行。
        输出
            正常文件通过检查，混入错误来源时立即指出问题。
        """
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            prompt = [{"role": "user", "content": "What is 2 + 3?"}]
            test_file = folder / "test.jsonl"
            manifest = folder / "manifest.json"
            answers = folder / "answers.jsonl"
            write_jsonl(test_file, [{"id": "q1", "messages": prompt}])
            split = {"test": {"file": test_file.as_posix()}}
            write_json(manifest, {"version": "v1", "datasets": {"sft": {"splits": split}}})
            cfg = read_yaml(PROJECT_DIR / "configs/ppo.yaml")
            cfg["data"]["manifest"] = str(manifest)
            cfg["model"]["sft_adapter"] = str(folder / "sft")
            models = {"dpo": folder / "dpo", "ppo": folder / "ppo"}
            paths = [str(folder / "sft"), *(str(p) for p in models.values())]
            row = {
                "id": "q1", "messages": prompt, "base": "Five.",
                "adapters": [{"path": p, "answer": "5"} for p in paths],
            }
            write_jsonl(answers, [row])
            write_json(folder / "evaluation.json", {
                "model": cfg["model"], "data_version": "v1", "test_file": test_file.as_posix(),
                "adapters": paths, "count": 1, "seed": 42,
            })
            self.assertEqual(read_generation(cfg, models, answers), [row])
            write_jsonl(answers, [row, row])
            with self.assertRaisesRegex(ValueError, "重复"):
                read_generation(cfg, models, answers)
            write_jsonl(answers, [{**row, "messages": [{"role": "user", "content": "Another question"}]}])
            with self.assertRaisesRegex(ValueError, "Prompt"):
                read_generation(cfg, models, answers)
            row["adapters"][-1]["path"] = str(folder / "other")
            write_jsonl(answers, [row])
            with self.assertRaisesRegex(ValueError, "缺少正确"):
                read_generation(cfg, models, answers)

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


class PPORolloutTest(unittest.TestCase):
    """在 CPU 上验证采样、概率重放和从完整批次恢复的训练行为。"""

    def setUp(self) -> None:
        """构建测试批次及一份短跑配置。

        输入
            正式 PPO 配置和四条自造的变长 Prompt。
        输出
            测试使用两个 rollout，每批两条，允许在第二批开始时模拟中断。
        """
        self.config = read_yaml(PROJECT_DIR / "configs/ppo.yaml")
        self.config["training"].update(max_new_tokens=6, rollout_batch_size=2)
        self.config["data"]["max_length"] = 32
        self.examples = [{"id": str(i), "prompt_ids": ids} for i, ids in enumerate([[3], [4, 5], [6], [7, 8]])]
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def models(self):
        """使用同一随机种子建立可比较的小型模型。

        输入
            固定种子和测试用 Qwen 维度。
        输出
            返回以相同 LoRA 初始化的 Policy、Value 头和冻结用 RM。
        """
        torch.manual_seed(42)
        cfg = Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=0, num_labels=1,
        )
        lora = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM)
        policy = get_peft_model(Qwen2ForCausalLM(cfg), lora)
        policy.add_adapter("ref", lora)
        set_peft_model_state_dict(policy, adapter_snapshot(policy, "default"), adapter_name="ref")
        return policy.eval(), value_head(cfg.hidden_size, "cpu"), Qwen2ForSequenceClassification(cfg)

    def test_replayed_logps_match_sampling(self) -> None:
        """比较生成时的实际概率和同一权重下整段前向重放的概率。

        输入
            两个长度不同的 Prompt，逐步采样并保留两个 EOS 中首先出现的一个。
        输出
            断言每个有效动作的采样和重放 logp 在 FP32 误差范围内相等。
        """
        policy, _, _ = self.models()
        prompts = [row["prompt_ids"] for row in self.examples[:2]]
        responses, sampled = sample_responses(policy, prompts, 0, [2, 0], 6, "cpu", return_logps=True)
        batch = pack_responses(prompts, responses, 0, "cpu")
        replay = action_predictions(policy, batch)[2]
        torch.testing.assert_close(sampled, replay, rtol=1e-5, atol=1e-6)

    def test_resume_matches_uninterrupted_run(self) -> None:
        """验证在两个 rollout 之间中断后可从原进度继续。

        输入
            相同的模型和 Prompt，分别完整训练、模拟中断再恢复。
        输出
            断言两条路线的采样 token、训练指标和最终 Policy、Value 权重逐项一致。
        """
        args = (self.examples, 0, [2, 0], self.config, "cpu")
        original = self.models()
        expected, expected_rows = optimize_ppo(*original, *args)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ppo_state.pt"
            first = self.models()
            first_rollout = collect_rollout(*first, [[3], [4, 5]], 0, [2, 0], self.config, "cpu")
            # 第二批开始前打断，磁盘上应该只有第一批完整的权重与随机状态。
            with patch("posttrainlab.ppo.collect_rollout", side_effect=[first_rollout, InterruptedError()]):
                with self.assertRaises(InterruptedError):
                    optimize_ppo(*first, *args, checkpoint_file=path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["completed"], 2)
            resumed = self.models()
            result, rows = optimize_ppo(*resumed, *args, checkpoint_file=path, resume=True)
            self.assertEqual(result["history"], expected["history"])
            self.assertEqual(rows, expected_rows)
            torch.testing.assert_close(
                adapter_snapshot(original[0], "default"), adapter_snapshot(resumed[0], "default"), rtol=0, atol=0,
            )
            torch.testing.assert_close(original[1].state_dict(), resumed[1].state_dict(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
