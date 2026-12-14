"""
检查工作流的文件一致性和评测来源。

输入
    临时数据、Adapter 来源记录和合成盲审批次。
输出
    unittest 报告缓存、续训状态、抽样和解盲是否符合预期。
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from posttrainlab.data.sources import known_sample_origin, read_jsonl, write_json
from posttrainlab.runs import adapter_record, trainer_directory, training_run
from posttrainlab.sft_data import sample_evaluation_rows
from scripts.summarize_experiments import read_judge, summarize_judge


class WorkflowTest(TestCase):
    """在隔离目录验证失败路径与可复算记录。"""

    def test_cache_cannot_claim_another_revision(self) -> None:
        """输入有来源记录的缓存；原提交通过，更换提交被拒绝。"""
        with TemporaryDirectory() as directory:
            raw = Path(directory) / "v1-test-n2-s42-b512.jsonl"
            origin = {"revision": "original", "upstream_file": "part-a.parquet"}
            raw.write_text("{}\n", encoding="utf-8")
            write_json(raw.with_suffix(".source.json"), origin)
            self.assertTrue(known_sample_origin(raw, origin))
            with self.assertRaisesRegex(ValueError, "cache_version"):
                known_sample_origin(raw, {**origin, "revision": "changed"})

    def test_malformed_jsonl_reports_line(self) -> None:
        """输入第二行损坏的 JSONL；输出错误要带文件与行号。"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example.jsonl"
            path.write_text('{}\n{"id":\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "example.jsonl:2"):
                list(read_jsonl(path))

    def test_interrupted_training_blocks_adapter_loading(self) -> None:
        """模拟运行中断留下旧 Adapter；评测应拒绝，成功标记后可读取。"""
        with TemporaryDirectory() as directory:
            output = Path(directory)
            adapter = output / "adapter"
            write_json(adapter / "adapter_config.json", {"base_model_name_or_path": "base", "revision": "v1"})
            (adapter / "adapter_model.safetensors").write_bytes(b"mock")
            with self.assertRaises(InterruptedError):
                with training_run(output):
                    raise InterruptedError("stop")
            with self.assertRaisesRegex(ValueError, "训练尚未完成"):
                adapter_record(adapter)
            with training_run(output):
                pass
            self.assertEqual(adapter_record(adapter)["revision"], "v1")

    def test_resume_requires_matching_training_plan(self) -> None:
        """模拟已有完整检查点；同配置可恢复，样本变化时拒绝。"""
        with TemporaryDirectory() as directory:
            output = Path(directory)
            plan = {"train": {"rows": 32}}
            trainer = trainer_directory(output, plan, None)
            resume = trainer / "checkpoint-1"
            resume.mkdir()
            for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_config.json"):
                (resume / name).touch()
            self.assertEqual(trainer_directory(output, plan, resume), trainer)
            with self.assertRaisesRegex(ValueError, "训练计划"):
                trainer_directory(output, {"train": {"rows": 16}}, resume)

    def test_stratified_sample_includes_small_category(self) -> None:
        """输入仅一条翻译题的测试集；分层抽样保留它且顺序可重复。"""
        rows = [{"id": i, "metadata": {"task_category": "translation" if i == 0 else "writing"}} for i in range(10)]
        cases = sample_evaluation_rows(rows, 4, 42, stratified=True)
        self.assertIn(rows[0], cases)
        self.assertEqual(cases, sample_evaluation_rows(rows, 4, 42, stratified=True))
        self.assertEqual(len({row["id"] for row in cases}), 4)

    def test_judge_summary_uses_unblinded_mapping(self) -> None:
        """输入 A/B 交换后的裁决；输出按模型身份计数而非按字母。"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "judge.md"
            path.write_text(
                "## PPO 与 E5 复跑同题复核\n### 复跑 PPO 对 Base\n"
                "| R01 | sample-1 | Base | 111 | 222 | B | 提交完整。 | — |\n"
                "| R02 | sample-2 | PPO | 111 | 111 | Tie | 两份接近。 | — |\n",
                encoding="utf-8",
            )
            report, = summarize_judge(read_judge(path))
            self.assertEqual((report["wins"], report["losses"], report["ties"]), (1, 0, 1))
