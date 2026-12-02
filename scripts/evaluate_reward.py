"""
重载 Reward Model，在 v1 偏好测试集上比较多个评分检查点。

输入
    RM YAML、检查点路径和可选的设备、批量大小、测试对数。
输出
    metrics.json、scores.jsonl、errors.jsonl 与 reward_diagnostics.png。

运行方式
    python scripts/evaluate_reward.py --checkpoint <RM 检查点目录>
"""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import torch

from posttrainlab.data.sources import PROJECT_DIR, read_yaml
from posttrainlab.reward_eval import evaluate_reward


def main() -> None:
    """解析独立 RM 评测参数并启动测试集打分。

    输入
        --config 指定 RM YAML，--checkpoint 接收一份或多份训练好的 RM 检查点。
        --device、--batch-size 和 --eval-samples 用于选择设备和评测规模。
    输出
        返回 None。结果写入 --output-dir，省略时使用带时间戳的项目评测目录。
    """
    # 步骤一：解析评分模型路径和评测规模，支持同一次运行传入多个模型。
    parser = argparse.ArgumentParser(description="独立评测 Reward Model 的偏好排序")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/reward.yaml")
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)  # 多个检查点使用同一测试划分。
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-samples", type=int)  # 省略时评测完整测试集。
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    # 步骤二：从 YAML 取运行默认值，命令行可覆盖设备和 batch 大小。
    config = read_yaml(args.config)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = args.batch_size if args.batch_size is not None else config["training"]["per_device_eval_batch_size"]
    if batch_size < 1 or (args.eval_samples is not None and args.eval_samples < 1):
        parser.error("--batch-size 和 --eval-samples 需要是正整数")

    # 步骤三：确定产物目录，再交给评测模块完成测试打分和保存。
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")  # 默认目录用 UTC 时间区分跑次。
    output_dir = args.output_dir or PROJECT_DIR / "outputs/reward_evaluation" / timestamp
    evaluate_reward(config, args.checkpoint, output_dir, device, batch_size, args.eval_samples)


if __name__ == "__main__":
    main()
