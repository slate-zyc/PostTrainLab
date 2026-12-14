"""
Reward Model 训练入口，对成对的 Chosen 和 Rejected 训练标量评分模型。

输入
    configs/reward.yaml、v1 偏好数据和 SFT Adapter，支持传入 E3 的替代训练文件。
输出
    本次运行目录中的模型、指标、损失图和运行记录。

运行方式
    $outputRoot = 'outputs'
    $ablationDir = "$outputRoot/reward_ablation/v1-protocol"
    $modelDir = "$outputRoot/models/reward"
    python scripts/train_reward.py --eval-samples 128 --output-dir "$modelDir/v1-e3-cleaned" --train-file "$ablationDir/cleaned.jsonl"
    python scripts/train_reward.py --eval-samples 128 --output-dir "$modelDir/v1-e3-uncleaned" --train-file "$ablationDir/uncleaned.jsonl"
    $matched = (Get-Content "$modelDir/v1-e3-cleaned/run.json" -Raw | ConvertFrom-Json).train.rows
    python scripts/train_reward.py --eval-samples 128 --output-dir "$modelDir/v1-e3-uncleaned-matched" --train-file "$ablationDir/uncleaned.jsonl" --train-samples "$matched"
"""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import torch

from posttrainlab.runs import training_run
from posttrainlab.data.sources import PROJECT_DIR, read_yaml
from posttrainlab.reward import train_reward


def main() -> None:
    """读取命令行与 YAML，启动一次 Reward Model 训练。

    输入
        --config 指定 YAML，--device 选择设备。
        --train-file 指定 E3 训练组，--train-samples、--eval-samples、--max-steps 限制训练规模。
    输出
        返回 None，训练产物写入 --output-dir 或按时间戳创建的目录。
    """
    # --- 步骤一：读取配置路径、对照组和运行规模 ---
    parser = argparse.ArgumentParser(description="训练 PostTrainLab Reward Model")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/reward.yaml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--train-file", type=Path)  # 省略时使用清单中的 v1 偏好训练集。
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--eval-samples", type=int)
    parser.add_argument("--max-steps", type=int, default=-1)  # -1 时按 YAML 的 epoch 执行。
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--save-steps", type=int, help="每隔指定的优化器步数保存检查点")
    args = parser.parse_args()
    if args.save_steps is not None and args.save_steps < 1:
        parser.error("--save-steps 必须为正整数")
    resume = args.resume_from_checkpoint.resolve() if args.resume_from_checkpoint else None

    # --- 步骤二：解析设备与本次输出目录，再调用训练主流程 ---
    config = read_yaml(args.config)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    output_dir = args.output_dir or (resume.parents[2] if resume else PROJECT_DIR / config["output_dir"] / stamp)
    with training_run(output_dir.resolve()):
        train_reward(
            config=config,
            output_dir=output_dir.resolve(),
            device=device,
            train_samples=args.train_samples,
            eval_samples=args.eval_samples,
            max_steps=args.max_steps,
            train_file=args.train_file,
            resume=resume,
            save_steps=args.save_steps,
        )


if __name__ == "__main__":
    main()
