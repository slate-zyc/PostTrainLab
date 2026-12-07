"""
用 DPO 对同一个 SFT Adapter 进行后训练，并在独立目录保存 Policy。

输入
    DPO YAML、v1 偏好对、Qwen Base 和训练好的 SFT Adapter。
输出
    指定目录下的 Policy Adapter、运行配置、训练指标及损失曲线。

运行方式
    python scripts/train_dpo.py --device cuda --beta 0.1 --output-dir outputs/models/dpo/v1-e4-beta-0p10
"""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import torch

from posttrainlab.data.sources import PROJECT_DIR, read_yaml
from posttrainlab.dpo import train_dpo


def main() -> None:
    """读取命令行，按 YAML 启动一组 DPO 训练。

    输入
        --config 指定 YAML，--beta 可单独覆盖本组 Beta。
        --train-samples、--eval-samples 和 --max-steps 可缩小验证规模。
        --device 和 --output-dir 指定设备与保存路径。
    输出
        返回 None。将训练产物写入指定或按时间生成的目录。
    """
    # --- 步骤一：解析配置与本次实验的可选覆盖项 ---
    parser = argparse.ArgumentParser(description="训练 PostTrainLab DPO Policy")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/dpo.yaml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--beta", type=float)
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--eval-samples", type=int)
    parser.add_argument("--max-steps", type=int, default=-1)  # -1 时按 YAML 的 epoch 训练。
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = read_yaml(args.config)
    if args.beta is not None:
        config["beta"] = args.beta
    for name in ("train_samples", "eval_samples"):
        if getattr(args, name) is not None:
            config["data"][name] = getattr(args, name)

    # --- 步骤二：确定设备与目录，将具体训练交给项目模块 ---
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    output_dir = args.output_dir or PROJECT_DIR / config["output_dir"] / stamp
    train_dpo(config, output_dir.resolve(), device, args.max_steps)


if __name__ == "__main__":
    main()
