"""
在完整 v1 偏好测试集上重载并比较多个 DPO Policy。

输入
    DPO YAML、一个或多个正式 Adapter 目录和同题生成 JSONL。
输出
    固定测试集逐对分数，以及偏好排序、KL 和生成统计。
"""

import argparse
from pathlib import Path

import torch

from posttrainlab.data.sources import PROJECT_DIR, read_yaml
from posttrainlab.dpo_eval import evaluate_dpo


def main() -> None:
    """解析 E4 的独立评测参数。

    输入
        --config 指定模型和数据来源，--adapter 指定各组 Policy。
        --generation-file 接收同题生成结果。设备、批大小和分块大小可选。
    输出
        返回 None。把固定测试指标和逐对分数保存到 --output-dir。
    """
    # --- 步骤一：解析评测范围及显存设置 ---
    parser = argparse.ArgumentParser(description="独立评测 PostTrainLab DPO Policy")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/dpo.yaml")
    parser.add_argument("--adapter", type=Path, nargs="+", required=True)
    parser.add_argument("--generation-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--projection-chunk", type=int, default=64)  # 控制词表投影的临时显存。
    args = parser.parse_args()

    # --- 步骤二：使用同一份冻结的 SFT Reference 逐组比较 ---
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluate_dpo(
        read_yaml(args.config), args.adapter, args.generation_file, args.output_dir,
        device, args.batch_size, args.projection_chunk,
    )


if __name__ == "__main__":
    main()
