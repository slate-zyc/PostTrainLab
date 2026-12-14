"""
用小型 Qwen2 验证 SFT、Reward Model 和 DPO 的 Trainer 续训。

输入
    本地 v1 清单、训练 YAML 和固定版本 Qwen Tokenizer。
输出
    各阶段首个保存点前后的训练批次、步数和最终权重对照摘要。
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, Trainer, TrainerCallback, set_seed

from posttrainlab.data.sources import PROJECT_DIR, read_yaml, write_json
from posttrainlab.dpo import train_dpo
from posttrainlab.reward import train_reward
from posttrainlab.runs import training_run
from posttrainlab.sft import train_sft


class StopAfterCheckpoint(Exception):
    """在首个完整检查点保存后模拟进程中断。"""


class InterruptAfterSave(TrainerCallback):
    """只在本次验证的第一个保存点触发中断。"""

    def on_save(self, args, state, control, **kwargs) -> None:
        """在第一个检查点完整写入后模拟中断。

        输入
            state 是 Trainer 回调传入的状态，global_step 是已经保存的更新步数。
        输出
            第 1 步抛出验证专用异常，其余步数返回 None。
        """
        if state.global_step == 1:
            raise StopAfterCheckpoint


def run_stage(stage: str, config: dict, output: Path, device: str, resume: Path | None = None) -> None:
    """调用真实训练模块，统一按两步更新和逐步保存验证。

    输入
        stage、config 与 device 指定训练方法，output 是临时运行目录。
        resume 可指向该跑次的第一个完整检查点。
    输出
        正常结束时写出 Adapter、指标及检查点；模拟中断时保留已有检查点。
    """
    with training_run(output):
        if stage == "dpo":
            train_dpo(deepcopy(config), output, device, 2, resume=resume, save_steps=1)
        else:
            trainer = {"sft": train_sft, "reward": train_reward}[stage]
            trainer(deepcopy(config), output, device, 8, 2, 2, resume=resume, save_steps=1)


def max_tensor_diff(left: dict, right: dict) -> float:
    """逐张量比较参数或优化器状态。

    输入
        left 和 right 是两条训练路线按同名参数整理的张量。
    输出
        返回任一张量元素的最大绝对差。
    """
    if left.keys() != right.keys():
        raise AssertionError("两条训练路线记录的张量名称不同")
    return max((value - right[key]).abs().max().item() for key, value in left.items())


def compare_stage(stage: str, config: dict, root: Path, device: str) -> dict:
    """对比连续训练和从第 1 步恢复的两条路线。

    输入
        stage 和 config 确定真实 Trainer 入口，root 保存临时验证权重。
    输出
        返回逐批输入是否一致及最终权重最大差。CPU 上要求权重逐元素一致。
    """
    direct = root / f"{stage}-direct"
    retry = root / f"{stage}-resumed"
    input_batches = []
    ordinary_init, ordinary_step = Trainer.__init__, Trainer.training_step

    def init_with_stop(trainer, *args, **kwargs):
        """按原接口初始化 Trainer，再附加保存后中断的回调。

        输入
            trainer 是 Trainer 实例，其余参数沿用原构造函数。
        输出
            返回 None，回调在第 1 步保存后触发。
        """
        ordinary_init(trainer, *args, **kwargs)
        trainer.add_callback(InterruptAfterSave())

    def record_batch(trainer, model, inputs, *args, **kwargs):
        """记录实际进入训练的微批。

        输入
            inputs 含组批后的 input_ids，其余参数传回原训练步骤。
        输出
            返回原训练步的损失，并保留独立的 CPU token 张量供对照。
        """
        input_batches.append(inputs["input_ids"].detach().cpu().clone())
        return ordinary_step(trainer, model, inputs, *args, **kwargs)

    # --- 步骤一：保留连续两步的输入，再于同配置的另一次训练中中断 ---
    with patch.object(Trainer, "training_step", record_batch):
        run_stage(stage, config, direct, device)
        uninterrupted = input_batches[:]
        input_batches.clear()
        with patch.object(Trainer, "__init__", init_with_stop):
            try:
                run_stage(stage, config, retry, device)
            except StopAfterCheckpoint:
                pass
            else:
                raise AssertionError("没有在第一个检查点触发模拟中断")
        first_part = len(input_batches)
        checkpoint, = (retry / "checkpoints").glob("*/checkpoint-1")

        # --- 步骤二：由真实入口加载优化器、调度器和随机状态 ---
        run_stage(stage, config, retry, device, checkpoint)
    same_batches = len(uninterrupted) == len(input_batches) and all(
        torch.equal(old, new) for old, new in zip(uninterrupted, input_batches, strict=True)
    )
    directories = (direct, retry)
    export_diff = max_tensor_diff(*(load_file(path / "adapter/adapter_model.safetensors") for path in directories))
    final_checkpoints = [next((path / "checkpoints").glob("*/checkpoint-2")) for path in directories]
    checkpoint_diff = max_tensor_diff(*(load_file(path / "adapter_model.safetensors") for path in final_checkpoints))
    states = [
        torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
        for path in final_checkpoints
    ]
    optimizer_diff = max_tensor_diff(*(
        {(parameter, key): tensor for parameter, state in saved.items() for key, tensor in state.items()}
        for saved in states
    ))
    metrics = [json.loads((path / "metrics.json").read_text(encoding="utf-8")) for path in (direct, retry)]
    steps = [result["steps"] for result in metrics]
    if not same_batches or steps != [2, 2]:
        raise AssertionError(f"{stage} 训练进度不一致，批次一致={same_batches}，步数={steps}")
    if device == "cpu" and max(export_diff, checkpoint_diff, optimizer_diff) != 0:
        raise AssertionError(f"{stage} CPU 续训权重或优化器状态不一致")
    return {
        "steps_direct": steps[0], "steps_resumed": steps[1], "batches_before_resume": first_part,
        "batches_after_resume": len(input_batches) - first_part,
        "same_input_batches": same_batches, "max_adapter_abs_diff": export_diff,
        "max_checkpoint_abs_diff": checkpoint_diff, "max_optimizer_abs_diff": optimizer_diff,
    }


def main() -> None:
    """构造小型 Base，依次核对三个 Trainer 入口并保存摘要。

    输入
        --device 选择 CPU 或 CUDA，--output 指定摘要 JSON。
    输出
        写出续训摘要。临时 Base、Adapter 和检查点仅用于本次对照。
    """
    parser = argparse.ArgumentParser(description="验证 Trainer 训练断点")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "outputs/verification/trainer_resume.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    stages = ("sft", "reward", "dpo")
    configs = {stage: read_yaml(PROJECT_DIR / f"configs/{stage}.yaml") for stage in stages}
    original = configs["sft"]["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        original["name_or_path"], revision=original["revision"], token=False, trust_remote_code=False,
    )
    results = {}
    with TemporaryDirectory(prefix="posttrainlab-resume-proof-") as tmp:
        root = Path(tmp)
        base = root / "base"
        set_seed(42)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        ))
        model.save_pretrained(base)
        tokenizer.save_pretrained(base)
        del model

        # --- 步骤三：保留真实数据与分词，缩小模型和每步的计算量 ---
        for stage, cfg in configs.items():
            cfg["model"]["name_or_path"] = str(base)
            cfg["data"].update(max_length=128, train_samples=8, eval_samples=2)
            cfg["training"].update(
                per_device_train_batch_size=1, per_device_eval_batch_size=1,
                gradient_accumulation_steps=2, warmup_steps=0, logging_steps=1,
            )
            if stage != "sft":
                cfg["model"]["sft_adapter"] = str(root / "sft-direct/adapter")
            results[stage] = compare_stage(stage, cfg, root, args.device)
    write_json(args.output, {"device": args.device, "results": results})
    print(f"续训摘要已写入 {args.output}")


if __name__ == "__main__":
    main()
