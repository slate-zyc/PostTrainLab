"""
用冻结 Reward Model 为生成回答打分，再训练 PPO Policy 和 Value Head。

输入
    PPO YAML、正式 SFT 与 RM Adapter、v1 训练 Prompt。Tiny 模式构造小模型和短 Prompt。
输出
    正式模式保存最终 Adapter、Value Head、训练指标与 rollout。Tiny 模式输出核对日志。
    可选 --checkpoint-file 保存最近完成的 rollout 状态，恢复时使用 --resume-from-checkpoint。

运行方式
    python scripts/train_ppo.py --tiny
    python scripts/train_ppo.py --device cuda --output-dir outputs/models/ppo/v1-e5-ppo

可选断点续训（在项目根目录运行）
    首次启动在训练命令后追加 --checkpoint-file outputs/models/ppo/v1-e5-ppo/ppo_state.pt
    恢复时把该参数换成 --resume-from-checkpoint，沿用同一文件、配置和输出目录。
    每批更新完成后保存一次。如果在批次中间中断，恢复时会重新生成这一批。
"""

import argparse
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from random import Random

import matplotlib.pyplot as plt
import torch
from peft import LoraConfig, PeftConfig, PeftModel, TaskType, get_peft_model, set_peft_model_state_dict
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2ForSequenceClassification, set_seed

from posttrainlab.runs import runtime_info, training_run
from posttrainlab.data.sources import PROJECT_DIR, read_jsonl, read_yaml, write_json, write_jsonl
from posttrainlab.modeling import adapter_snapshot, load_causal_base
from posttrainlab.ppo import fit_prompt, optimize_ppo, stop_token_ids
from posttrainlab.reward import load_reward_model
from posttrainlab.sft import git_snapshot


def value_head(size: int, device: str) -> torch.nn.Linear:
    """为每个因果状态建立一个初值为零的可训练标量估计头。

    输入
        size 是语言模型隐藏层宽度，device 是训练设备。
    输出
        返回以 FP32 计算的线性 Value Head。
    """
    head = torch.nn.Linear(size, 1, device=device, dtype=torch.float32)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    return head


def run_tiny(config: dict) -> None:
    """用 CPU 上的小型 Qwen 验证正式训练循环的全部计算环节。

    输入
        config 提供真实训练共用的 PPO 系数和种子。
    输出
        返回 None。在终端打印两批优化及四个组件的权重检查。
    """
    config["training"].update(max_new_tokens=8, rollout_batch_size=2)
    config["data"]["max_length"] = 32
    torch.set_num_threads(2)
    dims = Qwen2Config(
        vocab_size=64, hidden_size=24, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, eos_token_id=2, num_labels=1,
    )
    lora = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM)
    policy = get_peft_model(Qwen2ForCausalLM(dims), lora)
    policy.add_adapter("ref", lora)
    set_peft_model_state_dict(policy, adapter_snapshot(policy, "default"), adapter_name="ref")
    reward = Qwen2ForSequenceClassification(dims)
    examples = [
        {"id": f"tiny-{i}", "prompt_ids": tokens}
        for i, tokens in enumerate([[4, 5], [6, 7, 8], [9, 10], [11, 12, 13]], start=1)
    ]
    result, _ = optimize_ppo(policy, value_head(dims.hidden_size, "cpu"), reward, examples, 0, [2], config, "cpu")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, ensure_ascii=False))


def plot_diagnostics(history: list[dict], rollouts: list[dict], path: Path) -> None:
    """绘制每批 Reward、KL、Loss 和生成长度，以及长度与评分的散点图。

    输入
        history 是每批汇总，rollouts 是每条回答的分数和长度，path 是 PNG 路径。
    输出
        返回 None，保存一张训练诊断图。
    """
    figure, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    steps = [row["optimizer_steps"] for row in history]
    for axis, key, title in zip(
        list(axes.flat)[:5],
        ("mean_reward", "kl_k3_per_token", "policy_loss", "value_loss", "mean_response_tokens"),
        ("Mean RM score", "Sampled KL (k3)", "Policy loss", "Value loss", "Mean response tokens"),
        strict=True,
    ):
        axis.plot(steps, [row[key] for row in history], marker=".")
        axis.set(title=title, xlabel="Optimizer step")
    axes.flat[-1].scatter([r["response_tokens"] for r in rollouts], [r["reward"] for r in rollouts], s=15)
    axes.flat[-1].set(title="Score vs. response length", xlabel="Response tokens", ylabel="RM score")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def load_ppo_prompts(config: dict, tokenizer, budget: int) -> tuple[list[dict], dict]:
    """从偏好训练集抽取在线采样用的 Prompt。

    输入
        config 固定训练来源、种子与条数。budget 是给回答预留空间后的 Prompt 上限。
    输出
        返回样本 ID、实际 Prompt token 及长度统计。采样只依赖问题，回答由 Policy 现场生成。
    """
    data = config["data"]
    manifest = json.loads((PROJECT_DIR / data["manifest"]).read_text(encoding="utf-8"))
    preference = manifest["datasets"]["preference"]
    path = preference["splits"]["train"]["file"]
    rows = list(read_jsonl(PROJECT_DIR / path))
    count = data["train_prompts"]
    if not 0 < count <= len(rows):
        raise ValueError(f"请求训练 {count} 条 Prompt，可选范围为 1 到 {len(rows)}")
    Random(config["training"]["seed"]).shuffle(rows)  # 与 E4 沿用相同的随机顺序。
    examples = []
    for row in rows[:count]:
        ids = tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        examples.append({
            "id": row["id"], "prompt_ids": fit_prompt(ids, budget), "original_prompt_tokens": len(ids),
        })
    return examples, {
        "data_version": manifest["version"], "file": path, "rows": count, "source_rows": len(rows),
        "upstream": preference["raw_sources"]["train"], "preprocessing": preference.get("config", {}),
        "prompt_budget": budget,
        "truncated_prompts": sum(ex["original_prompt_tokens"] > budget for ex in examples),
    }


def train_real(config: dict, device: str, output: Path, checkpoint_file: Path | None = None, resume: bool = False) -> None:
    """从现有 SFT 和 RM 启动真实 PPO，把证据写到本次运行目录。

    输入
        config 含模型、Prompt 抽样和 PPO 参数，device 决定设备，output 是产物目录。
        checkpoint_file 用于批次间保存，resume 表示恢复已完成的批次。
    输出
        返回 None。保存运行设置、Policy、Value Head、指标和逐条采样结果。
    """
    settings, model_config = config["training"], config["model"]
    reward_config = read_yaml(PROJECT_DIR / config["reward"]["config"])
    max_length = min(config["data"]["max_length"], reward_config["data"]["max_length"])
    budget = max_length - settings["max_new_tokens"] - 1  # 回答达到上限后，RM 仍需一个 <|im_end|>。
    if settings["max_new_tokens"] < 1 or budget < 2:
        raise ValueError("PPO 需容纳有效 Prompt、生成回答和 RM 的结束标记")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # --- 步骤一：加载固定 Base，在同一 Base 上建立可训练 Policy 和冻结 Reference ---
    start = datetime.now(UTC).isoformat()
    base, tokenizer = load_causal_base(model_config, device)
    sft = PROJECT_DIR / model_config["sft_adapter"]
    policy = PeftModel.from_pretrained(base, sft, is_trainable=True)
    policy.load_adapter(sft, "ref", is_trainable=False)
    policy.to(device)
    value = value_head(base.config.hidden_size, device)

    # --- 步骤二：独立装载评分模型，从 DPO 同源的训练数据中取 Prompt ---
    reward_path = PROJECT_DIR / config["reward"]["adapter"]
    reward_base = PeftConfig.from_pretrained(reward_path)
    shared_base = (model_config["name_or_path"], model_config["revision"])
    rm_model = reward_config["model"]
    checkpoint_base = (reward_base.base_model_name_or_path, reward_base.revision)
    configured_base = (rm_model["name_or_path"], rm_model["revision"])
    if checkpoint_base != shared_base or configured_base != shared_base:
        raise ValueError("Reward Model 与 PPO 的 Base 版本不一致")
    reward, reward_tokenizer = load_reward_model(reward_config, reward_path, device)
    pad_id = tokenizer.pad_token_id
    stops = stop_token_ids(tokenizer)
    if (pad_id, stops) != (reward_tokenizer.pad_token_id, stop_token_ids(reward_tokenizer)):
        raise ValueError("Policy 与 RM 的补位或回合结束标记不一致")
    examples, data_stats = load_ppo_prompts(config, tokenizer, budget)

    # --- 步骤三：交替执行采样和 PPO 更新，然后保存最终状态 ---
    git_info = git_snapshot()
    result, rows = optimize_ppo(
        policy, value, reward, examples, pad_id, stops, config, device, tokenizer,
        checkpoint_file=checkpoint_file, resume=resume,
    )
    output.mkdir(parents=True, exist_ok=True)
    adapter_dir = output / "adapter"
    policy.save_pretrained(adapter_dir, selected_adapters=["default"], save_embedding_layers=False)
    tokenizer.save_pretrained(adapter_dir)
    save_file({key: tensor.cpu() for key, tensor in value.state_dict().items()}, output / "value_head.safetensors")
    write_json(output / "run.json", {
        "run_id": output.name, "started_at_utc": start, "config": config,
        "source": data_stats, "prompt_ids": [row["id"] for row in examples],
        "data_version": data_stats["data_version"],
        "data_sources": {"train": data_stats["upstream"]},
        "data_preprocessing": data_stats["preprocessing"],
        "runtime": runtime_info(device, base.dtype),
        "git": git_info, "python": platform.python_version(),
        "stop_token_ids": stops, "pad_token_id": pad_id,
        "checkpoint_file": str(checkpoint_file) if checkpoint_file else None, "resumed": resume,
        "cuda_build": torch.version.cuda,
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20 if device == "cuda" else None,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "dtype": str(base.dtype),
        "packages": {key: version(key) for key in ("torch", "transformers", "peft", "datasets", "trl", "accelerate")},
    })
    result["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
    write_json(output / "metrics.json", result)
    write_jsonl(output / "rollouts.jsonl", rows)
    plot_diagnostics(result["history"], rows, output / "ppo_diagnostics.png")
    print(f"PPO Policy 已保存至 {adapter_dir}", flush=True)


def main() -> None:
    """解析真实训练或 Tiny 验证所需的 CLI 参数。

    输入
        --config 指定 YAML，--tiny 运行小模型。可覆盖设备、采样个数、生成长度和输出目录。
    输出
        返回 None。真实模型保存训练产物，Tiny 打印端到端核对。
    """
    # --- 步骤一：选择 Tiny、从头训练或从上次成功的 rollout 继续 ---
    parser = argparse.ArgumentParser(description="运行 PostTrainLab 的 PPO 训练")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/ppo.yaml")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--train-prompts", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--output-dir", type=Path)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--checkpoint-file", type=Path, help="每个 rollout 更新完毕后覆盖保存一份训练状态")
    checkpoint.add_argument("--resume-from-checkpoint", type=Path, help="从已保存的 PPO 状态继续，并更新同一个检查点")
    args = parser.parse_args()
    checkpoint_file = args.resume_from_checkpoint or args.checkpoint_file
    if args.tiny and checkpoint_file:
        parser.error("检查点选项用于正式 PPO 训练")
    cfg = read_yaml(args.config)
    set_seed(cfg["training"]["seed"])
    if args.tiny:
        run_tiny(cfg)
        return
    # --- 步骤二：命令行覆盖 YAML 中的采样设置，按最终配置训练 ---
    if args.train_prompts is not None:
        cfg["data"]["train_prompts"] = args.train_prompts
    if args.max_new_tokens is not None:
        cfg["training"]["max_new_tokens"] = args.max_new_tokens
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    output = args.output_dir or PROJECT_DIR / cfg["output_dir"] / stamp
    with training_run(output):
        train_real(cfg, device, output, checkpoint_file, resume=args.resume_from_checkpoint is not None)


if __name__ == "__main__":
    main()
