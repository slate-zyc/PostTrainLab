"""
从同一份 SFT LoRA 初始化 DPO Policy 与冻结 Reference。

输入
    DPO 配置、清洗后的 v1 偏好数据和本地 SFT Adapter。
输出
    可直接加载到原始 Base 的 DPO Policy，以及训练、验证和权重检查记录。
"""

import json
import math
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftConfig, PeftModel, get_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer

from posttrainlab.data.sources import PROJECT_DIR, write_json
from posttrainlab.dpo_loss import dpo_loss
from posttrainlab.reward import plot_reward_loss
from posttrainlab.reward_data import load_reward_dataset
from posttrainlab.sft import git_snapshot


class PreparedDPOTrainer(DPOTrainer):
    """使用项目编码好的偏好对，交由 TRL 构造掩码并执行标准 DPO。"""

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        """保留已经过模板编码和截断的偏好对。

        输入
            dataset 已包含 prompt_ids、chosen_ids 和 rejected_ids。
            其余参数是锁定版本 TRL 传入的分词器、配置和拆分名称。
        输出
            返回原 Dataset。TRL 的 Collator 随后按各段长度生成 completion_mask。
        """
        return dataset


def to_dpo_pair(pair: dict) -> dict:
    """将两条完整序列拆为 TRL 所需的三个 token 段。

    输入
        pair 含两侧完整 ID、共享前缀长度、样本 ID 和任务类别。
    输出
        返回一份共享 Prompt 和两个答案后缀，后缀都含回合结束标记。
    """
    boundary = pair["prompt_tokens"]
    chosen = pair["chosen_input_ids"]
    rejected = pair["rejected_input_ids"]
    if chosen[:boundary] != rejected[:boundary]:
        raise ValueError(f"{pair['id']} 的两个答案没有共用同一段 Prompt")
    return {
        "id": pair["id"],
        "prompt_ids": chosen[:boundary],
        "chosen_ids": chosen[boundary:],
        "rejected_ids": rejected[boundary:],
    }


def load_dpo_split(config: dict, tokenizer, split: str, limit: int | None = None, seed: int | None = None):
    """在 v1 偏好数据上使用固定模板、预算与抽样顺序。

    输入
        config 指定清单和序列上限，tokenizer 是固定版本的 Qwen Tokenizer。
        split 选择拆分，limit 和 seed 指定有效对数和抽样顺序。
    输出
        返回 (TRL 可用的偏好 Dataset, 编码统计)。统计保留实际读取的数据文件和对数。
    """
    data = config["data"]
    manifest = json.loads((PROJECT_DIR / data["manifest"]).read_text(encoding="utf-8"))
    path = PROJECT_DIR / manifest["datasets"]["preference"]["splits"][split]["file"]
    pairs, stats = load_reward_dataset(path, tokenizer, data["max_length"], limit, seed)
    return pairs.map(to_dpo_pair, remove_columns=pairs.column_names), {"data_version": manifest["version"], **stats}


def load_dpo_base(model_config: dict, device: str):
    """加载与 SFT 一致的未合并因果模型和 Tokenizer。

    输入
        model_config 含 Base 名称、固定提交和 SFT Adapter 路径，device 决定计算精度。
    输出
        返回 (Base 模型, Tokenizer)。调用方在这个 Base 上安装两份 LoRA。
    """
    adapter = PROJECT_DIR / model_config["sft_adapter"]
    sft = PeftConfig.from_pretrained(adapter)
    model_id, revision = model_config["name_or_path"], model_config["revision"]
    if (sft.base_model_name_or_path, sft.revision) != (model_id, revision):
        raise ValueError("DPO 的 Base 版本与 SFT Adapter 记录不一致")

    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, token=False, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=dtype, token=False, trust_remote_code=False,
    )
    base.config.use_cache = False  # 训练及序列评分一次处理整段输入。
    return base, tokenizer


def adapter_snapshot(model, name: str) -> dict:
    """复制当前 Adapter 张量，供训练前后逐项比较。

    输入
        model 是含一个或多个 LoRA 的 PEFT 模型，name 指定要检查的 Adapter。
    输出
        返回按无 Adapter 后缀的参数名索引的独立 CPU 张量。
    """
    state = get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
    return {key: value.detach().cpu().clone() for key, value in state.items()}


@torch.no_grad()
def check_trl_loss(trainer, beta: float) -> dict:
    """用同一个真实验证偏好对核对本地损失公式和 TRL。

    输入
        trainer 已完成训练并持有 Policy 和冻结的 SFT Reference，beta 与本次配置一致。
    输出
        返回双方的标量损失及差值。计算失配时报告错误。
    """
    trainer.model.eval()
    batch = trainer.data_collator([trainer.eval_dataset[0]])
    batch = {key: value.to(trainer.args.device) for key, value in batch.items()}
    labels = batch["input_ids"].masked_fill(batch["completion_mask"] == 0, -100)
    with trainer.accelerator.autocast():
        outputs = trainer.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=labels,
            fused_lm_head=True,  # 锁定版本以分块投影取答案 log probability。
            use_cache=False,
        )
        policy = torch.stack(outputs.log_probs.sum(dim=1).chunk(2), dim=-1)
        reference = torch.stack(trainer.compute_ref_log_probs(trainer.model, batch), dim=-1)
        manual, _ = dpo_loss(policy, reference, beta)
        official = trainer.compute_loss(trainer.model, batch)
    torch.testing.assert_close(manual.mean(), official, rtol=0.0001, atol=0.00001)
    return {"local_loss": manual.mean().item(), "trl_loss": official.item()}


def train_dpo(config: dict, output_dir: Path, device: str, max_steps: int) -> None:
    """训练一个 Beta 的 Policy 并验证 Reference 权重保持冻结。

    输入
        config 含模型、训练数据和 Beta，output_dir 是本次产物目录。
        device 为 cpu 或 cuda，max_steps 为 -1 时按配置的 epoch 训练。
    输出
        返回 None。保存可直接加载到原始 Base 的 Policy 和运行检查记录。
    """
    # --- 步骤一：固定随机种子、准备权重和两份偏好数据 ---
    beta, training, data = config["beta"], config["training"], config["data"]
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("DPO beta 必须为有限正数")
    output_dir.mkdir(parents=True, exist_ok=True)
    use_cuda = device == "cuda"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    set_seed(training["seed"])
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    base, tokenizer = load_dpo_base(config["model"], device)
    train, train_stats = load_dpo_split(config, tokenizer, "train", data["train_samples"], training["seed"])
    validation, validation_stats = load_dpo_split(config, tokenizer, "validation", data["eval_samples"])
    model = PeftModel.from_pretrained(
        base, PROJECT_DIR / config["model"]["sft_adapter"], is_trainable=True,  # 继续更新现有 SFT LoRA。
    )

    # --- 步骤二：交给 TRL 建立冻结副本，并检查训练对象 ---
    args = DPOConfig(
        output_dir=str(output_dir),
        **training,
        max_steps=max_steps,
        beta=beta,
        max_length=data["max_length"],
        loss_type=["sigmoid"],
        disable_dropout=True,  # 初始相同权重产生相同分数，Beta 对照也共用这一设置。
        use_cpu=not use_cuda,
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        dataloader_num_workers=0,
        dataloader_pin_memory=use_cuda,
        optim="adamw_torch",
        eval_on_start=True,
        eval_strategy="epoch",
        save_strategy="no",  # 正式对照跑固定一轮，结束后只导出 Policy Adapter。
        prediction_loss_only=True,
        logging_first_step=True,
        disable_tqdm=True,
        report_to="none",
    )
    trainer = PreparedDPOTrainer(
        model=model,                     # 已加载的 default Adapter 是 Policy。
        ref_model=None,                   # 锁定 TRL 把现有 Adapter 的初值复制到 ref。
        args=args,
        processing_class=tokenizer,
        train_dataset=train,
        eval_dataset=validation,
    )
    before = adapter_snapshot(model, "default")
    reference = adapter_snapshot(model, "ref")
    trainable = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    if (
        before.keys() != reference.keys()
        or any(not torch.equal(before[key], reference[key]) for key in before)
        or not trainable
        or any(".default." not in name for name in trainable)
    ):
        raise RuntimeError("DPO 初始化错误：Policy/Reference 应同权重，且只有 Policy 可训练")

    write_json(output_dir / "run.json", {
        "run_id": output_dir.name,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "max_steps": max_steps,
        "git": git_snapshot(),
        "train": train_stats,
        "validation": validation_stats,
        "device": torch.cuda.get_device_name() if use_cuda else "cpu",
        "dtype": str(base.dtype),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "trl", "accelerate", "datasets")},
        "trainable_parameters": sum(trainable.values()),
        "reference": {"adapter": "ref", "origin": config["model"]["sft_adapter"], "initially_equal": True},
        "policy": {"adapter": "default", "origin": config["model"]["sft_adapter"], "inference_base": config["model"]["name_or_path"]},
    })

    # --- 步骤三：训练及验证，检查 Reference 与 Policy 的实际更新 ---
    start = perf_counter()
    result = trainer.train()
    elapsed = perf_counter() - start
    history = trainer.state.log_history
    initial = next(row["eval_loss"] for row in history if "eval_loss" in row)
    if not math.isclose(initial, math.log(2), abs_tol=0.001):
        raise RuntimeError(f"同权重的初始 DPO loss 应接近 ln(2)，实际 {initial}")
    policy_after = adapter_snapshot(model, "default")
    reference_after = adapter_snapshot(model, "ref")
    changed = sum(not torch.equal(before[key], policy_after[key]) for key in before)
    if any(not torch.equal(reference[key], reference_after[key]) for key in reference) or not changed:
        raise RuntimeError("训练后应只有 Policy 的 LoRA 张量发生变化")
    formula = check_trl_loss(trainer, beta)

    # --- 步骤四：只导出 Policy，保留训练记录供重载和 E4 对比 ---
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir, selected_adapters=["default"], save_embedding_layers=False)
    tokenizer.save_pretrained(adapter_dir)
    trainer.save_state()
    write_json(output_dir / "metrics.json", {
        "training": result.metrics,
        "steps": trainer.state.global_step,
        "training_seconds": elapsed,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None,
        "reference_unchanged": True,
        "reference_tensors": len(reference),
        "changed_policy_tensors": changed,
        "initial_eval_loss": initial,
        "formula_check": formula,
        "history": history,
    })
    plot_reward_loss(history, output_dir / "loss.png")
    print(f"DPO Policy 已保存至 {adapter_dir}", flush=True)
