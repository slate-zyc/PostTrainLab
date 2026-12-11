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
from posttrainlab.dpo_loss import dpo_loss      # 这里主要用于验证 TRL 的损失计算，而不直接承担训练过程中的损失计算
from posttrainlab.reward import plot_reward_loss
from posttrainlab.reward_data import load_reward_dataset
from posttrainlab.sft import git_snapshot


class PreparedDPOTrainer(DPOTrainer):
    """使用项目编码好的偏好对，交由 TRL 构造掩码并执行标准 DPO。"""

    # 重写 DPOTrainer 中的方法，跳过 TRL 默认的数据预处理
    # 正常使用 DPOTrainer 时，通常输入的是文本数据，但本项目已经在 Reward Model 数据模块中完成了这些操作，传入的是编码好的 token ID，因此不需要再进行一次分词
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
        pair 含两侧完整 ID、共享前缀长度 (Chosen 和 Rejected 中都包含完整 Prompt)、样本 ID 和任务类别。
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
    # Dataset 的 map() 还具有缓存、批量处理等能力
    # remove_columns=pairs.column_names: 删除原有数据字段，只保留映射函数返回的字段。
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
    # 提取指定 PEFT Adapter 对应的权重及相关保存参数
    # save_embedding_layers=False 表示不额外保存 Embedding 层
    state = get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
    return {key: value.detach().cpu().clone() for key, value in state.items()}


@torch.no_grad()
def check_trl_loss(trainer, beta: float) -> dict:
    """用同一个真实验证偏好对核对本地损失公式和 TRL 内部实现的 DPO Loss。

    输入
        trainer 已完成训练并持有 Policy 和冻结的 SFT Reference，beta 与本次配置一致。
    输出
        返回双方的标量损失及差值。计算失配时报告错误。
    """
    trainer.model.eval()
    # 一个偏好对对应两个序列，因此这些张量的形状均为 [2, L]
    # trainer.eval_dataset[0]:
    # {
    #     "id": "sample_001",
    #     "prompt_ids": [1, 2, 3],
    #     "chosen_ids": [4, 5, 6],
    #     "rejected_ids": [7, 6]
    # }
    # trainer.data_collator(...): 完成序列拼接、Padding 和掩码构造
    # batch = {
    #     "input_ids": tensor([
    #         [1, 2, 3, 4, 5, 6],
    #         [1, 2, 3, 7, 6, 0]
    #     ]),
    #
    #     "attention_mask": tensor([
    #         [1, 1, 1, 1, 1, 1],
    #         [1, 1, 1, 1, 1, 0]
    #     ]),
    #
    #     "completion_mask": tensor([
    #         [0, 0, 0, 1, 1, 1],
    #         [0, 0, 0, 1, 1, 0]
    #     ])
    # }
    batch = trainer.data_collator([trainer.eval_dataset[0]])
    batch = {key: value.to(trainer.args.device) for key, value in batch.items()}
    # 构造 Labels
    labels = batch["input_ids"].masked_fill(batch["completion_mask"] == 0, -100)
    # 开启自动混合精度上下文，使手动计算尽量遵循正式训练时的精度设置，减少由于计算精度不同导致的误差。
    with trainer.accelerator.autocast():
        # Policy Model 前向传播
        outputs = trainer.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=labels,
            fused_lm_head=True,  # 锁定版本以分块投影取答案 log probability (大模型的词表通常非常大，完整 logits 张量会占用大量显存)
            use_cache=False,
        )
        # outputs.log_probs.sum(dim=1): [2B, 序列评分长度] -> [2B]
        # .chunk(2): 将张量沿默认维度 dim=0 拆分为两块
        # policy.shape  # [B, 2]
        policy = torch.stack(outputs.log_probs.sum(dim=1).chunk(2), dim=-1)
        # 调用项目所锁定版本的 TRL 内部评分函数
        reference = torch.stack(trainer.compute_ref_log_probs(trainer.model, batch), dim=-1)
        # 使用手写公式计算 DPO Loss
        manual, _ = dpo_loss(policy, reference, beta)
        # 调用 TRL 官方损失计算
        official = trainer.compute_loss(trainer.model, batch)
    # 检查两种计算结果是否一致
    # assert_close() 使用如下形式的判断标准:
    # |a-b| <= atol + rtol |b|
    # - atol：绝对误差容忍度；rtol：相对误差容忍度
    torch.testing.assert_close(manual.mean(), official, rtol=0.0001, atol=0.00001)
    return {"local_loss": manual.mean().item(), "trl_loss": official.item()}    # .item() 将只有一个元素的 Tensor 转换成 Python 标量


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
    # 将 SFT 阶段训练完成的 LoRA 权重加载到 Base Model 上
    # is_trainable=True 表示加载后的 Adapter 可以继续训练
    model = PeftModel.from_pretrained(
        base, PROJECT_DIR / config["model"]["sft_adapter"], is_trainable=True,  # 继续更新现有 SFT LoRA。
    )   # 执行这段代码后，模型中只有一个 Adapter，默认名称为 "default"，其权重来自 SFT

    # --- 步骤二：交给 TRL 建立冻结副本，并检查训练对象 ---
    args = DPOConfig(
        output_dir=str(output_dir),
        **training,
        max_steps=max_steps,
        beta=beta,
        max_length=data["max_length"],
        loss_type=["sigmoid"],      # 指定使用标准 Sigmoid DPO 损失: -\log\sigma(r_w-r_l)
        disable_dropout=True,  # 关闭 Dropout，初始相同权重产生相同分数，Beta 对照也共用这一设置。
        use_cpu=not use_cuda,
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        dataloader_num_workers=0,   # 不启用额外的 DataLoader Worker 进程，由主进程完成数据加载
        dataloader_pin_memory=use_cuda,     # 使用 GPU 训练时启用固定页内存，Pinned Memory 有利于提高 CPU 内存向 GPU 显存传输的效率，并支持更有效的异步数据传输
        optim="adamw_torch",
        eval_on_start=True,
        eval_strategy="epoch",
        save_strategy="no",  # 正式对照跑固定一轮，结束后只导出 Policy Adapter。
        prediction_loss_only=True,      # 评估时主要返回损失，不要求保留完整预测输出用于常规 compute_metrics 流程。
        logging_first_step=True,
        disable_tqdm=True,
        report_to="none",
    )
    trainer = PreparedDPOTrainer(
        model=model,                      # 已加载的 default Adapter 是 Policy。
        ref_model=None,                   # 让当前项目锁定的 TRL 版本自行处理参考模型，锁定 TRL 会把现有 Adapter 的初值复制到 ref。
        args=args,
        processing_class=tokenizer,       # 传入 Tokenizer，供 Trainer 的数据整理等环节使用。
        train_dataset=train,
        eval_dataset=validation,
    )    # Trainer 在初始化时识别到传入的模型已经是 PEFT 模型，于是创建一个名为 "ref" 的 Adapter，并将已有 SFT Adapter 的权重复制过去，作为冻结的参考策略。

    # 检查 Policy 与 Reference 的初始权重
    before = adapter_snapshot(model, "default")
    reference = adapter_snapshot(model, "ref")
    # .requires_grad: 只保留需要计算梯度的参数
    # .numel(): 返回张量中元素的总数量
    trainable = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    if (
        before.keys() != reference.keys()
        or any(not torch.equal(before[key], reference[key]) for key in before)
        or not trainable
        or any(".default." not in name for name in trainable)       # 只有 Policy 可训练，不能出现 ref、base_layer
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
    if not math.isclose(initial, math.log(2), abs_tol=0.001):   # math.isclose() 用于判断两个浮点数是否足够接近
        raise RuntimeError(f"同权重的初始 DPO loss 应接近 ln(2)，实际 {initial}")
        # 为什么初始 Loss 应该等于 ln(2)？
        # 因为初始 Policy 与 Reference 权重完全相同，r_w = r_l = 0, L = -log σ(0) = - log(0.5) = log(2)
    policy_after = adapter_snapshot(model, "default")
    reference_after = adapter_snapshot(model, "ref")
    # Reference 的任何权重张量都不能发生变化，Policy 至少有一个权重张量发生变化
    changed = sum(not torch.equal(before[key], policy_after[key]) for key in before)
    if any(not torch.equal(reference[key], reference_after[key]) for key in reference) or not changed:
        raise RuntimeError("训练后应只有 Policy 的 LoRA 张量发生变化")
    formula = check_trl_loss(trainer, beta)     # 核对 DPO 损失公式

    # --- 步骤四：只导出 Policy，保留训练记录供重载和 E4 对比 ---
    adapter_dir = output_dir / "adapter"
    # 只保存 Policy Adapter，不保存 Reference Adapter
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
