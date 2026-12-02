"""
从 SFT 的 LoRA 权重初始化 Qwen2.5 Reward Model，并对偏好对训练评分函数。

输入
    Reward YAML、v1 偏好数据、Qwen Base 和本地 SFT Adapter。
输出
    含 LoRA 和标量评分头的 Adapter，训练配置、指标、检查点和损失曲线。

核心流程
    每对回答共享一个 Prompt。两条序列分别打分，以 Chosen 与 Rejected
    的分差计算 Bradley–Terry Loss。训练完成后保留验证损失最低的检查点。
"""

import json
import platform
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from peft.utils.save_and_load import load_peft_weights
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, set_seed

from posttrainlab.data.sources import PROJECT_DIR, write_json
from posttrainlab.reward_data import collate_reward_pairs, load_reward_dataset
from posttrainlab.sft import git_snapshot


# ============================================================
# 配对分数与损失：一条序列一个标量，一对回答一个损失
# ============================================================

def pair_scores(logits: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
    """将模型返回的标量排列成每对两列的分数矩阵。

    输入
        logits 的形状为 [2 × 偏好对数, 1]，顺序是所有 Chosen 后接所有 Rejected。
        labels 是 Trainer 在评测时一并传来的标签。
    输出
        FP32 张量 [偏好对数, 2]，第一列是 Chosen，第二列是 Rejected。
    """
    # Collator 已按分支分组，先恢复两个分支，再把同一对排到同一行。
    chosen, rejected = logits.reshape(-1).float().chunk(2)
    return torch.stack((chosen, rejected), dim=1)


def bradley_terry_loss(scores: torch.Tensor) -> torch.Tensor:
    """计算每对回答各自的 Bradley–Terry 损失。

    输入
        scores 为 [偏好对数, 2]，列顺序是 Chosen、Rejected。
    输出
        返回每对一个损失。分差越大，损失越小，同分时损失为 ln(2)。
    """
    margin = scores[:, 0].float() - scores[:, 1].float()  # Chosen 得分减去 Rejected 得分。
    return F.softplus(-margin)  # 与 -log(sigmoid(margin)) 等价，避免直接取 log 时的数值问题。


def compute_reward_loss(outputs, labels: torch.Tensor, num_items_in_batch=None) -> torch.Tensor:
    """将成对损失交给 Trainer，按实际偏好对数归一化。

    输入
        outputs 是评分模型的输出，labels 每对有一个计数占位值 0，胜者固定从前半批读取。
        num_items_in_batch 是当前梯度累积窗口的偏好对总数。
    输出
        返回可反向传播的标量损失。
    """
    # 第一列总是 Chosen。标签让 Trainer 统计配对数，并在前向前从输入中取走。
    losses = bradley_terry_loss(pair_scores(outputs.logits))
    denominator = labels.numel() if num_items_in_batch is None else num_items_in_batch
    return losses.sum() / denominator  # 最后一个窗口样本较少时仍按真实条数计算。


def compute_reward_metrics(eval_prediction) -> dict:
    """用 Trainer 收集的分数计算验证集排序指标。

    输入
        eval_prediction.predictions 是由 pair_scores 整理后的两列分数。
    输出
        返回成对准确率、平均分差与同分比例。
    """
    scores = eval_prediction.predictions
    margin = scores[:, 0] - scores[:, 1]
    return {
        "pairwise_accuracy": float((margin > 0).mean()),  # Chosen 严格高于 Rejected 才算正确。
        "mean_margin": float(margin.mean()),
        "tie_rate": float((margin == 0).mean()),
    }


# ============================================================
# 模型构建与加载：Base 的 Transformer 骨干 + LoRA + 标量头
# ============================================================

def load_reward_base(model_config: dict, device: str):
    """加载固定版本的 Qwen 序列评分骨干及其分词器。

    输入
        model_config 给出模型 ID 和 revision，device 是 cpu 或 cuda。
    输出
        返回 (base, tokenizer)。每条输入序列由 score 层输出来一个标量。
    """
    # --- 步骤一：选择精度并加载与 SFT 相同的 Tokenizer ---
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_id = model_config["name_or_path"]
    revision = model_config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, token=False, trust_remote_code=False)
    tokenizer.padding_side = "right"  # 评分头读取序列最后一个有效 token 的隐状态。

    # --- 步骤二：加载同版本的骨干，让分类入口输出一个分数 ---
    base = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        revision=revision,
        num_labels=1,  # 一段完整对话只需要一个 Reward 分数。
        pad_token_id=tokenizer.pad_token_id,  # 帮助评分模型定位最后一个有效 token。
        dtype=dtype,
        token=False,
        trust_remote_code=False,
    )
    base.config.use_cache = False  # 每次直接读取整条序列进行评分。
    return base, tokenizer


def initialize_reward(base, model_config: dict) -> tuple[PeftModel, int]:
    """用 SFT Adapter 的 LoRA 张量初始化 Reward Model。

    输入
        base 是带新评分头的序列分类模型，model_config 指定 SFT Adapter 路径和 Dropout。
    输出
        返回 (reward_model, 已载入的 SFT LoRA 张量数)。LoRA 和 score 层可训练。
    """
    # --- 步骤一：沿用 SFT LoRA 的秩与目标层，明确本次需要保存 score 层 ---
    adapter = PROJECT_DIR / model_config["sft_adapter"]
    lora = LoraConfig.from_pretrained(adapter)
    if (lora.base_model_name_or_path, lora.revision) != (model_config["name_or_path"], model_config["revision"]):
        raise ValueError("SFT Adapter 记录的 Base 与 Reward Model 配置不一致")
    lora.task_type = TaskType.SEQ_CLS
    lora.inference_mode = False
    lora.lora_dropout = model_config["lora_dropout"]
    lora.modules_to_save = ["score"]  # 保存训练好的评分头，后续可独立重载。
    model = get_peft_model(base, lora)

    # --- 步骤二：将现有 SFT 张量放入同名 LoRA 参数，沿用新初始化的 score 权重 ---
    initialized = get_peft_model_state_dict(model, save_embedding_layers=False)
    sft_weights = load_peft_weights(str(adapter), device="cpu")
    score_key = "base_model.model.score.weight"
    if score_key not in initialized or sft_weights.keys() != initialized.keys() - {score_key}:
        raise ValueError("SFT Adapter 张量与 Reward Model 的 LoRA 层无法逐项对应")
    initialized.update(sft_weights)  # 只覆盖同名 LoRA 张量，score 权重来自本次初始化。
    set_peft_model_state_dict(model, initialized)
    return model, len(sft_weights)


def load_reward_model(config: dict, checkpoint: Path, device: str):
    """独立复原已训练的 Reward Model。

    输入
        config 是 Reward YAML，checkpoint 指向保存了 LoRA 和 score 的 Adapter 目录。
        device 是 cpu 或 cuda。
    输出
        返回处于评估模式的评分模型和 Tokenizer，可直接用于对话打分。
    """
    base, tokenizer = load_reward_base(config["model"], device)
    model = PeftModel.from_pretrained(base, checkpoint)  # 权重文件中同时含 LoRA 张量与评分头。
    return model.to(device).eval(), tokenizer


# ============================================================
# 正式训练：准备偏好对 → 初始化评分模型 → 验证和保存
# ============================================================

def train_reward(
    config: dict, output_dir: Path, device: str, train_samples: int | None,
    eval_samples: int | None, max_steps: int, train_file: Path | None = None,
) -> None:
    """在偏好数据上训练 Reward Model，并保存可独立重载的评分权重。

    输入
        config 是 Reward YAML，output_dir 是本次运行目录，device 是 cpu 或 cuda。
        train_samples、eval_samples 可限制偏好对数，max_steps 为 -1 时使用配置中的 epoch。
        train_file 可指定 E3 对照数据，验证数据统一从 v1 清单读取。
    输出
        返回 None。写出 Adapter、检查点、Trainer 状态、运行信息、指标和曲线。
    """
    # --- 步骤一：固定随机状态和数据路径 ---
    git_info = git_snapshot()
    model_config = config["model"]
    data_config = config["data"]
    training = config["training"]
    set_seed(training["seed"])  # 固定头部初始化、样本顺序和 Trainer 随机状态。
    manifest = json.loads((PROJECT_DIR / data_config["manifest"]).read_text(encoding="utf-8"))
    preference = manifest["datasets"]["preference"]
    train_path = train_file or PROJECT_DIR / preference["splits"]["train"]["file"]
    validation_path = PROJECT_DIR / preference["splits"]["validation"]["file"]
    max_length = data_config["max_length"]

    # --- 步骤二：加载评分骨干，用统一模板构造训练与验证偏好对 ---
    use_cuda = device == "cuda"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()  # 从本轮模型加载前开始记录 GPU 峰值。
    base, tokenizer = load_reward_base(model_config, device)
    train_data, train_stats = load_reward_dataset(train_path, tokenizer, max_length, train_samples, training["seed"])
    validation, val_stats = load_reward_dataset(validation_path, tokenizer, max_length, eval_samples)
    print(f"训练偏好对 {len(train_data)} 条，验证偏好对 {len(validation)} 条", flush=True)

    # --- 步骤三：载入 SFT LoRA，训练其增量和新的标量评分头 ---
    model, initialized_tensors = initialize_reward(base, model_config)
    trainable, total = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()

    # --- 步骤四：每批放入完整的偏好对，按验证 loss 选出最佳检查点 ---
    output_dir.mkdir(parents=True, exist_ok=False)  # 给每次训练分配独立结果目录。
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        **training,  # 用 YAML 固定学习率、批量和梯度累积。
        max_steps=max_steps,
        use_cpu=not use_cuda,
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        activation_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        dataloader_pin_memory=use_cuda,
        optim="adamw_torch",
        remove_unused_columns=False,  # Collator 需要 Dataset 的 chosen/rejected 列构造输入。
        label_names=["labels"],  # Trainer 用配对标签计算梯度累积窗口内的实际样本数。
        eval_strategy="epoch",
        eval_on_start=True,  # 记录随机评分头的验证起点。
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_first_step=True,
        include_num_input_tokens_seen="non_padding",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        processing_class=tokenizer,
        data_collator=partial(collate_reward_pairs, tokenizer=tokenizer),
        train_dataset=train_data,
        eval_dataset=validation,
        compute_loss_func=compute_reward_loss,  # 用两条序列的分差代替模型默认的分类损失。
        preprocess_logits_for_metrics=pair_scores,  # 评测收集的单位是一对，两列分数保持对齐。
        compute_metrics=compute_reward_metrics,
    )
    trainer.model_accepts_loss_kwargs = False  # 配对样本数由自定义 loss 使用。

    # --- 步骤五：记录来源与参数，运行训练和验证 ---
    write_json(output_dir / "run.json", {
        "run_id": output_dir.name,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "max_steps": max_steps,
        "git": git_info,
        "data_version": manifest["version"],
        "data_sources": preference["raw_sources"],
        "train": train_stats,
        "validation": val_stats,
        "initialized_sft_lora_tensors": initialized_tensors,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "device": torch.cuda.get_device_name() if use_cuda else "cpu",
        "model_dtype": str(base.dtype),
        "cuda_build": torch.version.cuda,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "accelerate", "datasets")},
    })
    start = perf_counter()
    result = trainer.train()
    elapsed = perf_counter() - start

    # --- 步骤六：保存完整的评分 Adapter 和损失记录 ---
    trainer.save_model(str(output_dir / "adapter"))  # 导出 LoRA、评分头和分词器。
    trainer.save_state()
    history = trainer.state.log_history
    write_json(output_dir / "metrics.json", {
        "training": result.metrics,
        "steps": trainer.state.global_step,
        "training_seconds": elapsed,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if use_cuda else None,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "history": history,
    })
    plot_reward_loss(history, output_dir / "loss.png")
    print(f"Reward Model Adapter 已保存至 {output_dir / 'adapter'}", flush=True)



def plot_reward_loss(history: list[dict], path: Path) -> None:
    """按优化器更新步数绘制成对训练损失和验证损失。

    输入
        history 是 Trainer 日志，含训练更新与验证各自的损失记录。
        path 是要保存的 PNG 文件。
    输出
        返回 None，写入同一张训练与验证曲线图。
    """
    figure, axis = plt.subplots(figsize=(7, 4))
    for key, label in (("loss", "Train"), ("eval_loss", "Validation")):
        records = [row for row in history if key in row]
        axis.plot([row["step"] for row in records], [row[key] for row in records], marker=".", label=label)
    axis.set(xlabel="Optimizer step", ylabel="Pairwise preference loss")
    axis.legend()
    figure.savefig(path, dpi=150, bbox_inches="tight")  # 裁掉多余留白。
    plt.close(figure)
