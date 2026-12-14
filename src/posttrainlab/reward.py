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
from functools import partial   # 偏函数，常用于给 Trainer 的 compute_metrics、data_collator、回调等预绑定参数
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch
from peft import (
    LoraConfig,         # 直接设置参数 或 LoraConfig.from_pretrained(adapter) 加载预训练好的 lora 模型
    PeftModel,          # PEFT 模型类，可用于从已有 adapter 目录加载：PeftModel.from_pretrained(base, path)
    TaskType,           # 任务类型枚举（SEQ_CLS、SEQ_2_SEQ_LM、CAUSAL_LM 等），告诉 PEFT 如何包装模型
    get_peft_model,     # 把普通 transformers 模型包装成 PEFT 模型，冻结原权重，注入 LoRA 层
    get_peft_model_state_dict,      # 只导出 adapter（LoRA）权重，而非整个基座模型，便于保存/合并
    set_peft_model_state_dict,      # 把 adapter 权重注入到 PEFT 模型中（加载时用）
)
from peft.utils.save_and_load import load_peft_weights      # 从磁盘（通常是 adapter_model.bin/.safetensors）直接读取 LoRA 权重字典，做底层加载/迁移
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, set_seed

from posttrainlab.data.sources import PROJECT_DIR, write_json
from posttrainlab.runs import check_adapter, runtime_info, trainer_directory
from posttrainlab.reward_data import collate_reward_pairs, load_reward_dataset
from posttrainlab.sft import git_snapshot


# ============================================================
# 配对分数与损失：一条序列一个标量，一对回答一个损失
# ============================================================

# 评测阶段由 Trainer 调用 preprocess_logits_for_metrics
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

    计算公式
        Bradley–Terry 损失: P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))
        MLE 训练 RM：
            -E{log(P(y_w \succ y_l \mid x))}

        实际操作中，损失计算为 -log(sigmoid(margin))
        评估指标为 E{-log(sigmoid(margin))}
        两者等价

    输入
        scores 为 [偏好对数, 2]，列顺序是 Chosen、Rejected。
    输出
        返回每对一个损失。分差越大，损失越小，同分时损失为 ln(2)。
    """
    margin = scores[:, 0].float() - scores[:, 1].float()  # Chosen 得分减去 Rejected 得分。
    return F.softplus(-margin)  # 与 -log(sigmoid(margin)) 等价，避免直接取 log 时的数值问题。


# 挂到 HuggingFace Trainer 上的 compute_loss_func
def compute_reward_loss(outputs, labels: torch.Tensor, num_items_in_batch=None) -> torch.Tensor:
    """将成对损失交给 Trainer，按实际偏好对数归一化。

    输入
        outputs 是评分模型的输出(outputs.logits)，labels 每对有一个计数占位值 0，胜者固定从前半批读取。
        num_items_in_batch 是当前梯度累积窗口的偏好对总数。
    输出
        返回可反向传播的标量损失。
    """
    # 第一列总是 Chosen。标签让 Trainer 统计配对数，并在前向前从输入中取走。
    losses = bradley_terry_loss(pair_scores(outputs.logits))
    denominator = labels.numel() if num_items_in_batch is None else num_items_in_batch
    return losses.sum() / denominator  # 最后一个窗口样本较少时仍按真实条数计算。


# 评测阶段由 Trainer 调用 compute_metrics
# eval_prediction 是 EvalPrediction 命名元组，含 predictions 和 label_ids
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
        返回 (base, tokenizer)。
        base 是带新评分头的序列分类模型，每条输入序列由 score 层输出来一个标量。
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
    # 自动加载带分类头的预训练模型，输出 logits
    # 隐藏状态：[B, L, d]
    #           ↓
    # 取最后一个有效 Token
    #           ↓
    #        [B, d]
    #           ↓
    #      Linear(d, 1)
    #           ↓
    #        [B, 1]
    #           ↓
    #        [B]
    base = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        revision=revision,
        num_labels=1,       # 指定分类头的输出维度，一段完整对话只需要一个 Reward 分数。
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
    check_adapter(adapter, model_config)

    lora = LoraConfig.from_pretrained(adapter)      # 加载预训练好的 lora 模型

    # 保存的 adapter_config.json 文件中的字段
    if (lora.base_model_name_or_path, lora.revision) != (model_config["name_or_path"], model_config["revision"]):
        raise ValueError("SFT Adapter 记录的 Base 与 Reward Model 配置不一致")
    # 改写配置，使其适配 Reward Model 场景
    lora.task_type = TaskType.SEQ_CLS   # 序列分类（文本分类）
    lora.inference_mode = False         # 关闭推理模式
    lora.lora_dropout = model_config["lora_dropout"]
    lora.modules_to_save = ["score"]   # 保存训练好的评分头，后续可独立重载。
    # PEFT 默认只保存/加载 LoRA 张量，不碰 base 里的其他权重。而 Reward Model 的 score 是新随机初始化的，如果不用 modules_to_save：
    # - get_peft_model_state_dict 不会导出它；
    # - Trainer 保存 checkpoint 时也不会保存它；
    # - 训练完重新加载时，score 又回到随机状态，奖励模型废掉。
    # 对于 TaskType.SEQ_CLS（序列分类）任务，PEFT 内部有一个默认的 modules_to_save 名称列表：["classifier", "score"]。
    # 当用 get_peft_model 包装一个序列分类模型时，PEFT 也会自动尝试寻找并保存名为 classifier 或 score 的模块。显示指定更保险。
    # - score 命名家族：LLaMA、Qwen、Phi 等架构（常被用作因果语言模型来构建 Reward Model）的 ForSequenceClassification 类，其分类头通常被定义为 self.score。
    # - classifier 命名家族：BERT、DistilBERT 等经典编码器模型则完全不同。
    model = get_peft_model(base, lora)

    # --- 步骤二：将现有 SFT 张量放入同名 LoRA 参数，沿用新初始化的 score 权重 ---
    # 取当前 PEFT 模型的 state dict 作为"模板"。不把 embedding 层纳入 state dict。因为 LoRA 微调默认不训练 embedding。
    # - 此刻 initialized 是一个 dict，key 集合大致是：
    # {
    #   "...q_proj.lora_A.default.weight",
    #   "...q_proj.lora_B.default.weight",
    #   ...（所有 target_modules 的 A/B）
    #   "base_model.model.score.weight",     ← 来自 modules_to_save=["score"]
    #   "base_model.model.score.bias",       ← 若 score 有 bias
    # }
    initialized = get_peft_model_state_dict(model, save_embedding_layers=False)
    # 直接读 adapter_model.safetensors，得到 SFT 阶段训好的 lora_A/lora_B。放 CPU 上是为了先做 key 对齐校验，避免占用 GPU 显存。
    sft_weights = load_peft_weights(str(adapter), device="cpu")
    # for k in sorted(sft_weights.keys()):
    #     print(k, tuple(sft_weights[k].shape))
    # 严格校验 key 一一对应
    # 评分头来自改装后的基础模型，其他的都应该一致（预训练好的 lora 模型 与 现在的 model，现在的 model 只是改写了部分配置，所以键应该是一致的）
    score_key = "base_model.model.score.weight"
    if score_key not in initialized or sft_weights.keys() != initialized.keys() - {score_key}:
        raise ValueError("SFT Adapter 张量与 Reward Model 的 LoRA 层无法逐项对应")
    initialized.update(sft_weights)  # 只覆盖同名 LoRA 张量数值（并不影响前面改写的配置字段），score 权重来自本次初始化（sft 里面没有这个 key）。
    set_peft_model_state_dict(model, initialized)       # 把合并后的 state dict 灌回 model
    return model, len(sft_weights)


def load_reward_model(config: dict, checkpoint: Path, device: str):
    """独立复原已训练的 Reward Model。

    输入
        config 是 Reward YAML，checkpoint 指向保存了 LoRA 和 score 的 Adapter 目录。
        device 是 cpu 或 cuda。
    输出
        返回处于评估模式的评分模型和 Tokenizer，可直接用于对话打分。
    """
    check_adapter(checkpoint, config["model"])
    base, tokenizer = load_reward_base(config["model"], device)
    model = PeftModel.from_pretrained(base, checkpoint)  # 权重文件中同时含 LoRA 张量与评分头。
    return model.to(device).eval(), tokenizer


# ============================================================
# 正式训练：准备偏好对 → 初始化评分模型 → 验证和保存
# ============================================================

def train_reward(
    config: dict, output_dir: Path, device: str, train_samples: int | None,
    eval_samples: int | None, max_steps: int, train_file: Path | None = None,
    resume: Path | None = None, save_steps: int | None = None,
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
    if max_steps == 1:
        training = {**training, "warmup_steps": 0}  # 唯一一次更新使用非零学习率。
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
    truncation = data_config.get("prompt_truncation", "tail")
    train_data, train_stats = load_reward_dataset(train_path, tokenizer, max_length, train_samples, training["seed"], truncation)
    validation, val_stats = load_reward_dataset(validation_path, tokenizer, max_length, eval_samples, prompt_truncation=truncation)
    print(f"训练偏好对 {len(train_data)} 条，验证偏好对 {len(validation)} 条", flush=True)

    # --- 步骤三：初始化 Reward Model ---
    model, initialized_tensors = initialize_reward(base, model_config)
    trainable, total = model.get_nb_trainable_parameters()      # 可训练参数总量（LoRA 参数、Reward Head 参数），模型参数总量
    model.print_trainable_parameters()      # 将可训练参数数量及其占比打印到终端

    # --- 步骤四：每批放入完整的偏好对，按验证 loss 选出最佳检查点 ---
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "config": config, "effective_training": training, "device": device,
        "max_steps": max_steps, "save_steps": save_steps, "train": train_stats, "validation": val_stats,
    }
    checkpoints = trainer_directory(output_dir, plan, resume)
    arguments = TrainingArguments(
        output_dir=str(checkpoints),
        **training,
        max_steps=max_steps,
        use_cpu=not use_cuda,
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        activation_checkpointing_kwargs={"use_reentrant": False},   # 梯度检查点，时间换显存，False 表示不开启
        dataloader_num_workers=0,           # 不额外创建子进程加载数据
        dataloader_pin_memory=use_cuda,     # 当使用 CUDA 时启用锁页内存
        optim="adamw_torch",          # 使用 PyTorch 实现的 AdamW 优化器
        # Hugging Face Trainer 默认会检查模型 forward() 的参数。
        # 如果 Dataset 中存在模型 forward() 不需要的字段，可能会被提前删除。
        # 而 Collator 需要 Dataset 的 chosen/rejected 列构造输入。
        # 所以需要保留所有列（包括自定义的）
        remove_unused_columns=False,
        label_names=["labels"],     # 告诉 Trainer 数据中名为 labels 的字段（是否为 chosen）是标签字段，Trainer 用配对标签计算梯度累积窗口内的实际样本数。
        eval_strategy="steps" if save_steps else "epoch",
        eval_steps=save_steps,
        eval_on_start=resume is None,         # 记录随机评分头的验证起点，训练开始前先评估。
        save_strategy="steps" if save_steps else "epoch",
        save_steps=save_steps or 500,
        save_total_limit=2,         # 最多保留 2 个 checkpoint（节省磁盘）
        load_best_model_at_end=True,        # 训练结束自动加载表现最好的 checkpoint
        metric_for_best_model="eval_loss",  # 指定使用哪个指标判断模型的好坏
        greater_is_better=False,            # 指定评估指标的优化方向（True: 越大越好；False: 越小越好）
        logging_first_step=True,            # 第一次优化器更新时就记录日志
        include_num_input_tokens_seen="non_padding",    # 记录已经处理的非 Padding Token 数量
        report_to="none",       # 不向 WandB、TensorBoard 等外部实验跟踪平台上报
        disable_tqdm=True,      # 关闭 Trainer 默认的 tqdm 进度条
    )

    trainer = Trainer(
        model=model,    # 已经成功初始化的奖励模型
        args=arguments,
        processing_class=tokenizer,     # 将 Tokenizer 交给 Trainer
        # partial() 来自 Python 标准库 functools，它的作用是提前固定函数的某些参数。
        # 这里自定义数据加载器 collate_reward_pairs 接收两个参数，其中一个为 tokenizer
        # 自己实现的一个批处理函数，负责将若干条偏好数据整理成 Batch（模型可以处理的张量）
        data_collator=partial(collate_reward_pairs, tokenizer=tokenizer),
        train_dataset=train_data,
        eval_dataset=validation,
        # 不使用 Trainer 默认的语言模型损失函数，而是使用项目自己实现的偏好损失函数
        compute_loss_func=compute_reward_loss,  # 用两条序列的分差代替模型默认的分类损失。
        # 处理评估过程中收集的模型输出，减少不必要的数据收集和内存占用
        preprocess_logits_for_metrics=pair_scores,  # 评测收集的单位是一对，两列分数保持对齐。
        # 自定义评估指标
        compute_metrics=compute_reward_metrics,
    )
    trainer.model_accepts_loss_kwargs = False  # 配对样本数由自定义 loss 使用。
    # compute_reward_loss() 用 num_items_in_batch 归一化整个梯度累积窗口的偏好对。
    # 最后一个微批不足时，较少的偏好对按实际数量贡献梯度。

    # --- 步骤五：记录来源与参数，运行训练和验证 ---
    write_json(output_dir / "run.json", {
        "run_id": output_dir.name,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "max_steps": max_steps,
        "effective_training": training,
        "runtime": runtime_info(device, base.dtype),
        "checkpoint_dir": str(checkpoints),
        "resumed_from": str(resume) if resume else None,
        "git": git_info,
        "data_version": manifest["version"],
        "data_sources": preference["raw_sources"],
        "data_preprocessing": preference["config"],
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
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    elapsed = perf_counter() - start

    # --- 步骤六：保存完整的评分 Adapter 和损失记录 ---
    trainer.save_model(str(output_dir / "adapter"))  # 导出 LoRA、评分头和分词器。
    trainer.save_state()        # 保存 Trainer 的训练状态信息
    history = trainer.state.log_history     # 训练日志。history 是一个列表，里面的每个字典代表一次日志记录
    write_json(output_dir / "metrics.json", {
        "training": result.metrics,     # 训练统计信息，训练 Loss、训练时间、样本数量等
        "steps": trainer.state.global_step,     # 优化器实际更新次数（训练样本数、batch_size、梯度累积步数 决定）
        "training_seconds": elapsed,            # 训练时间
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None,     # PyTorch 当前分配给张量使用的显存峰值
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if use_cuda else None,       # PyTorch 缓存分配器向 GPU 申请并管理的显存峰值
        "best_checkpoint": trainer.state.best_model_checkpoint,     # 记录验证 Loss 最低时对应的检查点路径
        "best_eval_loss": trainer.state.best_metric,                # 记录训练过程中最好的验证 Loss
        "history": history,
    })
    plot_reward_loss(history, output_dir / "loss.png")
    print(f"Reward Model Adapter 已保存至 {output_dir / 'adapter'}", flush=True)



def plot_reward_loss(history: list[dict], path: Path) -> None:
    """按优化器更新步数绘制成对训练损失和验证损失。

    输入
        history 是 Trainer 日志，一个列表，里面的每个字典代表一次日志记录，含训练更新与验证各自的损失记录。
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
