"""
在正式 SFT 数据上训练 Qwen2.5 LoRA，保存可重载的 Adapter 和训练记录。

输入
    SFT YAML 配置、数据版本清单、目标运行目录和可选短跑参数。
输出
    独立目录内的 Adapter、Tokenizer、最佳验证检查点、运行信息和损失曲线。

核心流程
    从清单取数据并编码 → 加载 Base 并注入 LoRA → 用 Trainer 训练和验证 → 保存最佳 Adapter。
"""

import json
import platform     # 记录 Python 版本
import shutil       # 调用 git 记录代码版本
import subprocess   # 调用 git 记录代码版本
from datetime import UTC, datetime
from importlib.metadata import version  # 记录包版本
from pathlib import Path
from time import perf_counter           # 高精度计时训练耗时

import matplotlib
import torch
from peft import LoraConfig, TaskType, get_peft_model   # 定义 LoRA 配置、指定模型任务类别、为原模型添加 LoRA
# 加载因果语言模型、文本与 Token ID 的转换、处理一个 Batch 内的数据填充、封装训练循环、定义训练超参数、固定随机种子
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from posttrainlab.data.sources import PROJECT_DIR, write_json
from posttrainlab.runs import runtime_info, trainer_directory
from posttrainlab.sft_data import IGNORE_INDEX, load_sft_dataset

matplotlib.use("Agg")  # 支持在无图形界面的机器上保存曲线（必须在 import pyplot 之前调用 use("Agg")）
from matplotlib import pyplot as plt


# ============================================================
# SFT 主流程：准备数据 → 加载 Base → 注入 LoRA → 训练与保存
# ============================================================

def train_sft(
    config: dict,
    output_dir: Path,
    device: str,
    train_samples: int | None,
    eval_samples: int | None,
    max_steps: int,
    train_file: Path | None = None,
    resume: Path | None = None, save_steps: int | None = None,
) -> None:
    """从预训练 Base 出发执行一次正式的 Completion-only LoRA SFT。

    输入
        config 是 SFT YAML，output_dir 是独立运行目录，device 是 cpu 或 cuda。
        train_samples、eval_samples 限制使用条数  None 表示不限制，max_steps 为 -1 时按 epoch 训练。
        train_file 可替换训练集（对照实验用），验证集固定从数据清单读取。
    输出
        返回 None。保存最佳验证损失对应的 Adapter、Tokenizer 和本次运行记录。
    """
    # --- 步骤 1: 读取配置，构造训练和验证数据 ---
    git_info = git_snapshot()   # 在训练前记录代码 commit 和工作区是否 dirty，便于复现
    model_config = config["model"]
    training = config["training"]
    if max_steps == 1:
        training = {**training, "warmup_steps": 0}  # 唯一一次更新使用非零学习率。
    data_config = config["data"]
    model_id = model_config["name_or_path"]
    revision = model_config["revision"]
    seed = training["seed"]
    set_seed(seed)  # 固定 LoRA 初始化和训练采样的随机状态

    manifest_path = PROJECT_DIR / data_config["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_info = manifest["datasets"]["sft"]
    splits = dataset_info["splits"]     # 三个数据集存放相对路径
    train_path = train_file or PROJECT_DIR / splits["train"]["file"]  # 对照实验可以替换训练文件
    validation_path = PROJECT_DIR / splits["validation"]["file"]  # 各组共用清单里的验证集
    max_length = data_config["max_length"]

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,  # Tokenizer 和 Base 权重使用同一提交
        token=False,        # 不带 HF token（公开模型）
        trust_remote_code=False,    # 不执行模型仓库中的自定义代码
    )
    tokenizer.truncation_side = "right"  # 保留序列开头，从右侧截去过长部分
    tokenizer.padding_side = "right"  # 补位放在有效序列末尾
    train_data, train_stats = load_sft_dataset(train_path, tokenizer, max_length, train_samples, seed)
    eval_data, eval_stats = load_sft_dataset(validation_path, tokenizer, max_length, eval_samples)  # 验证集无需打乱
    print(f"训练样本 {len(train_data)} 条，验证样本 {len(eval_data)} 条", flush=True)

    # --- 步骤 2: 按设备选择精度，加载 Base ---
    use_cuda = device == "cuda"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.float32   # CPU 使用
    if use_cuda:
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        torch.cuda.reset_peak_memory_stats()  # 从加载本轮模型前开始统计 CUDA 显存峰值

    base = AutoModelForCausalLM.from_pretrained(
        model_id,           # 权重由 Hugging Face Hub 缓存，缓存目录取决于本机环境。
        revision=revision,  # 复跑和重载 Adapter 时使用同一版本的 Base
        dtype=dtype,
        token=False,
        trust_remote_code=False,
    )
    base.config.use_cache = False  # 训练按整段序列计算 logits，关闭用于逐 token 生成的 KV Cache

    # --- 步骤 3: 注入 LoRA，统计可训练参数 ---
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,  # 按自回归语言模型配置 PEFT
        revision=revision,  # 将 Base 提交写入 Adapter 配置
        **config["lora"],  # rank、缩放(lora_alpha)、lora_dropout 和目标层(target_modules)统一从 YAML 读取
    )
    # 沿用 PEFT 的默认 LoRA 初始化。在给 q_proj 和 v_proj 加上 LoRA 时，矩阵 A 用 Kaiming 均匀分布随机初始化，B 全部初始化为 0
    # 如果 A 和 B 都从 0 开始，两边的梯度都会是 0。

    model = get_peft_model(base, lora)  # 冻结 Base 权重，在目标层添加可训练的低秩矩阵
    trainable, total = model.get_nb_trainable_parameters()      # 返回 (可训练数, 总数)
    model.print_trainable_parameters()  # 打印模型中可训练参数、总参数及其比例,便于确认 LoRA 生效且比例合理（通常 < 1%）

    # --- 步骤 4: 配置批次补位、Trainer 和检查点 ---
    output_dir.mkdir(parents=True, exist_ok=True)  # 每次运行使用独立目录
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,  # 按当前批次的最长序列动态补位
        label_pad_token_id=IGNORE_INDEX,  # 补位标签为 -100，交叉熵忽略这些位置
        pad_to_multiple_of=8 if use_cuda else None,  # CUDA 批次的序列长度再对齐到 8 的倍数，利于 Tensor Core 对齐、提升吞吐
    )
    # DataCollatorForSeq2Seq 的作用:
    #   同一批次中不同样本长度不同（比如一个 200 token，一个 300 token）
    #   需要 pad 到本批次中最长的长度
    #   它会:
    #   1. 动态 pad input_ids（用 pad_token_id）
    #   2. 动态 pad labels（用 -100，这样 pad 位置不计算 loss）
    #   3. 动态生成 attention_mask（pad 位置为 0，真实 token 为 1）
    #   为什么用 DataCollatorForSeq2Seq 而不是 DataCollatorForLanguageModeling？
    #   因为 Seq2Seq 版本会正确处理 labels 的 padding（用 -100）
    # 注意：即使配置了 Batch Size 1，仍然需要一个能把样本整理为张量的 Collator。

    plan = {
        "config": config, "effective_training": training, "device": device,
        "max_steps": max_steps, "save_steps": save_steps, "train": train_stats, "validation": eval_stats,
    }
    checkpoints = trainer_directory(output_dir, plan, resume)
    arguments = TrainingArguments(
        output_dir=str(checkpoints),     # checkpoint 保存目录
        **training,
        # seed、learning_rate、训练轮数 num_train_epochs、
        # batch 大小(per_device_train_batch_size、per_device_eval_batch_size)、
        # 梯度累积(gradient_accumulation_steps)、
        # 下面三个非需要，最后一个一般需要
        # activation_checkpointing（梯度检查点，开启时省显存，这里关闭）、
        # warmup_steps：0.03 小数表示占总更新步数的比例，整数表示确切步数（控制学习率预热）
        # - 训练开始时，学习率从 0 线性上升到目标 learning_rate，经过 warmup 步后再按 scheduler（linear/cosine 等）衰减。
        # weight_decay: 0.0（控制权重衰减正则化，是一种 L2 正则化）
        # logging_steps（多少步打印一次 train loss）
        # 取自 YAML
        max_steps=max_steps,  # 正数用于限制优化器更新步数（max_steps > 0 时 num_train_epochs 会被忽略），默认 -1 表示按 epoch

        # 精度与数据加载
        use_cpu=not use_cuda,   # 显式告诉 Trainer 是否用 CPU，避免它自动检测
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,  # CUDA 设备不支持 BF16 时使用 FP16
        # - 后面非需要
        activation_checkpointing_kwargs={"use_reentrant": False},  # 开启激活重计算时（gradient_checkpointing=True）使用非重入模式
        dataloader_num_workers=0,  # 在主进程加载批次
        dataloader_pin_memory=use_cuda,  # CUDA 训练使用锁页内存传输批次，加速 H2D 拷贝
        optim="adamw_torch",    # 默认使用这个，PyTorch 原生 AdamW

        # 验证与检查点
        eval_strategy="steps" if save_steps else "epoch",
        eval_steps=save_steps,
        eval_on_start=resume is None,     # 更新前先测一次验证集，记录 未训练 Base + 随机 LoRA 的 loss 作为起点
        save_strategy="steps" if save_steps else "epoch",
        save_steps=save_steps or 500,
        save_total_limit=2,     # 最多保留 2 个 checkpoint（节省磁盘）
        load_best_model_at_end=True,        # 训练结束时载入验证损失最低的已保存检查点
        metric_for_best_model="eval_loss",  # 指定使用哪个指标判断模型的好坏
        greater_is_better=False,            # 指定评估指标的优化方向（True: 越大越好；False: 越小越好）
        prediction_loss_only=True,          # 验证只收集损失，省去跨批次保留大词表 logits，防止爆显存
        label_names=["labels"],             # 告知 Trainer 哪一列是模型的监督目标（不设置时 Trainer 会尝试自动推断）

        # 训练日志
        logging_first_step=True,    # 第 1 步就记录日志，便于观察初始 loss
        include_num_input_tokens_seen="non_padding",  # 统计“已见 token 数”时排除 padding
        report_to="none",           # 不上报到 wandb 等平台
        disable_tqdm=True,          # 关闭进度条
    )

    trainer = Trainer(
        model=model,        # LoraConfig() + get_peft_model()
        args=arguments,     # TrainingArguments()
        processing_class=tokenizer,  # trainer.save_model() 时会一并保存 tokenizer，使 Adapter 目录自包含
        data_collator=collator,      # DataCollatorForSeq2Seq（）
        train_dataset=train_data,
        eval_dataset=eval_data,
    )

    # --- 步骤 5: 记录本次运行的配置和数据来源 ---
    # 训练前
    run = {
        "run_id": output_dir.name,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "max_steps": max_steps,
        "effective_training": training,
        "runtime": runtime_info(device, dtype),
        "checkpoint_dir": str(checkpoints),
        "resumed_from": str(resume) if resume else None,
        "git": git_info,
        "data_version": manifest["version"],
        "data_sources": dataset_info["raw_sources"],
        "data_preprocessing": dataset_info["config"],
        "adapter_dir": str(output_dir / "adapter"),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20 if use_cuda else None,
        "train": train_stats,
        "validation": eval_stats,
        "device": torch.cuda.get_device_name() if use_cuda else "cpu",
        "model_dtype": str(dtype),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "trl", "accelerate", "datasets")},
        "cuda_build": torch.version.cuda,
        "trainable_parameters": trainable,
        "total_parameters": total,
    }
    write_json(output_dir / "run.json", run)  # 先保存配置，便于核查中断的运行

    # --- 步骤 6: 执行训练和验证 ---
    started = perf_counter()
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)  # 执行梯度累积、参数更新及验证，最后加载最佳检查点
    elapsed = perf_counter() - started

    # --- 步骤 7: 保存最佳 Adapter、训练状态和损失曲线 ---
    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))  # 保存 LoRA 权重、Adapter 配置和 Tokenizer
    trainer.save_state()  # 保存 trainer_state.json。可续训的优化器、调度器和随机状态由 checkpoint 保存。

    history = trainer.state.log_history
    # 训练后
    metrics = {
        "training": result.metrics,
        "steps": trainer.state.global_step,
        "training_seconds": elapsed,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None,   # 真实被数据（Tensor）占用的显存
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if use_cuda else None,     # PyTorch 向显卡申请的预留缓存
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "history": history,
    }
    write_json(output_dir / "metrics.json", metrics)
    plot_loss(history, output_dir / "loss.png")
    print(f"SFT Adapter 已保存至 {adapter_dir}", flush=True)


# ============================================================
# 辅助函数：绘制损失曲线和记录代码版本
# ============================================================

def plot_loss(history: list[dict], path: Path) -> None:
    """将训练日志中的训练和验证损失绘制到同一份图中。

    输入
        history 是 Trainer 的 log_history，每项包含对应的更新步数。
        path 是 PNG 图片路径。
    输出
        返回 None，生成训练损失和验证损失曲线。
    """
    figure, axis = plt.subplots(figsize=(7, 4))
    for key, label in (("loss", "Train"), ("eval_loss", "Validation")):
        rows = [row for row in history if key in row]
        axis.plot([row["step"] for row in rows], [row[key] for row in rows], marker=".", label=label)
    axis.set(xlabel="Optimizer step", ylabel="Completion token loss")
    axis.legend()
    figure.savefig(path, dpi=150, bbox_inches="tight")  # bbox_inches 控制保存图片时使用哪个边界框, tight 把四周空白裁掉
    plt.close(figure)


def git_snapshot() -> dict:
    """读取代码来源及工作区状态，用于复现实验。

    输入
        使用当前项目根路径和 PATH 中的 Git。
    输出
        返回 commit 和 dirty。无法获取对应状态时记录 None。
    """
    # 在 PATH 中找 git；找不到返回 {"commit": None, "dirty": None}，不抛异常，保证训练不因缺 git 而失败。
    executable = shutil.which("git")
    if executable is None:
        return {"commit": None, "dirty": None}
    # git -C <PROJECT_DIR>：在项目根目录执行 git 命令
    command = [executable, "-C", str(PROJECT_DIR)]
    # rev-parse HEAD：取当前 commit hash
    # capture_output=True：捕获 stdout/stderr，不打印
    commit = subprocess.run([*command, "rev-parse", "HEAD"], capture_output=True, encoding="utf-8")
    # status --porcelain：机器可读的简略状态；有输出说明工作区有未提交改动，dirty=True。
    # --no-optional-locks：避免 git 获取可选锁。在只读查询场景（如 status）下，防止与其他并发 git 进程争锁，也避免在只读文件系统上失败。这是一个很细的工程考虑。
    changes = subprocess.run(
        [*command, "--no-optional-locks", "status", "--porcelain"],
        capture_output=True, encoding="utf-8",
    )
    # 用 returncode == 0 判断命令成功；失败则对应字段记 None，而不是崩掉。
    # 返回 {"commit": str|None, "dirty": bool|None}
    return {
        "commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "dirty": bool(changes.stdout.strip()) if changes.returncode == 0 else None,
    }
