"""
管理训练目录的运行状态、Trainer 检查点与 Adapter 来源。

输入
    训练目录、实际训练计划，以及已导出的权重路径。
输出
    可续训的独立检查点目录，供评测核对的运行状态和权重记录。
"""

import json
import platform
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from filelock import FileLock
import torch

from posttrainlab.data.sources import write_json


def runtime_info(device: str, dtype) -> dict:
    """保存可横向比较的训练环境。

    输入
        device 是 cpu 或 cuda，dtype 是 Base 权重精度。
    输出
        返回 Python、包版本、设备、PyTorch CUDA 构建与可用显存。
    """
    cuda = device == "cuda"
    return {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "trl", "accelerate", "datasets")},
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "dtype": str(dtype), "cuda_build": torch.version.cuda,
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20 if cuda else None,
    }


@contextmanager
def training_run(output: Path):
    """在同一目录串行训练，并标记整套产物是否写完。

    输入
        output 是用户指定的运行目录。
    输出
        训练期间保持文件锁，成功后将 run_status.json 标为 completed。
        进程异常或退出时由状态标记拦截可能不完整的 Adapter。
    """
    output.mkdir(parents=True, exist_ok=True)
    state = output / "run_status.json"
    with FileLock(str(output / ".training.lock"), timeout=0):
        started = datetime.now(UTC).isoformat()
        write_json(state, {"status": "running", "started_at_utc": started})
        try:
            yield
        except BaseException:
            write_json(state, {"status": "interrupted", "started_at_utc": started})
            raise
        else:
            write_json(state, {"status": "completed", "started_at_utc": started})


def trainer_directory(output: Path, plan: dict, resume: Path | None) -> Path:
    """为本轮 Trainer 分配检查点目录，或核对要恢复的训练计划。

    输入
        output 是滚动更新的报告和最终 Adapter 目录，plan 是生效配置和数据选择。
        resume 可指向该输出下此前写出的 checkpoint-N。
    输出
        返回传给 Trainer 的目录。每轮新训单独保存检查点，避免旧训练步数混用。
    """
    root = output / "checkpoints"
    if resume is None:
        run = root / datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        write_json(run / "training_plan.json", plan)
        return run
    run = resume.parent
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_config.json")
    if run.parent != root or not all((resume / name).is_file() for name in required):
        raise ValueError("请传入该输出目录下包含完整训练状态的 checkpoint-N")
    saved = json.loads((run / "training_plan.json").read_text(encoding="utf-8"))
    if saved != plan:
        raise ValueError("续训配置、数据选择、输出或设备与原训练计划不一致")
    return run


def adapter_record(adapter: Path) -> dict:
    """读取 Adapter 的训练状态及版本信息，供上游和评测入口核对。

    输入
        adapter 是 PEFT 保存的目录。
    输出
        返回已记录的 Base 信息和权重文件状态，历史目录可没有运行状态标记。
    """
    state = adapter.parent / "run_status.json"
    if state.is_file() and json.loads(state.read_text(encoding="utf-8"))["status"] != "completed":
        raise ValueError(f"{adapter} 所在训练尚未完成")
    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    weights = adapter / "adapter_model.safetensors"
    stats = weights.stat()
    return {
        "base": cfg["base_model_name_or_path"], "revision": cfg.get("revision"),
        "bytes": stats.st_size, "mtime_ns": stats.st_mtime_ns,
    }


def check_adapter(adapter: Path, base: dict) -> dict:
    """检查 Adapter 是否适用于项目固定的 Base 版本。

    输入
        adapter 是权重目录，base 含模型名及 Hugging Face revision。
    输出
        返回对得上的权重记录，供生成文件保存该权重版本。
    """
    record = adapter_record(adapter)
    if (record["base"], record["revision"]) != (base["name_or_path"], base["revision"]):
        raise ValueError(f"{adapter} 记录的 Base 或 revision 与评测配置不同")
    return record
