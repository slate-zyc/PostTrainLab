"""
加载固定版本的因果模型和 Tokenizer，并核对 LoRA 张量。

输入
    共享的 Base 配置、设备，或带指定 Adapter 的 PEFT 模型。
输出
    Base 与 Tokenizer，或可逐项比较的 Adapter CPU 张量副本。
"""

import torch
from peft import get_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from posttrainlab.data.sources import PROJECT_DIR
from posttrainlab.runs import check_adapter


def load_causal_base(model_config: dict, device: str):
    """加载与 SFT 一致的未合并因果模型和 Tokenizer。

    输入
        model_config 含 Base 名称、固定提交和 SFT Adapter 路径，device 决定计算精度。
    输出
        返回 (Base 模型, Tokenizer)。调用方在这个 Base 上安装两份 LoRA。
    """
    model_id, revision = model_config["name_or_path"], model_config["revision"]
    if "sft_adapter" in model_config:
        check_adapter(PROJECT_DIR / model_config["sft_adapter"], model_config)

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
