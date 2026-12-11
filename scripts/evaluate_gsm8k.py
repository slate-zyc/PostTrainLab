"""
用固定的 GSM8K 测试子集核对 Base、SFT、DPO 与 PPO 的数学答案。

输入
    PPO YAML、真实模型 Adapter 和 Hugging Face 上固定版本的官方测试拆分。
输出
    每题模型回答、数值匹配结果、按模型汇总的正确率和评测设置。
"""

import argparse
import re
from decimal import Decimal
from pathlib import Path
from random import Random

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from peft import PeftModel

from evaluate_models import generate_answers
from posttrainlab.data.sources import PROJECT_DIR, read_yaml, write_json, write_jsonl
from posttrainlab.dpo import load_dpo_base


DATASET = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
TEST_FILE = "main/test-00000-of-00001.parquet"
NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"
FINAL_ANSWER = re.compile(rf"(?im)^\s*(?:final answer\s*:|####)\s*\$?\s*({NUMBER})")


def extract_number(text):
    """优先取显式末答案，未标记时取回答最后出现的数值。

    输入
        text 是完整解答或模型生成文本，可含逗号分组和 Unicode 负号。
    输出
        返回数值 Decimal 和是否使用显式答案格式。没有数字时数值为 None。
    """
    text = text.replace("−", "-")
    marked = FINAL_ANSWER.findall(text)
    numbers = marked or re.findall(NUMBER, text)
    return (Decimal(numbers[-1].replace(",", "")) if numbers else None), bool(marked)


def main():
    """按固定顺序取测试题，复用已有同题生成函数逐模型推理。

    输入
        --config、--adapter、--count、--seed、--max-new-tokens、--batch-size 和 --output-dir。
    输出
        返回 None，保存逐题匹配及汇总配置。
    """
    parser = argparse.ArgumentParser(description="在固定 GSM8K 子集对比 LLM 后训练方法")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/ppo.yaml")
    parser.add_argument("--adapter", type=Path, nargs="+", required=True)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    # --- 步骤一：只读取固定版本的官方测试文件，抽样顺序对四个模型完全相同 ---
    filename = hf_hub_download(
        DATASET, TEST_FILE, repo_type="dataset", revision=REVISION, token=False, etag_timeout=30,
    )
    dataset = load_dataset("parquet", data_files={"test": filename}, split="test")
    cases = []
    for index in Random(args.seed).sample(range(len(dataset)), args.count):
        row = dataset[index]
        expected, _ = extract_number(row["answer"])
        cases.append({
            "id": index,
            "question": row["question"],
            "expected": str(expected),
            "messages": [{"role": "user", "content": (
                row["question"] + "\nShow your reasoning and write Final answer: <number> on the last line."
            )}],
        })

    # --- 步骤二：保留一份 Base，先评估原始模型再逐个重载 Adapter ---
    model_cfg = read_yaml(args.config)["model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base, tokenizer = load_dpo_base(model_cfg, device)
    base.to(device).eval()
    tokenizer.padding_side = "left"
    samples, results = [], {}
    for adapter in [None, *args.adapter]:
        name = adapter.parent.name if adapter is not None else "base"
        model = PeftModel.from_pretrained(base, adapter).eval() if adapter is not None else base
        answers = generate_answers(model, tokenizer, cases, args.max_new_tokens, args.batch_size)
        matched = marked = 0
        for case, answer in zip(cases, answers, strict=True):
            predicted, explicit = extract_number(answer)
            correct = predicted == Decimal(case["expected"])
            matched += correct
            marked += explicit
            samples.append({
                "id": case["id"], "model": name, "question": case["question"],
                "expected": case["expected"], "prediction": str(predicted) if predicted is not None else None,
                "explicit_answer": explicit, "correct": correct, "answer": answer,
            })
        results[name] = {"correct": matched, "questions": len(cases), "explicit_answers": marked}
        if adapter is not None:
            base = model.unload()
        print(f"GSM8K {name}：{matched}/{len(cases)}", flush=True)

    # --- 步骤三：保存原始文本和数值判定，便于复查截断与格式失败 ---
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "answers.jsonl", samples)
    write_json(args.output_dir / "metrics.json", {
        "dataset": DATASET, "revision": REVISION, "split": "test", "source_rows": len(dataset),
        "seed": args.seed, "count": args.count, "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size, "device": device, "adapters": [str(path) for path in args.adapter],
        "results": results,
    })


if __name__ == "__main__":
    main()
