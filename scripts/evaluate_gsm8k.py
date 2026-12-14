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

from posttrainlab.data.sources import PROJECT_DIR, read_yaml, write_json, write_jsonl
from posttrainlab.runs import check_adapter
from posttrainlab.modeling import load_causal_base

if __package__:
    from .evaluate_models import generate_answers
else:
    from evaluate_models import generate_answers  # 直接运行 python scripts/evaluate_gsm8k.py。


DATASET = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
TEST_FILE = "main/test-00000-of-00001.parquet"
NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL_ANSWER = re.compile(r"(?:####|\b(?:the\s+)?final\s+answer\s*(?:is\b\s*:?|:))\s*", re.I)
NUMERIC_LINE = re.compile(rf"\$?\s*({NUMBER})\s*[.!。]?")


def extract_number(text: str) -> tuple[Decimal | None, bool]:
    """从明确的答案段或独立数值行提取 GSM8K 的末答案。

    输入
        text 是完整解答或模型生成文本，可含逗号分组和 Unicode 负号。
    输出
        返回数值和是否由显式标记提取。缺少可判定结论时返回 (None, False)。
    """
    # --- 步骤一：只读最后一个答案标记之后的结论，可包含单位和简短文字 ---
    text = text.replace("−", "-").replace("**", "").strip()
    markers = list(FINAL_ANSWER.finditer(text))
    if markers:
        line = text[markers[-1].end():].strip().partition("\n")[0]
        numbers = re.findall(NUMBER, line)
        if len(numbers) == 1 and not re.search(r"[+*/×÷]|\d\s*[-=]\s*$", line):
            return Decimal(numbers[0].replace(",", "")), True
        return None, False

    # --- 步骤二：无标记时仅接受独占末行的数值，排除截断算式中的中间数字 ---
    match = NUMERIC_LINE.fullmatch(text.rpartition("\n")[2].strip())
    return (Decimal(match[1].replace(",", "")), False) if match else (None, False)


def main() -> None:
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
    records = [check_adapter(path, model_cfg) for path in args.adapter]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base, tokenizer = load_causal_base(model_cfg, device)
    base.to(device).eval()
    tokenizer.padding_side = "left"
    samples, results = [], {}
    for adapter in [None, *args.adapter]:
        name = adapter.parent.name if adapter is not None else "base"
        model = PeftModel.from_pretrained(base, adapter).eval() if adapter is not None else base
        traces = []
        answers = generate_answers(model, tokenizer, cases, args.max_new_tokens, args.batch_size, traces)
        matched = marked = unparsed = 0
        for case, answer, trace in zip(cases, answers, traces, strict=True):
            predicted, explicit = extract_number(answer)
            method = "explicit" if explicit else "numeric_line"
            if predicted is None:
                method = "unparsed"
                unparsed += 1
            correct = predicted == Decimal(case["expected"])
            matched += correct
            marked += explicit
            samples.append({
                "id": case["id"], "model": name, "question": case["question"],
                "expected": case["expected"], "prediction": str(predicted) if predicted is not None else None,
                "explicit_answer": explicit, "extraction": method, "correct": correct, "answer": answer, "generation": trace,
            })
        results[name] = {
            "correct": matched, "questions": len(cases), "explicit_answers": marked,
            "numeric_lines": len(cases) - marked - unparsed, "unparsed": unparsed,
        }
        if adapter is not None:
            base = model.unload()
        print(f"GSM8K {name}：{matched}/{len(cases)}", flush=True)

    # --- 步骤三：保存原始文本和数值判定，便于复查截断与格式失败 ---
    if records != [check_adapter(path, model_cfg) for path in args.adapter]:
        raise ValueError("GSM8K 生成过程中 Adapter 已变化，请重新评测")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "answers.jsonl", samples)
    write_json(args.output_dir / "metrics.json", {
        "dataset": DATASET, "revision": REVISION, "split": "test", "source_rows": len(dataset),
        "seed": args.seed, "count": args.count, "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size, "device": device, "adapters": [str(path) for path in args.adapter],
        "results": results,
        "adapter_records": records,
    })


if __name__ == "__main__":
    main()
