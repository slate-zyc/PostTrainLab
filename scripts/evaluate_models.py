"""
在相同的 SFT 测试 Prompt 上比较 Base 和已保存的 LoRA Adapter。

输入
    SFT YAML、一个或多个 Adapter 目录，以及固定的抽样和生成参数。
输出
    独立目录中的 JSONL 回答和对照配置。

运行方式
    python scripts/evaluate_models.py --adapter outputs/models/sft/example/adapter
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import torch
from peft import PeftModel      # 用来把训练好的 adapter 加载到基础模型上
from transformers import AutoModelForCausalLM, AutoTokenizer

from posttrainlab.data.sources import PROJECT_DIR, read_jsonl, read_yaml, write_json, write_jsonl
from posttrainlab.runs import check_adapter
from posttrainlab.sft_data import TURN_END, sample_evaluation_rows


# ============================================================
# 固定测试样本与生成参数
# ============================================================

def select_cases(path: Path, count: int, seed: int, stratified: bool = False, last_turn: bool = False) -> list[dict]:
    """从 SFT 测试拆分抽取固定的首轮提问和示范回答。

    输入
        path 是独立测试 JSONL，count 是条数，seed 固定抽样顺序。
        stratified 按类别轮流取样，last_turn 保留末轮用户消息之前的对话。
    输出
        返回含样本 ID、类别、Prompt 消息和参考回答的字典列表。
    """
    rows = sample_evaluation_rows(list(read_jsonl(path)), count, seed, stratified)
    cases = []
    for row in rows:
        messages = row["messages"]
        turns = [index for index, message in enumerate(messages) if message["role"] == "user"]
        index = turns[-1] if last_turn else turns[0]
        cases.append({
            "id": row["id"],
            "task_category": row["metadata"]["task_category"],
            "messages": messages[: index + 1],  # 只给目标回答之前的消息，参考答案单独保存。
            "reference": messages[index + 1]["content"],
        })
    return cases


@torch.inference_mode()     # 关闭梯度跟踪
# 与 with torch.no_grad(): 用途相似，但 inference_mode 是更专门的推理模式，限制也更严格。
def generate_answers(
    model, tokenizer, cases: list[dict], max_new_tokens: int, batch_size: int, traces: list[dict] | None = None,
) -> list[str]:
    """用同一组贪心解码参数生成所有 Prompt 的回答。

    输入
        model 是 Base 或激活了某个 Adapter 的模型，tokenizer 使用同一 Chat Template。
        cases 包含 Prompt，max_new_tokens 和 batch_size 控制生成规模。
        traces 可收集每条回答的实际 token 数和首次停止原因。
    输出
        返回与 cases 顺序对应的文本列表，已移除输入 token 和特殊标记。
    """
    answers = []
    eos_ids = [tokenizer.convert_tokens_to_ids(TURN_END), tokenizer.eos_token_id]
    for start in range(0, len(cases), batch_size):
        prompts = [case["messages"] for case in cases[start: start + batch_size]]

        inputs = tokenizer.apply_chat_template(
            prompts,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,        # 贪心解码
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )

        # generate 返回输入和新 token，按 batch 补齐后的宽度切出回答。
        generated = outputs[:, inputs["input_ids"].shape[1]:]
        answers.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
        if traces is not None:
            for ids in generated.tolist():
                stop = next((i for i, token in enumerate(ids) if token in eos_ids), None)
                traces.append({
                    "generated_tokens": len(ids) if stop is None else stop + 1,
                    "stop_reason": "length" if stop is None else "eos",
                    "stop_token_id": None if stop is None else ids[stop],
                })
    return answers


# ============================================================
# 主函数：固定同一 Base 和 Prompt，依次切换 Adapter
# ============================================================

def main() -> None:
    """读取固定测试集，依次生成 Base 和各 Adapter 的回答。

    输入
        --adapter 接收本次比较的 Adapter 目录。
        --config、--count、--seed 和 --max-new-tokens 指定评测条件。
    输出
        返回 None，保存 answers.jsonl 与 evaluation.json。
    """
    parser = argparse.ArgumentParser(description="比较 Base 和 SFT Adapter 的固定测试回答")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/sft.yaml")
    # nargs="+" 表示至少接收一个参数，可以接收多个
    parser.add_argument("--adapter", type=Path, nargs="+", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratified", action="store_true", help="按测试任务类别轮流抽样")
    parser.add_argument("--last-turn", action="store_true", help="使用末轮问题与此前对话")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = read_yaml(args.config)
    manifest_path = PROJECT_DIR / config["data"]["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_path = PROJECT_DIR / manifest["datasets"]["sft"]["splits"]["test"]["file"]
    cases = select_cases(test_path, args.count, args.seed, args.stratified, args.last_turn)
    model_config = config["model"]
    model_id = model_config["name_or_path"]
    revision = model_config["revision"]
    records = [check_adapter(adapter, model_config) for adapter in args.adapter]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, token=False, trust_remote_code=False)
    tokenizer.padding_side = "left"  # decoder-only 批量生成从末端有效 token 继续预测

    base = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=dtype, token=False, trust_remote_code=False,
    ).to(device).eval()

    # 同一份 Base 先生成原始回答，再逐个重载训练产物。
    traces = []
    answers = generate_answers(base, tokenizer, cases, args.max_new_tokens, args.batch_size, traces)
    for case, answer, trace in zip(cases, answers, traces, strict=True):
        case["base"] = answer
        case["base_generation"] = trace
        case["adapters"] = []
    print(f"Base 已生成 {len(answers)} 条", flush=True)

    # 加载 LoRA Adapter 并生成回答
    for adapter in args.adapter:
        model = PeftModel.from_pretrained(base, adapter).eval()

        traces = []
        answers = generate_answers(model, tokenizer, cases, args.max_new_tokens, args.batch_size, traces)
        for case, answer, trace in zip(cases, answers, traces, strict=True):
            case["adapters"].append({"path": str(adapter), "answer": answer, "generation": trace})

        base = model.unload()  # 释放当前 Adapter，保留同一份未合并的 Base

        print(f"{adapter} 已生成 {len(answers)} 条", flush=True)

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    output = args.output_dir or PROJECT_DIR / "outputs/sft_evaluation" / stamp
    if records != [check_adapter(adapter, model_config) for adapter in args.adapter]:
        raise ValueError("生成过程中 Adapter 已变化，请重新生成")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "answers.jsonl", cases)
    write_json(output / "evaluation.json", {
        "model": model_config,
        "data_version": manifest["version"],
        "test_file": str(test_path.relative_to(PROJECT_DIR)),
        "adapters": [str(adapter) for adapter in args.adapter],
        "adapter_records": records,
        "seed": args.seed,
        "stratified": args.stratified,
        "last_turn": args.last_turn,
        "count": len(cases),
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "batch_size": args.batch_size,
        "device": device,
    })
    print(f"回答对照已保存至 {output}", flush=True)


if __name__ == "__main__":
    main()
