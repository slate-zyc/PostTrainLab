"""
在相同的偏好对和生成题上对比 DPO 与 PPO。

输入
    PPO YAML、训练后的 PPO Adapter、同题回答 JSONL 与已有 DPO、SFT 和 RM Adapter。
输出
    逐对偏好分数、逐题 RM 分数及汇总指标。
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel
from trl.trainer.dpo_trainer import DataCollatorForPreference

from posttrainlab.data.sources import PROJECT_DIR, read_jsonl, read_yaml, write_json, write_jsonl
from posttrainlab.dpo import load_dpo_base, load_dpo_split
from posttrainlab.dpo_eval import score_dpo_policy, summarize_dpo_scores, summarize_generation
from posttrainlab.ppo import score_responses
from posttrainlab.reward import load_reward_model
from posttrainlab.sft_data import TURN_END


def evaluate_preferences(config, adapters, device):
    """在相同偏好测试序列和同一 SFT Reference 下评估两种方法。

    输入
        config 固定数据和排序尺度，adapters 把 dpo、ppo 映射到具体权重路径。
    输出
        返回测试数据统计、两组指标和逐条分数。
    """
    base, tokenizer = load_dpo_base(config["model"], device)
    sft = PROJECT_DIR / config["model"]["sft_adapter"]
    model = PeftModel.from_pretrained(base, sft).to(device).eval()
    test, stats = load_dpo_split(config, tokenizer, "test")
    collator = DataCollatorForPreference(
        pad_token_id=tokenizer.pad_token_id, max_length=config["data"]["max_length"],
    )
    results, rows = {}, []
    for name, path in adapters.items():
        model.load_adapter(path, adapter_name="policy", is_trainable=False)
        model.eval()
        # 共用 SFT Reference 和固定尺度，复用 E4 的整词表 KL 和对数概率计算。
        cases = score_dpo_policy(
            model, test, collator, device, batch_size=2, projection_chunk=64,
            beta=config["evaluation"]["preference_beta"],
        )
        results[name] = summarize_dpo_scores(cases)
        rows.extend({"model": name, **case} for case in cases)
        model.set_adapter("default", inference_mode=True)
        model.delete_adapter("policy")
        print(f"{name.upper()} 偏好测试已完成，共 {len(cases)} 对", flush=True)
    return stats, results, rows


def evaluate_generation(config, adapters, answers, device):
    """为 Base、SFT、DPO 与 PPO 在 20 题上的实际生成打分。

    输入
        answers 是 evaluate_models.py 的逐题回答文件，adapters 确认各模型身份。
    输出
        返回按模型汇总的分数与生成诊断，以及逐题原始 RM 分数。
    """
    reward, tokenizer = load_reward_model(
        read_yaml(PROJECT_DIR / config["reward"]["config"]),
        PROJECT_DIR / config["reward"]["adapter"], device,
    )
    names = {Path(config["model"]["sft_adapter"]).resolve(): "sft"}
    names.update({path.resolve(): name for name, path in adapters.items()})
    eos_id = tokenizer.convert_tokens_to_ids(TURN_END)
    max_length = config["data"]["max_length"]
    prompts, texts, ids, groups = [], [], [], []

    # --- 步骤一：按题关联四个模型的回答，沿用 RM 训练时的 Prompt 截断 ---
    for row in read_jsonl(answers):
        prompt = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, add_generation_prompt=True, return_dict=False,
        )[-(max_length // 2):]
        models = {"base": row["base"], **{
            names[Path(entry["path"]).resolve()]: entry["answer"] for entry in row["adapters"]
        }}
        if models.keys() != {"base", "sft", "dpo", "ppo"}:
            raise ValueError("同题生成文件须包含 Base、SFT、DPO 和 PPO")
        for name, text in models.items():
            prompts.append(prompt)
            texts.append(text)
            ids.append(row["id"])
            groups.append(name)

    # --- 步骤二：对已保存的生成正文评分并记录可见长度 ---
    responses = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    values = []
    for start in range(0, len(prompts), 4):
        stop = start + 4
        scores = score_responses(
            reward, prompts[start:stop], responses[start:stop], tokenizer.pad_token_id, eos_id, max_length, device,
        )
        values.extend(scores.tolist())
    rows = [
        {"id": i, "model": group, "rm_score": score, "response_tokens": len(tokens)}
        for i, group, score, tokens in zip(ids, groups, values, responses, strict=True)
    ]
    score_groups = defaultdict(list)
    for row in rows:
        score_groups[row["model"]].append(row["rm_score"])
    generation = summarize_generation(answers, tokenizer)  # 与 E4 一致的长度、重复和拒答口径。
    summary = {
        ("base" if name == "base" else names[Path(name).resolve()]): stats
        for name, stats in generation.items()
    }
    for name, stats in summary.items():
        stats["mean_rm_score"] = mean(score_groups[name])
    return summary, rows


def main():
    """读取 E5 评测路径并保存可重算的对照。

    输入
        --config、--ppo-adapter、--generation-file、--output-dir、--device。
    输出
        返回 None。将偏好与生成的逐条记录汇总到输出目录。
    """
    parser = argparse.ArgumentParser(description="评测 E5 的 DPO 和 PPO Policy")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/ppo.yaml")
    parser.add_argument("--ppo-adapter", type=Path, required=True)
    parser.add_argument("--generation-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    config = read_yaml(args.config)
    adapters = {"dpo": PROJECT_DIR / config["evaluation"]["dpo_adapter"], "ppo": args.ppo_adapter}
    for path in adapters.values():
        trained = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
        if trained["config"]["model"] != config["model"]:
            raise ValueError("DPO 和 PPO 必须从相同的 SFT 来源初始化")
    test, pref, scores = evaluate_preferences(config, adapters, device)
    generation, rewards = evaluate_generation(config, adapters, args.generation_file, device)
    path = args.output_dir
    path.mkdir(parents=True, exist_ok=True)
    write_jsonl(path / "preference_scores.jsonl", scores)
    write_jsonl(path / "generation_rewards.jsonl", rewards)
    write_json(path / "metrics.json", {
        "test": test, "beta": config["evaluation"]["preference_beta"], "device": device,
        "reference": config["model"], "reward": config["reward"], "generation_file": str(args.generation_file),
        "adapters": {name: str(p) for name, p in adapters.items()}, "preference": pref, "generation": generation,
    })


if __name__ == "__main__":
    main()
