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
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel
from trl.trainer.dpo_trainer import DataCollatorForPreference

from posttrainlab.data.sources import PROJECT_DIR, read_yaml, write_json, write_jsonl
from posttrainlab.dpo import load_dpo_split
from posttrainlab.modeling import load_causal_base
from posttrainlab.dpo_eval import score_dpo_policy, summarize_dpo_scores, summarize_generation, validate_generation
from posttrainlab.ppo import fit_prompt, score_responses, stop_token_ids
from posttrainlab.reward import load_reward_model


def evaluate_preferences(config: dict, adapters: dict, device: str) -> tuple[dict, dict, list[dict]]:
    """在相同偏好测试序列和同一 SFT Reference 下评估两种方法。

    输入
        config 固定数据和排序尺度，adapters 把 dpo、ppo 映射到具体权重路径。
    输出
        返回测试数据统计、两组指标和逐条分数。
    """
    base, tokenizer = load_causal_base(config["model"], device)
    sft = PROJECT_DIR / config["model"]["sft_adapter"]
    model = PeftModel.from_pretrained(base, sft).to(device).eval()
    # 离线偏好排序继续使用 E4 的同一套编码，便于逐对核对 DPO 基线。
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


def read_generation(config: dict, adapters: dict, answers: Path) -> list[dict]:
    """检查 E5 的 SFT、DPO 与 PPO 生成来源。

    输入
        config 记录 SFT 路径，adapters 指定 DPO 与 PPO 权重，answers 是生成文件。
    输出
        返回完成校验的题目与回答。
    """
    paths = [PROJECT_DIR / config["model"]["sft_adapter"], *adapters.values()]
    if len(paths) != 3:
        raise ValueError("E5 需要 SFT、DPO 和 PPO 三个 Adapter")
    return validate_generation(config, paths, answers)


def evaluate_generation(config: dict, adapters: dict, answers: Path, device: str) -> tuple[dict, list[dict]]:
    """为 Base、SFT、DPO 与 PPO 在 20 题上的实际生成打分。

    输入
        answers 是 evaluate_models.py 的逐题回答文件，adapters 确认各模型身份。
    输出
        返回按模型汇总的分数与生成诊断，以及逐题原始 RM 分数。
    """
    cases = read_generation(config, adapters, answers)
    rm_config = read_yaml(PROJECT_DIR / config["reward"]["config"])
    reward, tokenizer = load_reward_model(rm_config, PROJECT_DIR / config["reward"]["adapter"], device)
    names = {(PROJECT_DIR / config["model"]["sft_adapter"]).resolve(): "sft"}
    names.update({path.resolve(): name for name, path in adapters.items()})
    stops = stop_token_ids(tokenizer)
    max_length = min(config["data"]["max_length"], rm_config["data"]["max_length"])
    rows = []

    # --- 步骤一：同一题的四个模型使用完全相同的可见 Prompt ---
    for row in cases:
        prompt = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        models = {"base": row["base"], **{
            names[Path(entry["path"]).resolve()]: entry["answer"] for entry in row["adapters"]
        }}
        responses = tokenizer(list(models.values()), add_special_tokens=False, return_attention_mask=False)["input_ids"]
        # 以本题最长回答确定共享预算。超长回答最多挤占一半，剩余空间留给题首和上下文。
        budget = max(max_length // 2, max_length - max(map(len, responses)) - 1)
        visible = fit_prompt(prompt, budget)
        scores = score_responses(
            reward, [visible] * len(responses), responses, tokenizer.pad_token_id, stops, max_length, device,
        )
        for name, tokens, score in zip(models, responses, scores.tolist(), strict=True):
            rows.append({
                "id": row["id"], "model": name, "rm_score": score,
                "original_prompt_tokens": len(prompt), "prompt_tokens": len(visible),
                "prompt_truncated": len(visible) < len(prompt),
                "response_tokens": len(tokens),
                "response_truncated": len(visible) + len(tokens) + 1 > max_length,
            })

    # --- 步骤二：保留按模型汇总的截断次数和全量均值，便于解释 RM 分数 ---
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
        stats["truncated_prompts"] = sum(row["prompt_truncated"] for row in rows if row["model"] == name)
        stats["truncated_responses"] = sum(row["response_truncated"] for row in rows if row["model"] == name)
    return summary, rows


def main() -> None:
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
    # --- 步骤一：先确认两套 Policy 来自相同 SFT，并排除覆盖重训前留下的旧回答 ---
    generated_at = args.generation_file.stat().st_mtime
    for name, path in adapters.items():
        trained = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
        if trained["config"]["model"] != config["model"]:
            raise ValueError("DPO 和 PPO 必须从相同的 SFT 来源初始化")
        if datetime.fromisoformat(trained["started_at_utc"]).timestamp() > generated_at:
            raise ValueError(f"{name} 已在同题回答生成后重训，请用当前 Adapter 重新生成回答")
        if name == "ppo" and trained["config"]["reward"] != config["reward"]:
            raise ValueError("E5 的 RM 来源与 PPO 训练时记录不一致")

    # --- 步骤二：分别计算生成回答的 RM 分数与固定偏好对的排序指标 ---
    generation, rewards = evaluate_generation(config, adapters, args.generation_file, device)
    test, pref, scores = evaluate_preferences(config, adapters, device)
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
