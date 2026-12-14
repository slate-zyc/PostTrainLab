# PostTrainLab 架构

```mermaid
flowchart LR
    HF["固定版本的 Hugging Face 数据"] --> Clean["抽样、清洗和联合去重"]
    Clean --> SFTData["SFT 对话"]
    Clean --> Pref["偏好对与独立测试拆分"]
    Base["冻结 Qwen2.5-0.5B"] --> SFT["Completion-only SFT"]
    SFTData --> SFT
    SFT --> RM["Reward Model：LoRA + score"]
    SFT --> DPO["DPO：Policy + 冻结 Reference"]
    SFT --> PPO["PPO：Policy + 冻结 Reference + Value"]
    Pref --> RM
    Pref --> DPO
    Pref --> PPO
    RM -->|"终点标量奖励"| PPO
    DPO --> Eval["同题生成、偏好排序、GSM8K、Judge"]
    PPO --> Eval
```

## 权重怎样继承

| 部件 | 初始化 | 训练期可变权重 | 推理或评分加载 |
| --- | --- | --- | --- |
| SFT | 固定 Qwen Base 和新 LoRA | SFT LoRA | Base 加 SFT Adapter |
| RM | SFT LoRA 和新建标量头 | RM LoRA、`score` | 分类骨干加 RM Adapter，评分头由 PEFT 恢复 |
| DPO | 两份相同的 SFT LoRA | Policy LoRA | Base 加 DPO Adapter |
| PPO | 两份相同的 SFT LoRA、训练好的 RM、新 Value Head | Policy LoRA、Value | 生成用 Base 加 PPO Adapter；继续训练还需完整检查点 |

SFT 通过示范回答得到面向指令的隐藏表示。RM 继承这份表示，再用标量头学习同题两条回答的相对分数。DPO 和 PPO 都用原 SFT 权重初始化冻结 Reference。PPO 的独立 RM 对完整回答评分，Value 估计每个动作之前的后续回报。 [设计理由与计算过程](../学习笔记.md)

## 文件与运行

| 位置 | 职责 |
| --- | --- |
| `configs/` | 固定上游版本、模型来源和训练参数 |
| `src/posttrainlab/data/` | 来源校验、格式转换、去重、划分和报告 |
| `src/posttrainlab/modeling.py` | 加载固定 Base、验证 Adapter 来源、比较权重 |
| `src/posttrainlab/{sft,reward,dpo,ppo}.py` | 各算法的训练、更新和导出 |
| `src/posttrainlab/runs.py` | 覆盖训练状态、检查点计划与 Adapter 状态 |
| `scripts/` | 数据、训练、评测和汇总的运行入口 |
| `tests/` | 数据、损失、掩码、续训及来源验证 |

实际权重和测试路径由各跑次的 `run.json` 记录。汇总命令生成 `outputs/tables/model_manifest.json`，列出各组配置、权重和评测文件。 [复现指南](../REPRODUCIBILITY.md)

## 本地 6 GB GPU

训练冻结 Base，仅更新 LoRA 及必要的评分头，前向使用 BF16。小批次和梯度累积控制激活内存，DPO 和 PPO 通过切换 Adapter 共享因果骨干。PPO 单独加载冻结 RM，采样批次为 4，更新小批为 1。离线偏好评测分块投影词表。 [实验总览](RESULTS.md)
