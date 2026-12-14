# PostTrainLab

基于 **Qwen2.5-0.5B** 的大模型后训练与偏好对照实验。在单张 **RTX 3060 Laptop（6 GB）** 上完成数据准备、SFT、Reward Model、DPO 和 PPO 训练，并对比 Base 与各阶段模型的生成表现。

**技术栈**　PyTorch · Transformers · PEFT / LoRA · TRL · Hugging Face Datasets

[实验总览](docs/RESULTS.md) · [架构](docs/ARCHITECTURE.md) · [复现指南](REPRODUCIBILITY.md) · [排错笔记](学习笔记.md#11-ppo-与-e5-排错复盘)

## 训练与评测流程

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

## 核心实现

| 模块 | 实现与代码入口 |
| --- | --- |
| 数据与 SFT | 固定公开数据的上游版本，清洗、去重并划分训练与测试集。构造多轮 Completion-only 标签，对 Assistant 答案计算损失。[数据质量](docs/DATA_QUALITY.md) · [标签编码](src/posttrainlab/sft_data.py) |
| Reward Model 与 DPO | 从 SFT 初始化奖励模型，用 Bradley–Terry 损失拟合同题偏好。DPO 使用 TRL、冻结 SFT Reference，并以独立计算的损失核对实现。[RM 训练](src/posttrainlab/reward.py) · [DPO 训练](src/posttrainlab/dpo.py) |
| PPO | 用 PyTorch 实现在线采样、逐 token KL 惩罚、终点奖励、GAE 和剪切目标。Policy 与 Reference 共用冻结的 Base，正式复跑的 CUDA 峰值分配为 **2,818 MiB**。[训练循环](src/posttrainlab/ppo.py) · [损失实现](src/posttrainlab/ppo_loss.py) |
| 评测与续训 | 对四个模型做同题生成，扩展至 **100 道多轮题、400 条回答**。支持验证模型来源和检查点恢复。小模型续训核对了批次顺序、权重和优化器状态。[评测入口](scripts/evaluate_models.py) · [续训复验](scripts/verify_trainer_resume.py) |

## PPO 排错案例

首跑的 64 条训练回答全部达到 96 token 上限。检查生成记录后，定位到 `<|endoftext|>` 缺失于停止列表，且它与 Padding 共用 ID `151643`。修正后按首次命中停止标记的位置保留实际生成的 EOS，并屏蔽后续补位。正式复跑中 **15/64 条由 EOS 结束**，15 条均命中 `151643`。[排查过程](学习笔记.md#111-为什么-64-条回答全都用满了-96-个-token) · [复跑指标](docs/PPO_RESULTS.md#正式-ppo-训练复跑)

## 实验结果

![E1–E5 实验总览](docs/assets/experiment_overview.png)

| 对照 | 实测观察 |
| --- | --- |
| SFT 样本规模 | 训练样本从 2,000 增至 5,000，验证损失从 **1.3786 降至 1.3710**。[E1 / E2](docs/SFT_RESULTS.md) |
| DPO β 消融 | 对比 β = 0.05、0.10、0.20。本轮 β = 0.05 的独立偏好测试排对 **364/593（61.38%）**，复跑间的最优名次曾发生变化。[E4](docs/DPO_RESULTS.md) |
| DPO 与 PPO | 从同一份 SFT 权重初始化，各更新 128 步。DPO β = 0.10 与 PPO 的独立偏好排序分别排对 **359/593** 和 **297/593**。20 道生成题的模型辅助 A/B 复核中，PPO 对 DPO 为 **9 胜、5 负、6 平**。[E5](docs/PPO_RESULTS.md) |
| 生成长度 | 在同一批 20 道题上，生成预算从 192 提高到 384 token，触及上限的回答从 **61/80 降至 48/80**，四个模型的四元组重复率均上升。[长度对照](docs/PPO_RESULTS.md#扩展生成评测) |

正式对照使用 v1 数据和固定种子。偏好排序衡量给定回答的相对分数，同题复核衡量实际生成的两份回答。[评测口径与局限](docs/LIMITATIONS.md)

## 快速验证

按复现指南完成依赖安装后，在仓库根目录运行 CPU 小模型验证和单元测试。[环境安装](REPRODUCIBILITY.md#环境与运行)

```powershell
python scripts/smoke_test.py --device cpu
python scripts/train_ppo.py --tiny --device cpu
python -m unittest discover -s tests -v
```

独立 Windows 环境已核对 **59 项依赖版本**，通过 **30 项单元测试**。真实 PPO 的 CUDA 续训对照中，8 条生成轨迹逐条一致，Policy 和 Value 的最终权重只有小幅数值差异。[工程复验](docs/RESULTS.md#工程复验)
