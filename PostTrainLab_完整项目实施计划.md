# PostTrainLab：大语言模型后训练与偏好对齐实验平台

**完整项目实施计划与逐步执行清单（V1.0）**

> - **项目名称：** PostTrainLab
> - **英文全称：** Large Language Model Post-training Laboratory
> - **项目定位：** 面向通用指令遵循与回答质量优化的大语言模型后训练实验平台
> - **目标岗位：** 大模型后训练算法实习 / LLM 算法工程相关岗位
> - **第一版周期：** 约 4 周
> - **开发方式：** 在线阅读参考实现、独立编写项目代码、逐模块理解与验证
> - **核心算法：** SFT、Reward Model、DPO、PPO
> - **默认实验模型：** Qwen2.5-0.5B（先以小模型跑通流程，必要时更换同级别模型）
> - **文档版本：** V1.0
> - **计划制定日期：** 2026-11-25

---

## 0. 如何使用这份手册

这份文件是 PostTrainLab 的**唯一主实施清单**。建议按照章节顺序推进，不要跳过环境、数据审查、Smoke Test 和验收环节。

### 0.1 执行规则

- [x] 按照任务编号顺序完成，不要跳过关键环节。
- [x] 每完成一个模块，先运行对应测试，再进入下一个模块。
- [x] 在线阅读参考项目，独立实现 PostTrainLab 的代码和测试。协作开发时理解各模块的输入、输出、核心流程和参数，并能自行调试、修改和验证。
- [x] 不把训练 Loss 下降直接等同于模型能力提升。
- [x] 不把开源仓库 README 中的结果当作自己的实验结果。
- [x] 不将原始数据、模型权重、API Key 和大体积输出直接提交到 GitHub。
- [x] 所有实验记录配置、随机种子、数据版本、模型来源和代码版本。
- [x] 每次遇到 API或依赖问题，先确认当前安装版本，再查对应版本文档；不要把不同 TRL 版本的代码混用。

### 0.2 任务优先级

| 优先级 | 含义 | 处理原则 |
| --- | --- | --- |
| P0 | 第一版必须完成 | 缺少该项，项目不能验收 |
| P1 | 第一版尽量完成 | 能显著提升项目质量 |
| P2 | 后续扩展 | 不得挤占核心算法和评测时间 |

### 0.3 第一版的真实交付目标

四条算法主线均纳入 V1.0。第 14 章 E1–E5、Completion-only Loss 和人工盲测均为首版验收项。

| 模块 | V1.0 最低验收 | 进阶验收 |
| --- | --- | --- |
| 数据工程 | 可复现的清洗、去重、统计、数据划分和清洗前后对比（E1） | 语义去重、质量分层 |
| SFT | 使用 Completion-only Loss 完成真实小模型训练，验证集评估、可加载 Adapter、数据规模对比（E2） | 额外数据来源对照 |
| Reward Model | 从 SFT 骨干初始化并训练；Pairwise Accuracy、Reward Margin、数据质量对比（E3）和误判分析 | 数据规模对比、分数校准 |
| DPO | 从 SFT 初始化并完成真实训练，冻结正确的 Reference、效果评测、Beta 消融（E4） | DPO 数据质量消融 |
| PPO | Tiny 端到端测试及小规模真实训练，验证参数更新并记录 Reward、KL、长度及异常 | KL 系数、Clip 参数消融 |
| 统一评测 | Base/SFT/DPO/PPO 同一测试集对比、DPO 与 PPO 对照（E5）、人工盲测 | 多随机种子和统计推断 |
| 工程化 | 配置、日志、测试、运行说明、模型清单 | CI、实验追踪、推理服务 |

**现实约束。** 数据处理、CPU 测试和 Tiny 验证优先在本地完成。小规模真实训练保留所需模型组件和正确性检查。本地 RTX 3060 Laptop 的 6GB 显存不足时，按附录 A 使用云 GPU。

---

## 1. 项目目标与研究问题

### 1.1 项目目标

以开源小参数语言模型为基础，构建一套可复现的后训练流程：

1. 使用公开数据集建立通用指令 SFT 数据。
2. 对指令数据和偏好数据进行规范化、过滤、去重、质量审查和版本管理。
3. 使用 SFT 训练模型的基础指令遵循能力。
4. 使用偏好数据训练 Reward Model。
5. 使用 DPO 进行离线偏好优化。
6. 使用 Reward Model + PPO 进行在线强化学习优化。
7. 对 Base、SFT、DPO、PPO 模型进行统一评测。
8. 分析数据质量、训练超参数、模型能力保持和潜在 Reward Hacking。

### 1.2 核心研究问题

项目不能只有"训练成功"的结果，至少要回答以下问题：

- [x] RQ1：数据清洗前后，数据质量指标和模型效果是否发生变化？
- [x] RQ2：SFT 是否提高了模型对通用指令的遵循能力？
- [x] RQ3：Reward Model 能否在独立测试集上正确区分 chosen 和 rejected？
- [x] RQ4：DPO 是否提升了偏好测试准确率？不同 Beta 对训练结果有何影响？
- [x] RQ5：PPO 是否真正更新了 Policy？Reward、KL、Entropy 和回答长度如何变化？
- [x] RQ6：DPO 与 PPO 的优化效果、训练稳定性和能力退化有何差异？
- [x] RQ7：后训练是否导致原有知识或推理能力下降（Alignment Tax）？

### 1.3 项目边界

**V1.0 必须聚焦：**

- 通用指令遵循与回答质量。
- SFT、Reward Model、DPO、PPO。
- 数据质量治理和实验评测。

**V1.0 不作为主线：**

- RAG、Agent、工具调用。
- 从零预训练大模型。
- 多机多卡分布式训练。
- 大规模 7B/14B/70B 模型训练。
- 生产级在线推理服务。

这些方向可以作为后续扩展，但不应影响第一版交付。

---

## 2. 参考项目与改编原则

通过网页阅读一个主要参考项目和两个辅助参考项目，随后在 PostTrainLab 中独立实现。

### 2.1 主参考：RLHF for Compact Open-Source LLMs

- GitHub：<https://github.com/jujuliaa12/rlhf-compact-llm>
- License：MIT。
- 主要用途：学习 SFT、Reward Model、PPO、DPO、评测和实验分析。
- 参考模型：Qwen2.5-0.5B、SmolLM2-1.7B。
- 主要模块：`preprocessing.py`、`sft_train.py`、`reward_train.py`、`ppo_train.py`、`evaluation.py`、`metrics.py`、`plotting.py`。
- 主要价值：提供完整后训练思路、模型比较、Reward Hacking 和 Verbosity Bias 分析。
- 已知局限：
  - README 说明其 SFT 使用 HH-RLHF chosen 回答作为轻量语料，并明确承认这不是专门的指令微调数据，可能形成较弱 SFT 基线。
  - README 报告的结果是单次实验，不应直接当作可泛化结论。
  - README 建议 8GB+ GPU；本地 6GB 显存需要缩小配置或使用云 GPU。
  - 仓库文件清单和 README 中的脚本入口可能随分支更新而变化，阅读时以网页上所选 revision 的实际文件为准。
- 使用方式：在线阅读 Smoke Test、配置、数据处理和训练模块，再为 PostTrainLab 独立编写同类测试和训练实现。

### 2.2 算法参考：Mattral/rlpost

- GitHub：<https://github.com/Mattral/rlpost>
- License：Apache-2.0。
- 主要用途：理解和验证底层算法，不作为主训练框架。
- 重点文件：
  - `sft_engine.py`：Completion-token SFT。
  - `reward_engine.py`：Bradley-Terry Reward Model。
  - `dpo_engine.py`：DPO Log Probability 和 Loss。
  - `ppo_engine.py`：GAE、PPO clipped objective、Value Loss、Entropy、KL。
  - `ops.py`：Log Probability 与 response mask 对齐。
- 已知局限：项目 README 声明 CPU 单元测试范围较完整，但没有 GPU benchmark；部分非 tiny 训练入口仍有未完成事项。因此只把它作为算法阅读、单元测试和公式核对参考，不能直接声称它已验证生产 GPU 训练。

### 2.3 工程结构参考：sudsho/lora-dpo-finetuning-pipeline

- GitHub：<https://github.com/sudsho/lora-dpo-finetuning-pipeline>
- License：MIT。
- 主要用途：参考配置管理、训练脚本、日志、Adapter 管理、测试和目录组织。
- 重点文件：`configs/`、`src/data.py`、`src/sft.py`、`src/dpo.py`、`src/eval.py`、`src/merge.py`、`tests/`。
- 已知局限：
  - 它的 SFT 和 DPO 默认是两个独立训练分支；DPO 默认针对原始 Base，而不是自动接在 SFT 后面。
  - 其 tiny CPU smoke 不代表真实模型训练和 vLLM 部署已经验证。
  - 默认 1.5B 4-bit 配置需要的显存高于本地 6GB。
- 使用方式：只借鉴工程组织和测试思路；不照搬其训练拓扑。

### 2.4 改编规范

在网页上阅读参考仓库的代码和测试。PostTrainLab 使用自己的仓库、实现、测试入口和实验记录。参考链接、阅读记录及参考项目名称保留在本地实施计划或项目仓库以外的笔记。这份实施计划随本地协作使用。初始化仓库时，将它加入本地 Git 排除规则并检查暂存文件。

在 PostTrainLab 中独立编写等价 Smoke Test，验证数据接口、训练调用、参数更新及必要的保存和加载。实验报告记录本项目实际执行的命令和结果。


---

## 3. 总体算法架构

### 3.1 四条主线之间的关系

```text
Base Model
└── SFT Checkpoint
    ├── DPO：训练 Policy，冻结 SFT Reference → DPO Policy
    ├── Reward Model：复制 SFT 骨干，加评分头并训练
    │   └── 冻结后为 PPO 的生成回答打分
    └── PPO：从 SFT 初始化 Policy，冻结 SFT Reference
        └── 使用 Reward Model 与可训练 Value 更新 → PPO Policy

Base / SFT / DPO Policy / PPO Policy → 统一生成评测
Reward Model                        → 独立偏好评测
```

**重要：**

- SFT 是后续偏好优化的起点。
- Reward Model 是 PPO 的奖励信号来源。
- DPO 直接使用偏好对，不需要单独训练 Reward Model。
- PPO 使用 Policy、冻结 Reference、Reward Model 和 Value Head/Critic。
- Reward Model 是评分模型，不应被当作与 Base/SFT/DPO/PPO 同类的文本生成模型。
- DPO 和 PPO 应从同一个 SFT checkpoint 出发，才能尽可能公平地比较。

### 3.2 各阶段模型权重关系

#### SFT

```text
Base Model
   └── train LoRA Adapter
          └── SFT Adapter
```

#### Reward Model

```text
SFT Checkpoint
   └── Copy SFT Backbone + Scalar Reward Head
          └── Train on Chosen / Rejected Pairs
                 └── Reward Model
```

Reward Model 的输入是 Prompt + Response，输出一个标量分数。以本项目的 SFT checkpoint 初始化骨干，继承已经学到的指令和回答表示，再用偏好对训练评分模型。训练期间 Reward Model 与 SFT Policy 各自保存权重。PPO 从同一个 SFT checkpoint 初始化 Policy 和 Reference，冻结训练好的 Reward Model，用它为 rollout 打分。记录 SFT checkpoint、评分头和 RM 配置的对应关系。

这种初始化与 InstructGPT 的做法一致，在 SFT 骨干上加标量头并学习成对偏好。Llama 2 也从聊天模型 checkpoint 初始化奖励模型。首版将上述选择与理由写入 项目架构文档，并在《学习笔记》中保留模型角色及训练顺序的解释。[InstructGPT `3.5](https://arxiv.org/pdf/2203.02155#page=8) · [Llama 2 `3.2.2](https://arxiv.org/pdf/2307.09288)

#### DPO

```text
SFT Model
   ├── Policy：可训练
   └── Reference：冻结
          │
          ▼
       DPO Update
          │
          ▼
       DPO Model
```

如果采用 PEFT Adapter Disable 作为 Reference，必须验证关闭 Policy Adapter 后得到的确实是 SFT Reference。若使用独立 Reference Model，则应加载同一 SFT checkpoint 并冻结参数。

#### PPO

```text
SFT Model
   ├── Policy + Value Head：Policy 可训练，Value Head 可训练
   ├── Reference：冻结 SFT Policy
   └── Reward Model：冻结
           │
           ▼
      Rollout Generation
           │
           ▼
      Reward + KL / GAE
           │
           ▼
       PPO Update
           │
           ▼
       PPO Policy
```

必须在训练前检查：

- Policy LoRA 参数 `requires_grad=True`。
- Value Head 参数可训练。
- Reference 参数全部冻结。
- Reward Model 参数全部冻结。
- Optimizer 确实包含 Policy 和 Value 的可训练参数。
- 训练后 Policy 参数确实变化。

---

## 4. 技术栈与学习清单

### 4.1 核心技术栈

| 技术 | 项目用途 | 需要掌握的程度 |
| --- | --- | --- |
| Python | 项目主语言 | 能读懂、修改、编写模块 |
| PyTorch | Tensor、梯度、训练循环 | 理解训练过程和张量维度 |
| Transformers | 模型、Tokenizer、生成 | 熟悉加载、训练、推理 |
| PEFT | LoRA / QLoRA | 理解 Adapter 注入、保存、加载 |
| TRL | SFT、Reward、DPO、PPO | 能读懂 Trainer 参数和训练流程 |
| Datasets | 加载、映射、过滤数据 | 能独立处理 Dataset |
| Accelerate | 设备和训练配置 | 理解单卡/多卡基本配置 |
| NumPy / Pandas | 数据统计和分析 | 能完成数据处理任务 |
| Pydantic | 配置和数据校验 | 能看懂模型定义与校验 |
| PyYAML | YAML 配置读取 | 能修改配置 |
| RapidFuzz | 近似重复检测 | 能使用并理解阈值 |
| Sentence Transformers | 语义相似度去重（可选） | 理解 Embedding 相似度 |
| Matplotlib | 训练曲线和分布图 | 能绘制和解读图表 |
| Scikit-learn | 分类指标、统计分析 | 会调用常见指标 |
| unittest | 单元测试和集成测试 | 会运行、读懂、补充测试 |
| W&B / TensorBoard | 实验追踪 | 会记录、比较训练实验 |
| Git / GitHub | 版本管理 | 会分支、提交、回滚、写 README |

### 4.2 可选工程技术栈

| 技术 | 是否第一版必须 | 作用 |
| --- | --- | --- |
| FastAPI | 否 | 提供模型推理 API |
| Docker | 否 | 环境封装和部署 |
| vLLM | 否 | 高吞吐推理服务 |
| GitHub Actions | P1 | 自动化测试 |
| Ruff | P1 | 代码格式与静态检查 |
| MLflow | 否 | 实验追踪备选 |
| DeepSpeed | P2 | 大模型分布式训练 |
| Ray | P2 | 分布式任务调度 |

第一版不要为了"技术栈多"而引入与后训练主线无关的服务。先保证算法、数据和评测质量。

### 4.3 必须补齐的知识点

- [x] Python 类、模块、异常处理、配置文件。
- [x] PyTorch `nn.Module`、autograd、optimizer、loss。
- [x] `Dataset`、`DataLoader`、collator。
- [x] Transformer 的 logits、labels、attention_mask。
- [x] Causal LM 的 shift：位置 t 的 logits 预测位置 t+1。
- [x] Tokenizer、Chat Template、Padding、Truncation。
- [x] LoRA 的 A/B 矩阵、rank、alpha、dropout。
- [x] 量化、Gradient Checkpointing、Gradient Accumulation。
- [x] SFT Completion-only Loss。
- [x] Reward Model 的 Bradley-Terry Loss。
- [x] DPO 的 Policy、Reference、Log Probability 和 Beta。
- [x] PPO 的 Rollout、Reward、KL、GAE、Advantage、Value、Clip。
- [x] 训练评测的 Train/Validation/Test 划分。
- [x] 实验复现、随机种子、配置快照和模型版本管理。

不需要在项目启动前把所有知识学完。按照开发模块，在用到时学习。

---

## 5. 环境与硬件配置

### 5.1 当前硬件约束

目标本地环境：

- Windows 10 / Windows 桌面环境。
- NVIDIA GeForce RTX 3060 Laptop GPU。
- 6GB 显存。
- 已有 Conda 使用经验。
- 之前 MiniLoRA 环境使用 Python 3.10；其中 Transformers 版本为 5.x。

**不要复用 MiniLoRA 环境。** PostTrainLab 单独创建环境，避免旧项目依赖被破坏。

### 5.2 推荐执行策略

| 任务 | 本地 Windows | WSL2/Linux | 云 GPU |
| --- | --- | --- | --- |
| 数据清洗 | 推荐 | 推荐 | 可选 |
| CPU 单元测试 | 推荐 | 推荐 | 不需要 |
| 0.5B 小模型推理 | 可尝试 | 推荐 | 可选 |
| LoRA SFT | 视显存情况 | 推荐 | 可选 |
| Reward Model | 小规模尝试 | 推荐 | 推荐备选 |
| DPO | 小规模尝试 | 推荐 | 推荐备选 |
| 小规模真实 PPO | 测过显存再运行 | 本地 GPU 可用时尝试 | 本地显存不足时使用，见附录 A |
| vLLM | 不作为本地首选 | 推荐 | 可选 |

Windows 可以作为代码编辑和数据处理环境。若 BitsAndBytes、PPO 或依赖安装遇到平台兼容问题，优先切换到 WSL2 Ubuntu 或 Linux 云 GPU，而不是在 Windows 原生环境里反复折腾。

### 5.3 建立独立 Conda 环境

使用 Python 3.11，独立 Conda 环境命名为 `posttrainlab`。

### 5.4 依赖版本策略

PyTorch 固定为 `torch==2.14.1+cu130`。其余依赖从当时的最新版本开始解析，遇到冲突时依据本项目实际使用的 API 和平台选择兼容版本。用 `requirements-lock.txt` 的 `==` 条目记录通过 Smoke Test 的版本。

### 5.5 6GB 显存起步参数

以下仅为起步尝试值，实际以训练时显存峰值和是否 OOM 为准：

| 参数 | 起步值 |
| --- | --- |
| 模型 | Qwen2.5-0.5B |
| Quantization | 4-bit（平台支持时） |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Per-device batch size | 1 |
| Gradient accumulation | 8 或 16 |
| Max sequence length | 512 |
| Gradient checkpointing | 开启（确认梯度正常） |
| use_cache | 训练时关闭 |
| Precision | 先检查 BF16 支持；不支持时用 FP16 |
| DataLoader workers | Windows 初期设为 0 |

降低显存占用的顺序：

1. 降低 `max_seq_length`。
2. 保持 batch size 为 1。
3. 增加梯度累积。
4. 使用 LoRA / QLoRA。
5. 开启 Gradient Checkpointing。
6. 检查是否不必要地同时常驻多个模型。
7. 仍然 OOM 时使用云 GPU。

PPO 需要同时涉及 Policy、Reference、Reward、Value 和生成缓存，不能简单认为"0.5B + 4bit 一定能在 6GB 上完整运行"。

---

## 6. 项目目录结构

目标目录如下。开发时逐步创建，不要一次性生成大量空文件。

```text
PostTrainLab/
│
├── README.md
├── 学习笔记.md
├── pyproject.toml
├── requirements-lock.txt
├── .gitignore
├── .env.example
│
├── configs/
│   ├── base.yaml
│   ├── data_sft.yaml
│   ├── data_preference.yaml
│   ├── sft.yaml
│   ├── reward.yaml
│   ├── dpo.yaml
│   ├── ppo.yaml
│   └── evaluation.yaml
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   │   ├── sft/
│   │   └── preference/
│   ├── evaluation/
│   └── manifests/
│
├── scripts/
│   ├── inspect_dataset.py
│   ├── prepare_sft_data.py
│   ├── prepare_preference_data.py
│   ├── analyze_data.py
│   ├── train_sft.py
│   ├── train_reward.py
│   ├── train_dpo.py
│   ├── train_ppo.py
│   ├── evaluate_models.py
│   └── smoke_test.py
│
├── src/
│   └── posttrainlab/
│       ├── __init__.py
│       ├── config.py
│       ├── data/
│       │   ├── loaders.py
│       │   ├── schema.py
│       │   ├── cleaning.py
│       │   ├── dedup.py
│       │   ├── quality.py
│       │   ├── split.py
│       │   └── statistics.py
│       ├── models/
│       │   ├── load_model.py
│       │   ├── load_tokenizer.py
│       │   └── adapters.py
│       ├── trainers/
│       │   ├── sft_trainer.py
│       │   ├── reward_trainer.py
│       │   ├── dpo_trainer.py
│       │   └── ppo_trainer.py
│       ├── algorithms/
│       │   ├── reward_loss.py
│       │   ├── dpo_loss.py
│       │   ├── log_probs.py
│       │   ├── ppo_objective.py
│       │   └── gae.py
│       ├── evaluation/
│       │   ├── generation.py
│       │   ├── preference_metrics.py
│       │   ├── capability_metrics.py
│       │   ├── judge.py
│       │   └── compare.py
│       └── utils/
│           ├── logging.py
│           ├── seed.py
│           ├── device.py
│           ├── checkpoint.py
│           └── run_info.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── smoke/
│   └── fixtures/
│
├── experiments/
│   ├── sft/
│   ├── reward/
│   ├── dpo/
│   └── ppo/
│
├── outputs/
│   ├── models/
│   ├── logs/
│   ├── figures/
│   ├── tables/
│   └── samples/
│
└── docs/
    ├── ARCHITECTURE.md
    ├── DATA_CARD.md
    ├── DATA_QUALITY_REPORT.md
    ├── EXPERIMENTS.md
    ├── RESULTS.md
    └── LIMITATIONS.md
```

### 6.1 目录职责

- `configs/`：所有可变训练参数，不在代码中散落硬编码。
- `data/raw/`：原始数据，只读，不手工覆盖。
- `data/interim/`：格式转换后的中间数据。
- `data/processed/`：最终训练数据。
- `data/manifests/`：数据版本、来源、许可证和统计。
- `scripts/`：命令行入口。
- `src/posttrainlab/data/`：数据加载、清洗、去重、划分。
- `src/posttrainlab/models/`：模型、Tokenizer、Adapter 加载。
- `src/posttrainlab/trainers/`：四种训练流程。
- `src/posttrainlab/algorithms/`：核心公式和可单独测试的算法实现。
- `src/posttrainlab/evaluation/`：模型生成、指标和对比。
- `tests/`：数据、公式、模型加载和训练 Smoke Test。
- `outputs/`：运行产物，不直接提交 Git。
- `docs/`：项目架构、数据卡、实验报告与局限。
- `README.md`：面向使用者和复现者，说明项目目标、架构、安装、运行入口、结果和限制。
- `学习笔记.md`：面向学习和面试复盘，记录算法原理、权重关系、设计取舍、出错原因及验证方法。

### 6.2 预期命令行入口

当对应脚本开发完成后，统一使用以下命令风格：

```powershell
# 下载官方数据抽样，再查看字段与样本
python scripts/download_datasets.py --mode audit
python scripts/inspect_dataset.py --dataset-id HuggingFaceH4/ultrachat_200k

# 下载训练所需的子集，再清洗和统计
python scripts/download_datasets.py --mode train
python scripts/prepare_sft_data.py --config configs/data_sft.yaml
python scripts/prepare_preference_data.py --config configs/data_preference.yaml
python scripts/analyze_data.py --config configs/data_sft.yaml

# 四条训练主线
python scripts/train_sft.py --config configs/sft.yaml
python scripts/train_reward.py --config configs/reward.yaml
python scripts/train_dpo.py --config configs/dpo.yaml
python scripts/train_ppo.py --config configs/ppo.yaml

# 统一评测
python scripts/evaluate_models.py --config configs/evaluation.yaml

# 项目 Smoke Test
python scripts/smoke_test.py
```

这些是 PostTrainLab 的目标命令接口；开发脚本时应保持参数名称一致。某个脚本尚未实现前，不要把命令当作已可运行。

---

## 7. 数据集筛选与最终数据方案

### 7.1 数据选择原则

目标是通用指令遵循与回答质量，不继续沿用医疗问答作为主任务。

优先选择：

- 来源和数据构造方法有说明。
- 许可证清楚。
- 有明确训练/验证/测试划分。
- 任务类型多样。
- 有可解析的 Prompt、Response 或 Chosen、Rejected。
- 数据规模适合小模型实验。
- 能抽样人工检查。
- 不与最终评测集明显重叠。

**数据规模不等于数据质量。** 不因数据集有百万条记录就默认它优于几万条经过筛选的数据。

### 7.2 SFT 候选数据

#### A. HuggingFaceH4/ultrachat_200k

- 地址：<https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k>
- 卡片标注 License：MIT。
- `train_sft`：约 207,865 条。
- `test_sft`：约 23,110 条。
- 语言：英文。
- 结构：多轮 `messages`，包含 role 和 content。
- 特点：从更大的 UltraChat 对话集合中筛选，并进行部分语法和低质量回复过滤。
- 注意：原始对话由 ChatGPT 生成；不能将其理解为全部经过人工逐条事实核验。

**建议：** 作为第一份 SFT 候选数据，抽样审查后选取 5,000～20,000 条开展小模型实验。

#### B. OpenAssistant/oasst1

- 地址：<https://huggingface.co/datasets/OpenAssistant/oasst1>
- 卡片标注 License：Apache-2.0。
- Ready-for-export 数据约 10,364 棵对话树、88,838 条消息。
- 语言覆盖约 35 种，中文消息约 4,962 条。
- 特点：社区参与的多轮对话和人工标注，数据结构包含对话树。
- 注意：不能把所有消息简单当成独立 SFT 样本；需要根据 parent、role、rank/label 等信息重建合理对话路径。

**建议：** 作为补充数据，用于多语言或人工对话样本对照；第一版只选取可可靠解析的对话路径。

#### C. BAAI/COIG（中文候选）

- 地址：<https://huggingface.co/datasets/BAAI/COIG>
- 数据卡标注 Apache-2.0。
- 包含人工核验翻译指令、考试指令、人类价值对齐指令、多轮对话纠错和 LeetCode 指令等子集。
- 注意：数据卡说明其中也包含其他来源的数据，底层来源许可并不完全相同；使用前要检查具体子集及其上游授权。
- 注意：可能含有合成、争议或有害内容，必须抽样检查。

**建议：** 作为中文补充候选，不在未完成子集许可审查前直接加入正式训练集。

#### D. COIG-CQIA

- 候选地址：<https://huggingface.co/datasets/hqili/COIG-CQIA>
- 项目介绍强调中文数据清洗、重构和人工审核。
- 一个整理版本约 49,118 条。
- 许可证状态需要进一步确认，数据卡出现 `More Information Needed`。

**建议：** 质量值得研究，但在许可证没有明确前不纳入正式公开项目数据。

#### 暂不作为第一版主数据的候选

**BelleGroup/train_3.5M_CN**

- 约 3.61M 条，中文。
- 卡片标注 GPL-3.0，并写有研究用途限制。
- 数据规模大，但来源、任务质量和许可证限制需要逐项审查。

**建议：** 不作为第一版主训练集；除非确认项目使用场景和许可证兼容，否则不纳入公开求职项目的默认数据。

### 7.3 DPO / Reward Model 候选数据

#### A. HuggingFaceH4/ultrafeedback_binarized

- 地址：<https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized>
- 卡片标注 License：MIT。
- `train_prefs`：约 61,135 条。
- `test_prefs`：约 2,000 条。
- `train_sft`：约 61,135 条。
- 语言：英文。
- 每个 Prompt 有 Chosen / Rejected。
- 原始 UltraFeedback 包含模型生成回答，由 GPT-4 按 helpfulness、honesty 等维度评分；Binarized 版本选取高分回答作为 Chosen，并从其他回答中抽取 Rejected。
- 数据卡说明曾发现少量标签错误和 TruthfulQA 污染问题，最新版本已修正相关问题；仍需固定 revision 并进行样本审查。

**建议：** 作为第一份 DPO 和 Reward Model 候选数据。使用训练 split 训练，保留其测试 split 或另建独立测试集，禁止把测试样本混入训练。

#### B. Anthropic/hh-rlhf

- 地址：<https://huggingface.co/datasets/Anthropic/hh-rlhf>
- 卡片标注 License：MIT。
- 约 169,352 条记录，主要是英文 chosen/rejected 对话。
- 由人类偏好数据构成，主题包括 helpfulness 和 harmlessness。
- 数据卡明确说明：其偏好数据用于偏好/奖励模型训练；Red Teaming 子集不是用于 SFT 或偏好训练的数据。
- 数据含可能令人不适的内容，需根据项目风险承受度审查。

**建议：** 作为 Reward Model / DPO 的第二份偏好数据候选，或作为跨数据集泛化实验。不要将 Red Teaming 子集混入普通训练。

### 7.4 数据集快速抽样命令

在确认数据集许可和下载策略后，可先用 Hugging Face Datasets 查看数据结构，不要一开始就把所有数据转成训练文件：

```python
from datasets import load_dataset

# SFT 候选
sft_ds = load_dataset("HuggingFaceH4/ultrachat_200k")
print(sft_ds)
print(sft_ds["train_sft"][0])

# Preference 候选
pref_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized")
print(pref_ds)
print(pref_ds["train_prefs"][0])

# 另一份人类偏好候选
hh_ds = load_dataset("Anthropic/hh-rlhf")
print(hh_ds)
print(hh_ds["train"][0])
```

不同数据集的配置名、split 和字段可能变化；以实际加载结果和数据卡为准。第一次只抽样检查，不要立即把整个数据集转成训练数据。

### 7.5 第一版推荐组合

| 用途 | 首选候选 | 备选 | 说明 |
| --- | --- | --- | --- |
| SFT | UltraChat 200k | OASST1 / COIG 子集 | 先抽样，确认任务分布和许可 |
| Reward Model | UltraFeedback Binarized | HH-RLHF | 统一 chosen/rejected 规范 |
| DPO | UltraFeedback Binarized | HH-RLHF | 与 RM 尽量使用同一训练偏好划分，便于比较 |
| PPO Prompt | 偏好训练集中的训练 Prompt | 独立 Prompt 池 | 只使用训练 Prompt，不能读取测试 Prompt |
| Final Evaluation | 自建固定评测 Prompt + 独立公开基准 | — | 对固定 Prompt 的生成结果做人工盲测，评测数据与训练数据分离 |

**最终数据集不是现在就锁死。** 必须先执行第 8 章的数据抽样审查，再决定下载和训练规模。

---

## 8. 数据工程：从原始数据到可训练数据

这是项目的重要亮点。不能只做字段重命名和空值过滤。

### 8.1 数据目录与不可变原则

- [x] 原始数据下载到 `data/raw/`。
- [x] 原始文件只读，不直接修改。
- [x] 清洗结果写入 `data/interim/` 或 `data/processed/`。
- [x] 每个数据集记录源地址、revision、下载日期、license、样本数和本地路径。
- [x] 不把大数据集提交到 GitHub。
- [x] 训练时只读取 manifest 指定的数据版本。

### 8.2 统一 SFT 数据格式

建议规范成：

```json
{
  "id": "unique_id",
  "source": "dataset_name",
  "language": "en",
  "messages": [
    {"role": "user", "content": "Explain what a Python decorator is."},
    {"role": "assistant", "content": "A decorator is ..."}
  ],
  "metadata": {
    "task_category": "explanation"
  }
}
```

如果原数据只有 instruction/input/output，先转换为规范的 user/assistant 对话结构。

### 8.3 统一偏好数据格式

```json
{
  "id": "unique_id",
  "source": "dataset_name",
  "prompt": [
    {"role": "user", "content": "How can I learn Python?"}
  ],
  "chosen": [
    {"role": "assistant", "content": "Start with ..."}
  ],
  "rejected": [
    {"role": "assistant", "content": "Just memorize code."}
  ],
  "metadata": {
    "language": "en",
    "preference_source": "human_or_model_judgment"
  }
}
```

要求：

- chosen 和 rejected 必须对应同一个 Prompt。
- 两个回答都非空。
- 两个回答不能完全相同。
- 不能把 prompt 本身算入 response-only loss。
- 不要在没有证据时将数据来源的模型评分写成"人工偏好"。

### 8.4 清洗流程

按以下顺序执行：

#### Step 1：字段和格式校验

- [x] 必须字段是否存在。
- [x] 字段类型是否正确。
- [x] messages 是否为列表。
- [x] role 是否合法。
- [x] content 是否为字符串。
- [x] Prompt 和回答是否非空。
- [x] chosen/rejected 是否完整。
- [x] 是否存在无法解析的 JSON。
- [x] 是否存在非法 Unicode 或异常控制字符。

工具：Python、Pydantic。

#### Step 2：文本规范化

- [x] 统一换行符。
- [x] 清理首尾空白。
- [x] 处理连续空白，但保留有意义的换行。
- [x] 处理 HTML/XML 垃圾标记。
- [x] 保留代码块、Markdown、列表和结构化文本。
- [x] 不随意删除标点、数字、公式和特殊 Token。
- [x] 不将不同语言强制转换成同一种语言。

#### Step 3：无效样本过滤

- [x] 空 Prompt。
- [x] 空 Answer。
- [x] 明显乱码。
- [x] 只有无意义字符。
- [ ] 大量重复字符。
- [ ] 明显截断或只包含模板占位符。
- [ ] 不符合目标任务的数据。
- [x] 超过模型长度限制且无法合理截断的数据。

#### Step 4：精确去重

- [x] 用规范化后的首条 user 消息作为精确匹配键。
- [x] Preference 中检查同一 Prompt 的重复偏好对。
- [x] 跨数据源检查重复 Prompt。
- [x] 记录去重前后数量。

可用字典或集合记录已见过的 Prompt。

#### Step 5：近似去重

第一版可以使用 RapidFuzz：

- [x] 对规范化文本计算相似度。
- [x] 对同一 Prompt 的近似重复样本进行聚类或过滤。
- [ ] 设定阈值前先人工抽样。
- [x] 记录被过滤样本及原因。

P1 可增加 Sentence Transformers Embedding：

- [ ] 计算 Prompt 向量。
- [ ] 计算余弦相似度。
- [ ] 对高相似 Prompt 聚类。
- [ ] 只把语义相似度作为辅助信号，不直接删除所有相似问题。

#### Step 6：长度过滤

- [x] 使用目标模型 Tokenizer 统计 Prompt Token 数。
- [x] 统计 Response Token 数。
- [x] 统计总 Token 数。
- [x] 绘制长度分布。
- [x] 设置合理最大长度。
- [x] 检查截断是否把回答主体截掉。
- [x] 记录被过滤的原因。

不能只使用字符数判断模型输入长度。

#### Step 7：任务分布分析

至少统计：

- [x] 样本总数。
- [x] 语言比例。
- [x] 任务类别比例。
- [x] Prompt 长度分布。
- [x] Answer 长度分布。
- [x] 不同来源样本比例。
- [x] 重复样本比例。
- [x] 无效样本比例。
- [x] 清洗前后样本保留率。

#### Step 8：质量抽样审查

每个候选数据集至少抽取 100～200 条，人工检查：

| 检查维度 | 判断问题 |
| --- | --- |
| 指令有效性 | 用户问题是否清楚？ |
| 回答相关性 | 回答是否真正回答问题？ |
| 正确性 | 是否存在明显事实或逻辑错误？ |
| 完整性 | 回答是否被截断？ |
| 表达质量 | 是否存在大量重复、废话或模板化？ |
| 多样性 | 是否大量重复同一种任务？ |
| 安全性 | 是否存在不适合目标训练的内容？ |
| 偏好合理性 | Chosen 是否真的优于 Rejected？ |

评分可以使用 1～5 分，但必须保存评分规则，不能只保留一个平均分。

模型辅助评分只能用于筛选和排序，最终需要抽样人工检查。

#### Step 9：数据划分与泄漏检查

- [x] 先按规范化后的首条 user 消息分组。
- [x] 同一 Prompt 的不同回答不能分别进入 Train 和 Test。
- [x] 近似重复 Prompt 不应跨集合。
- [x] SFT、Preference、Evaluation 数据之间做交叉去重。
- [x] Train / Validation / Test 的数量和比例写入报告。
- [x] 固定随机种子。
- [x] 最终 Test 不参与调参。

推荐初始划分：

- Train：80%。
- Validation：10%。
- Test：10%。

如果数据集已有官方 Test，先检查其构造方式和污染风险，不要无条件重新打乱。

### 8.5 数据质量报告

输出：

```text
outputs/
└── data_quality/
    ├── sft_before_after.csv
    ├── preference_before_after.csv
    ├── length_distribution.png
    ├── category_distribution.png
    ├── duplicate_report.json
    ├── rejected_samples.jsonl
    └── DATA_QUALITY_REPORT.md
```

验收：

- [x] 每个过滤规则都有统计数量。
- [x] 能追溯每条数据来源。
- [x] 清洗流程可重复执行。
- [x] 相同输入、相同配置、相同版本能产生一致结果。
- [x] 训练集与测试集不存在明显重复。
- [x] 数据抽样记录保存在报告中。v1 原有 240 条复核记录已对账并抽查，清洗规则和去重案例由 Codex 补核。 [数据阶段复查](docs/JUDGE_REVIEW.md)

---

## 9. SFT：监督微调模块

### 9.1 目标

让模型更好地理解通用指令并生成符合要求的回答。

### 9.2 训练流程

```text
Base Model
    ↓
Load Tokenizer
    ↓
Load Clean SFT Dataset
    ↓
Apply Chat Template / Format
    ↓
Tokenization
    ↓
Build Attention Mask and Labels
    ↓
Completion-only Loss
    ↓
LoRA / QLoRA Training
    ↓
Validation
    ↓
Save SFT Adapter + Run Metadata
```

### 9.3 关键知识点

- [x] `AutoTokenizer.from_pretrained()`。
- [x] `AutoModelForCausalLM.from_pretrained()`。
- [x] `apply_chat_template()`。
- [x] `input_ids`、`attention_mask`、`labels`。
- [x] Causal LM 的 next-token prediction。
- [x] Prompt mask 与 Completion mask。
- [x] `labels=-100` 的作用。
- [x] LoRA target modules。
- [x] `TrainingArguments` / `SFTConfig`。
- [x] `Trainer` / `SFTTrainer`。
- [x] `save_pretrained()` 和 Adapter 加载。

### 9.4 Completion-only Loss

训练目标应该明确回答部分是否参与损失。

本项目的 SFT 使用 Completion-only Loss，只对 Assistant Completion 计算损失。

```math
\mathcal{L}_{\mathrm{SFT}} = -\frac{1}{N}
\sum_{t \in \mathrm{completion}} \log P_\theta(x_t \mid x_{<t})
```

Prompt 部分的 labels 设置为 `-100`，由 CrossEntropyLoss 忽略。

必须测试：

- [x] Prompt Token 不参与 Loss。
- [x] Answer Token 参与 Loss。
- [x] Padding Token 不参与 Loss。
- [x] Shift 后 mask 与 logits 对齐。
- [x] 第一位 Assistant Token 不被意外遗漏。

### 9.5 初始训练配置

以下是起步值，必须通过 Smoke Test 和验证集调整：

| 参数 | 初始建议 |
| --- | --- |
| Base Model | Qwen2.5-0.5B |
| PEFT | LoRA |
| LoRA r | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Learning Rate | 从 1e-4～2e-4 量级尝试 |
| Batch Size | 1 |
| Gradient Accumulation | 8～16 |
| Max Length | 512 |
| Epoch | 1～2 |
| Warmup Ratio | 0.03～0.1 |
| Weight Decay | 0～0.01 |
| Evaluation | 按固定 Step 或 Epoch |

不要把这些数值当作最终最优参数。

### 9.6 SFT 必须记录的指标

- Train Loss。
- Eval Loss。
- Learning Rate。
- Gradient Norm。
- Token 数量。
- 训练耗时。
- 显存峰值。
- 最佳 Checkpoint。
- 训练数据版本和样本数。

### 9.7 SFT 验收清单

- [x] Base Model 能正常加载。
- [x] Tokenizer 与模型一致。
- [x] LoRA Adapter 成功注入。
- [x] 能统计可训练参数数量。
- [x] 数据格式符合训练器要求。
- [x] Completion-only mask 通过单元测试。
- [x] 完成一次真实训练。
- [x] 保存 Adapter 和 Tokenizer。
- [x] 能重新加载 Adapter 并生成回答。
- [x] 有 Train/Eval Loss 曲线。
- [x] Base 与 SFT 使用同一 Prompt 集进行比较。
- [x] 输出至少 20 条案例对比。

---

## 10. Reward Model：奖励模型模块

### 10.1 目标

训练一个能够判断两个回答相对质量的评分模型。

输入：

- Prompt。
- Chosen Response。
- Rejected Response。

输出：

- `r_chosen`。
- `r_rejected`。

希望：

```math
r_\phi(x,y_w) > r_\phi(x,y_l)
```

### 10.2 Bradley-Terry Loss

```math
\mathcal{L}_{\mathrm{RM}}
= -\mathbb{E}_{(x,y_w,y_l)}
\left[\log \sigma\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right)\right]
```

其中：

- $r_\phi$：Reward Model。
- $y_w$：Chosen。
- $y_l$：Rejected。
- $\sigma$：Sigmoid。

### 10.3 训练流程

```text
Preference Dataset
       ↓
Normalize Prompt / Chosen / Rejected
       ↓
Tokenize Chosen and Rejected
       ↓
Initialize Sequence Classification Backbone from SFT
       ↓
Scalar Reward Head
       ↓
Pairwise Bradley-Terry Loss
       ↓
Training + Validation
       ↓
Save Reward Model
```

### 10.4 需要掌握

- [x] `AutoModelForSequenceClassification`。
- [x] `num_labels=1`。
- [x] Reward Head。
- [x] Chosen / Rejected 配对输入。
- [x] Bradley-Terry Model。
- [x] Pairwise Loss。
- [x] Reward Accuracy。
- [x] Reward Margin。
- [x] Reward Model 的泛化问题。

### 10.5 必须记录的指标

| 指标 | 解释 |
| --- | --- |
| Train Loss | 训练偏好损失 |
| Eval Loss | 验证集偏好损失 |
| Pairwise Accuracy | Chosen 得分高于 Rejected 的比例 |
| Reward Margin | `r_chosen - r_rejected` |
| Reward Distribution | 两类回答的分数分布 |
| Score by Length | 检查奖励是否偏好长回答 |

Pairwise Accuracy 的计算：

```math
\mathrm{Accuracy} = \frac{1}{N}\sum_{i=1}^{N}
\mathbb{1}\left[r_w^{(i)} > r_l^{(i)}\right]
```

### 10.6 Reward Model 验收

- [x] 训练从指定 SFT checkpoint 初始化评分骨干，并记录该 checkpoint。
- [x] 输入 Prompt、Chosen、Rejected 格式正确。
- [x] 模型输出一个标量分数。
- [x] Loss 计算正确。
- [x] Chosen / Rejected 顺序交换时，Loss 和标签逻辑正确。
- [x] 训练集和测试集没有 Prompt 泄漏。
- [x] 能计算 Pairwise Accuracy。
- [x] 能绘制 Reward Margin 分布。
- [x] 保存模型和配置。
- [x] 能独立加载 Reward Model 给新回答评分。
- [x] 由 Codex 按规约逐条复核误判样本。共 30 条记录，按样本 ID 去重为 18 题。 [Reward Model 误判盲审](docs/JUDGE_REVIEW.md)

注意：Reward Model 分数不是绝对的回答质量分数。它主要学习训练数据中的相对偏好，可能存在长度偏差、风格偏差和 Reward Hacking。

---

## 11. DPO：直接偏好优化模块

### 11.1 目标

使用 Chosen / Rejected 偏好对直接优化 SFT Policy，不单独训练 Reward Model。

### 11.2 DPO 训练流程

```text
SFT Model
   ├── Policy Model：可训练
   └── Reference Model：冻结
             │
Preference Dataset
             │
             ▼
       Prompt / Chosen / Rejected
             │
             ▼
     Policy Log Probabilities
             +
     Reference Log Probabilities
             │
             ▼
          DPO Loss
             │
             ▼
       Update Policy
             │
             ▼
         DPO Adapter
```

### 11.3 核心公式

```math
\mathcal{L}_{\mathrm{DPO}} = -\mathbb{E}\left[
\log \sigma\left(
\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]\right)\right]
```

其中：

- $\pi_\theta$：可训练 Policy。
- $\pi_{\mathrm{ref}}$：冻结 Reference，初始化为 SFT 模型。
- $y_w$：Chosen。
- $y_l$：Rejected。
- $\beta$：DPO 温度/约束强度相关超参数。

注意：DPO 的 Beta 与 PPO 的 KL 系数不是同一个参数。

### 11.4 Log Probability 必须正确

对每个 Token：

```math
\log P(x_t \mid x_{<t})
```

通过 logits 的 LogSoftmax 和目标 Token Gather 得到。

要求：

- [x] logits 与 targets 做 causal shift。
- [x] Prompt 部分不计入 Response Log Probability。
- [x] Padding 部分不计入。
- [x] 只对 Completion Token 求和或采用明确一致的归约方式。
- [x] Policy 和 Reference 使用同一 Tokenizer、输入格式和 mask。
- [x] 不能混淆 Token 平均与序列求和。
- [x] 训练前 Policy 与 Reference 一致时，DPO 的初始偏好差异应接近 0，标准 sigmoid loss 通常接近 $\ln 2$。

### 11.5 DPO 实现方式

优先使用与锁定 TRL 版本兼容的 `DPOTrainer`，并编写本项目的 `dpo_loss.py`，用于理解和测试公式。

对于 PEFT：

- [x] 明确 Policy Adapter 的来源是 SFT Adapter。
- [x] 明确 Reference 如何实现：独立冻结 SFT 模型，或通过正确的 Adapter Disable 机制。
- [x] 验证 Reference 参数不更新。
- [x] 验证 Policy Adapter 参数更新。
- [x] 推理时按训练方式加载权重，并在模型清单中记录依赖关系。

继续训练 SFT Adapter 的副本时，将最终 Adapter 加载到原始 Base 上。如果先把 SFT Adapter 合并进 Base，再训练新的 DPO Adapter，则把新 Adapter 加载到合并后的 SFT 骨干上。两种方式均使用同一个初始 SFT 策略作为冻结 Reference。

### 11.6 DPO 实验

至少完成：

- [x] Beta = 0.05。
- [x] Beta = 0.1。
- [x] Beta = 0.2。

三组实验固定数据、训练步数、随机种子和评测集，使 Beta 成为主要变化因素。

记录：

- DPO Loss。
- Chosen Reward。
- Rejected Reward。
- Reward Margin。
- Preference Accuracy。
- Policy/Reference KL。
- 输出长度。
- 重复率和拒答比例。

### 11.7 DPO 验收

- [x] 从 SFT Checkpoint 初始化。
- [x] Reference 正确且冻结。
- [x] Policy 正确且可训练。
- [x] Prompt / Chosen / Rejected 对齐。
- [x] Log Probability 通过单元测试。
- [x] DPO Loss 通过数值测试。
- [x] 完成至少一次真实训练。
- [x] 保存 DPO Adapter。
- [x] 能正确加载最终 DPO 模型。
- [x] 完成 Beta 对比。
- [x] Base/SFT/DPO 使用相同测试 Prompt 比较。

---

## 12. PPO：近端策略优化模块

### 12.1 目标

使用 Reward Model 为 Policy 的生成结果打分，再通过 PPO 更新 Policy。

PPO 是本项目最复杂的模块，第一版必须先确保算法和参数更新正确，再追求训练规模。

### 12.2 四个模型组件

| 组件 | 作用 | 是否训练 |
| --- | --- | --- |
| Policy | 根据 Prompt 生成回答 | 是 |
| Reference | 约束 Policy 不偏离 SFT 太远 | 否 |
| Reward Model | 对生成回答评分 | 否 |
| Value Model / Critic | 估计状态价值 | 是 |

### 12.3 PPO 训练流程

```text
SFT Policy
   │
   ├── Frozen Reference
   │
   ├── Trainable Policy + Value Head
   │
   └── Frozen Reward Model
          │
          ▼
     Sample Prompts
          │
          ▼
     Policy Generate
          │
          ▼
     Rollout Sequences
          │
          ├── Policy Log Prob
          ├── Reference Log Prob
          ├── Reward Score
          └── Value Prediction
                  │
                  ▼
           Reward / KL
                  │
                  ▼
                 GAE
                  │
                  ▼
              Advantage
                  │
                  ▼
             PPO Update
                  │
                  ▼
          Updated Policy
```

### 12.4 PPO 关键知识点

- [x] Rollout。
- [x] Policy Log Probability。
- [x] Reference Log Probability。
- [x] Reward Score。
- [x] KL Penalty。
- [x] Value Function。
- [x] TD Error。
- [x] GAE。
- [x] Advantage。
- [x] Probability Ratio。
- [x] Clipped Surrogate Objective。
- [x] Value Loss。
- [x] Entropy Bonus。
- [x] PPO Epoch / Mini-batch。

### 12.5 GAE

```math
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
```

```math
A_t = \delta_t + \gamma\lambda\delta_{t+1}
+ (\gamma\lambda)^2\delta_{t+2} + \cdots
```

需要理解：

- Reward 是什么。
- Value 预测什么。
- TD Error 如何产生。
- Advantage 为什么用于 Policy 更新。
- $\gamma$ 和 $\lambda$ 分别控制什么。

### 12.6 PPO Clipped Objective

```math
L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\left[
\min\left(
r_t(\theta)A_t,\,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t
\right)\right]
```

其中：

```math
r_t(\theta) =
\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}
```

本项目的 PPO 训练使用本地 PyTorch 循环，动作剪切项加半均方 Value Loss 并减去熵奖励，KL 惩罚进入 rollout 奖励。落地前参考了旧版 TRL PPO 的 rollout、GAE 和剪切计算。 [TRL PPO 参考代码](https://github.com/huggingface/trl/blob/v0.26.1/trl/experimental/ppo/ppo_trainer.py)

### 12.7 PPO 参数与训练前后检查

- [x] Policy 的 LoRA 参数 `requires_grad=True`。
- [x] Value Head 参数 `requires_grad=True`。
- [x] Reference 参数 `requires_grad=False`。
- [x] Reward Model 参数 `requires_grad=False`。
- [x] Optimizer 包含 Policy 和 Value 的可训练参数。
- [x] Policy 与 Reference 初始权重对应正确。
- [x] Rollout 的 Response Mask 与 Logits Shift 对齐。
- [x] Reward 只作用于正确的生成部分。
- [x] KL 计算方式与配置一致。
- [x] GAE 使用固定 rollout 的 old values。
- [x] 训练前后 Policy Adapter 权重确实变化。

特别注意：PEFT 加载 Adapter 时，`is_trainable` 默认行为可能导致 Policy Adapter 冻结。必须显式检查，而不能只凭 `trainer.train()` 没有报错就认为 PPO 正常更新。

### 12.8 PPO 需要记录的指标

| 指标 | 作用 |
| --- | --- |
| Mean Reward | 观察奖励变化 |
| KL Divergence | 观察 Policy 偏离 Reference 的程度 |
| Policy Loss | Policy 更新情况 |
| Value Loss | Value 估计误差 |
| Entropy | 观察输出分布和探索情况 |
| Clip Fraction | 观察被 Clip 的比例 |
| Response Length | 检查长度膨胀 |
| Reward by Length | 检查奖励是否偏向长回答 |
| Repetition Rate | 检查重复生成 |
| Refusal Rate | 检查拒答比例变化 |

### 12.9 PPO 实验与验收

**一、Tiny PPO 验证（P0）**

- [x] 用 Tiny Model 完成一次端到端 Smoke Test，跑通 rollout、Reward、KL、GAE 和 PPO Update。
- [x] 验证 Policy 和 Value 参数更新，Reference 和 Reward Model 保持冻结。
- [x] 验证 Loss 和 Reward 均为有限值，并输出 Reward、KL 和长度日志。

**二、小规模真实 PPO（P0）**

- [x] 从与 DPO 相同的真实 SFT checkpoint 初始化 Policy 和冻结 Reference，加载训练好的冻结 Reward Model。
- [x] 对训练划分中的 Prompt 完成小规模 PPO。根据本地短跑的显存峰值决定执行环境，显存不足时按附录 A 切到云 GPU。
- [x] 保存并重新加载最终 PPO Policy，记录参数更新、训练配置、Reward、KL、Loss 和生成长度。
- [x] 把真实 PPO Policy 纳入统一评测和 E5。分别保存 Tiny 测试日志和真实训练日志。

**进阶实验（P1）**

- [ ] 研究 KL 系数和 Clip 参数变化。
- [ ] 深入分析 Reward Hacking 和 Verbosity Bias。


---

## 13. 统一模型评测体系

### 13.1 评测模型

至少纳入：

- Base Model。
- SFT Model。
- DPO Model。
- PPO Model。

Reward Model 单独评测，不参与生成模型的同类排名。

### 13.2 统一评测原则

- [x] 所有模型使用相同 Prompt。
- [x] 使用同一 Tokenizer 或明确记录各自版本。
- [x] 使用相同生成参数。
- [x] 固定随机种子；随机生成任务可进行多次采样。
- [x] 不将训练 Prompt 用于最终 Test。
- [x] 保存每个模型的原始回答。
- [x] 评测脚本能重复运行。
- [x] 输出 JSONL、CSV 和 Markdown 报告。

### 13.3 评测维度

| 维度 | 评测内容 | 适用模型 |
| --- | --- | --- |
| 指令遵循 | 是否遵守明确约束、格式和要求 | Base/SFT/DPO/PPO |
| 回答质量 | 相关性、完整性、清晰度、正确性 | Base/SFT/DPO/PPO |
| 偏好胜率 | 与其他模型回答进行盲测比较 | Base/SFT/DPO/PPO |
| 通用能力 | 知识、理解和推理基准 | Base/SFT/DPO/PPO |
| 偏好判断 | Chosen 是否获得更高分 | Reward Model |
| 奖励分布 | Reward Margin、长度偏差 | Reward Model |
| 稳定性 | 重复、异常、空回答、过长回答 | Base/SFT/DPO/PPO |

### 13.4 推荐评测方式

#### A. 固定内部评测集

自己建立 200～500 条 Prompt，按任务分类：

- 解释与问答。
- 摘要与改写。
- 多约束指令。
- 结构化输出。
- 逻辑分析。
- 拒绝不合理请求。
- 多轮对话。

第一版可以先构建 100～200 条人工检查的固定评测集。

#### B. IFEval

用于评估模型是否遵守可验证的指令约束。需要固定版本和运行配置。

#### C. MMLU / GSM8K

用于分析知识和推理能力是否因后训练而退化。小模型结果可能较低，必须解释模型规模、Few-shot 设置和评测样本数量。

#### D. LLM-as-a-Judge

- [x] 使用独立 Judge，而不是训练用 Reward Model 作为唯一裁判。
- [x] 尽可能隐藏模型名称。
- [x] 随机交换 A/B 回答顺序。
- [x] 使用固定评分 Rubric。
- [x] 统计 Win / Lose / Tie。
- [x] 对部分样本人工复核。
- [x] 没有 Judge API 时不能把缺失评测伪装成 Tie。

#### E. 人工盲测

人工盲测为 V1.0 必做。目标抽取 30～50 组回答，至少 30 组。隐藏模型名称、交换 A/B 顺序并保留逐条判定，按以下维度评分。

- 哪个更符合指令？
- 哪个回答更准确？
- 哪个更完整？
- 是否存在明显幻觉？
- 是否只是回答更长？

评分规约见 [judge_prompt.md](judge_prompt.md)。Base／SFT／DPO／PPO 的 E5 同题回答已按同一规约完成 40 组 Codex 模型辅助复核，独立人工盲测单独记录。 [E5 同题复核](docs/JUDGE_REVIEW.md)

### 13.5 统一评测报告

生成：

```text
outputs/
├── samples/
│   ├── base.jsonl
│   ├── sft.jsonl
│   ├── dpo.jsonl
│   └── ppo.jsonl
├── tables/
│   ├── model_comparison.csv
│   ├── preference_win_rate.csv
│   ├── capability_eval.csv
│   ├── reward_model_eval.csv
│   └── alignment_tax.csv
└── figures/
    ├── sft_loss.png
    ├── reward_model_metrics.png
    ├── dpo_metrics.png
    ├── ppo_reward_kl.png
    └── response_length.png
```

---

## 14. 实验设计与消融分析

E1–E5 均为 V1.0 必做实验。第 14.6 节的统计分析为 P1。

### 14.1 实验 E1：数据清洗前后对比

- [x] 从同一原始数据抽取一份实验子集。
- [x] 记录原始数据统计。
- [x] 执行清洗。
- [x] 记录保留率和过滤原因。
- [x] 用相同训练配置分别训练。
- [x] 比较 Eval Loss 和固定评测集回答质量。
- [x] 对失败案例进行分析。

注意：如果清洗改变了数据量，需要增加同样本量的对照实验，避免把"样本数量变化"误认为"数据质量变化"。

### 14.2 实验 E2：SFT 数据规模

建议尝试：

- 2K 样本。
- 5K 样本。
- 10K 样本。

在相同训练配置下比较：

- Eval Loss。
- 指令遵循。
- 回答质量。
- 训练耗时和显存。

2026-12-02 复跑记录：v1 在 512 token 下有 5,101 条可训练样本。2K 和 5K 采用同一随机顺序的嵌套取样，两组固定验证损失分别为 1.378624 和 1.371039，结果及同题回答对照见 `docs/SFT_RESULTS.md`。10K 对照需要扩展数据版本。

### 14.3 实验 E3：Reward Model 数据质量

- [x] 用原始偏好数据和清洗后偏好数据分别训练 RM，固定 SFT 骨干、训练配置和评测集。
- [x] 如果清洗改变了样本量，补做等量对照。
- [x] 比较 Pairwise Accuracy。
- [x] 比较 Reward Margin。
- [x] 检查不同任务类型的错误。

E3 实测使用 970／1,000／970 对训练，三组共用 128 对验证样本和 593 对测试样本。已整理逐类结果、长度诊断和错判案例。误判盲审结果已更新至第 10.6 节。 [回看 E3 实验记录](docs/REWARD_RESULTS.md)

### 14.4 实验 E4：DPO Beta 消融

使用 Beta = 0.05 / 0.1 / 0.2，按第 11.6 节固定其他实验条件。

比较：

- DPO Loss。
- Preference Accuracy。
- Reward Margin。
- KL。
- 回答长度。
- 固定评测集效果。

E4 三组于 2026-12-09 复跑训练并于 2026-12-10 完成评测。三组各训练 512 对、更新 128 步，在相同的 593 对偏好测试样本和 20 条生成题上评测。最新偏好准确率依次为 61.38%/60.54%/60.71%。 [DPO 与 E4 实验记录](docs/DPO_RESULTS.md)

### 14.5 实验 E5：DPO 与 PPO 对比

使用从同一个真实 SFT checkpoint 出发的 DPO 与 PPO 模型，固定偏好数据的训练来源和独立评测 Prompt。尽量匹配训练预算，记录训练步数、样本数、GPU、耗时及剩余差异。

比较：

- Preference Accuracy。
- Judge Win Rate。
- Reward。
- KL。
- 输出长度。
- 通用能力变化。
- 训练稳定性和成本。

E5 已完成 Tiny 和真实 PPO、593 对偏好测试、80 条同题回答、GSM8K 32 题抽查和 40 组模型辅助复核。 [PPO 与 E5 实验记录](docs/PPO_RESULTS.md)

### 14.6 统计分析

P1：

- [x] 统计平均值和标准差。
- [ ] 对模型差异进行 Bootstrap 置信区间。
- [x] 对重要指标做成对比较。
- [x] 报告样本数量。
- [x] 避免仅凭一次随机实验得出普遍结论。

---

## 15. 工程化与可复现性

### 15.1 配置管理

每种训练阶段独立 YAML 配置。

例如 SFT：

```yaml
model:
  name_or_path: Qwen/Qwen2.5-0.5B
  trust_remote_code: false

data:
  train_path: data/processed/sft/train.jsonl
  eval_path: data/processed/sft/validation.jsonl
  max_length: 512

lora:
  enabled: true
  r: 8
  alpha: 16
  dropout: 0.05

training:
  seed: 42
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 8
  learning_rate: 0.0002
  num_train_epochs: 1
  gradient_checkpointing: true

output:
  dir: outputs/models/sft
```

该文件只是配置结构示例，具体字段要与实际 Trainer 代码一致。

### 15.2 每次运行必须保存的信息

- [x] Run ID。
- [x] 时间戳。
- [x] Git Commit。
- [x] Python 版本。
- [x] PyTorch / Transformers / TRL / PEFT 版本。
- [x] GPU 型号和显存。
- [x] Base Model ID。
- [x] Adapter 路径。
- [x] Dataset ID 和 revision。
- [x] 数据版本、文件路径和样本数。
- [x] 数据清洗配置。
- [x] 随机种子。
- [x] 训练参数。
- [x] Train/Eval 指标。
- [x] Checkpoint 路径。
- [x] 运行异常和备注。

### 15.3 实验追踪

第一版可使用：

- CSV：保存训练和评测指标。
- JSON：保存运行元信息。
- TensorBoard：查看曲线。
- W&B：可选远程实验追踪。

没有配置 W&B Key 时，训练必须能够正常进行，不应把缺少 API Key 当成评测结果或训练失败的理由。

### 15.4 自动化测试

必须测试：

#### 数据测试

- [x] 空字段。
- [x] 错误 JSON。
- [ ] Prompt/Answer 类型错误。
- [x] 重复样本。
- [x] 近似重复。
- [x] chosen/rejected Prompt 不一致。
- [x] 长度截断。
- [x] Train/Test 泄漏。

#### 算法测试

- [x] Causal Shift。
- [x] Completion Mask。
- [x] Reward Loss。
- [x] DPO Log Probability。
- [x] DPO Loss。
- [x] GAE。
- [x] PPO Ratio 和 Clip。
- [x] PPO Mask。
- [x] KL 计算。

#### 模型测试

- [x] 模型加载。
- [x] Tokenizer 加载。
- [x] LoRA Adapter 注入。
- [x] 参数冻结/解冻。
- [x] Checkpoint 保存和恢复。
- [x] 生成结果非空。
- [x] Policy 参数发生变化。
- [x] Reference/Reward 参数没有变化。

#### 集成测试

- [x] Tiny SFT。
- [x] Tiny Reward Model。
- [x] Tiny DPO。
- [x] Tiny PPO。
- [x] 统一评测脚本。
- [x] 从配置文件启动任务。

### 15.5 GitHub 工程规范

- [x] `README.md` 有项目简介、架构图、安装、运行步骤和结果摘要。
- [x] `学习笔记.md` 记录四个模块的原理、设计判断和验证过程。
- [x] `docs/ARCHITECTURE.md` 说明 Reward Model 从 SFT 初始化的原因、权重依赖及其在 PPO 中的作用。
- [ ] `LICENSE` 明确。
- [x] `.gitignore` 忽略权重、缓存、密钥和输出。
- [ ] `.env.example` 只提供变量名，不包含真实密钥。
- [x] `requirements-lock.txt` 锁定可复现依赖。
- [x] `docs/DATA_CARD.md` 记录数据来源和限制。
- [x] `docs/RESULTS.md` 记录真实实验结果。
- [x] `docs/LIMITATIONS.md` 记录失败实验和局限。
- [x] unittest 覆盖核心算法、数据模块与产物一致性。

---

## 16. 一个月逐周开发计划

四周安排以协作开发和逐模块学习为前提。第四周先验证 Tiny PPO，再完成小规模真实 PPO。本地 GPU 资源不足时使用云 GPU，操作见附录 A。

### 第 1 周：项目启动、环境、数据工程

#### Day 1：建立项目与线上阅读

- [x] 创建或确认 `PostTrainLab` 目录，初始化本项目 Git 仓库。
- [x] 在线阅读三个参考项目的 README、许可证、目录结构和测试入口。
- [x] 在本地实施计划中记录阅读要点，并确认计划文件使用本地 Git 排除规则。
- [x] 确立 `README.md` 与 `学习笔记.md` 的分工，按项目推进补充。

验收：项目仓库完成初始化，线上阅读重点和本项目 Smoke Test 范围明确。

##### Day 1 线上阅读记录

- 主参考的 Smoke Test 验证数据读取、SFT、RM 和 PPO，单独保存调试日志。其外部数据和模型下载依赖适合后续端到端验证。本项目启动阶段先用内置样本。
- 算法参考用随机初始化的 Tiny 模型验证 causal shift 与掩码，首个回答 token 仍参与损失。启动阶段将模型计算的 loss 与独立交叉熵核对。
- 工程参考用离线小模型和适配器验证训练与加载。PostTrainLab 自行实现回答掩码和 Adapter 往返检查。

#### Day 2：环境配置

- [x] 创建 `posttrainlab` Conda 环境。
- [x] 按第 5.3、5.4 节安装和验证本项目依赖。
- [x] 检查 PyTorch CUDA。
- [x] 检查 Transformers、TRL、PEFT、Datasets 版本。
- [x] 保存 `requirements-lock.txt`。
- [x] 记录安装问题。

验收：能够 Import 核心库，GPU 检测正常或明确记录 CPU fallback。

#### Day 3：建立本项目 Smoke Test

- [x] 为 PostTrainLab 编写等价 Smoke Test 入口，以及 Tiny SFT/RM/DPO/PPO 的测试样例与运行计划。
- [x] 运行当前已实现的 Smoke Test，验证配置、数据读取和已接通的训练入口。各算法在实现当天补跑对应的 Tiny 测试。
- [x] 保存本项目的测试命令、日志和待覆盖项。在 `学习笔记.md` 中记录失败原因与验证方法。

验收：当前 Smoke Test 可运行，并能区分代码流程验证和真实模型训练。

##### 第一阶段实测记录

- Conda 命令在默认执行入口遇到 DLL 加载问题，改用 `python -m conda` 成功创建 Python 3.11 独立环境。PyTorch wheel 下载中途断开，续传完成后通过 `pip check`。
- CPU 与 RTX 3060 Laptop CUDA 分别通过 Tiny SFT。验证了损失计算、一次 LoRA 参数更新、Base 冻结及 Adapter 保存和加载。
- 本地日志 `outputs/logs/stage1-20261125-232604/environment.log`、`outputs/logs/stage1-20261125-232604/smoke-cpu.log` 和 `outputs/logs/stage1-20261125-232604/smoke-cuda.log`。依赖版本见 `requirements-lock.txt`。

#### Day 4：数据集抽样审查

- [x] 检查 UltraChat 200k。
- [x] 检查 UltraFeedback Binarized。
- [x] 检查 HH-RLHF。
- [x] 备选检查 OASST1 或 COIG。
- [x] 每份数据抽取 100～200 条。
- [x] 记录字段、语言、长度、质量和许可证。

验收：形成数据候选对比表，确定第一版候选组合。

#### Day 5：数据格式标准化

- [x] 建立 SFT Schema。
- [x] 建立 Preference Schema。
- [x] 编写数据加载器。
- [x] 编写格式转换函数。
- [x] 编写 Pydantic 校验。
- [x] 编写基础单元测试。

验收：原始数据能够转换成统一格式。

##### Day 4–5 实测记录

- 四个候选均用 Hugging Face 官方快照读取，每份缓存 120 条。结构和长度核对见项目的数据候选对比文档。
- 数据下载有独立入口。抽样审查及两份清洗配置读取固定原始缓存。首选 UltraChat 和 UltraFeedback 的真实样本已验证统一结构及 Qwen Tokenizer 计数。
- 离线单元测试覆盖清洗、偏好对齐、测试 Prompt 优先及重复划分。临时目录中的两次构建得到相同分区、样本顺序和报告。

#### Day 6：数据清洗与去重

- [x] 空值过滤。
- [x] 文本规范化。
- [x] 精确去重。
- [x] 近似去重。
- [x] Token 长度统计。
- [x] 过滤规则统计。

验收：生成清洗前后统计报告。

#### Day 7：数据划分与报告

- [x] Train/Validation/Test 划分。
- [x] Prompt 级去重。
- [x] 跨集合泄漏检查。
- [x] 由 Codex 抽查清洗结果，核对既有 240 条记录，复算 E1/E3 清洗，并逐对复查 v1 的 16 个去重匹配。
- [x] 生成 Data Card。
- [x] 生成数据质量报告。

验收：形成固定版本的 SFT 和 Preference 数据集。

##### Day 6–7 实测记录

- 正式数据版本为 `v1`。Train / Validation / Test 条数，SFT 为 5649 / 628 / 489，Preference 为 5730 / 637 / 593。
- 保留 Hugging Face 官方测试拆分，优先保留测试 Prompt。按首条 user 消息的精确和近似匹配规则核对六个分区，未发现重叠。
- 用本地中间数据复算划分，逐条核对六个分区的样本内容和顺序。清单、数据卡和报告分别见 `data/manifests/dataset_v1.json`、`docs/DATA_CARD.md`、`outputs/data_quality/DATA_QUALITY_REPORT.md`。
- 已有 240 条逐条复核记录，后续对账与清洗复查见 [数据阶段复查](docs/JUDGE_REVIEW.md)。SFT 最终正文长度中位数为 924.5 token，进入 Day 8 后优先验证多轮截断与回答标签对齐。

### 第 2 周：SFT 与 Reward Model

#### Day 8：SFT 数据 Tokenization

- [x] 加载 Tokenizer。
- [x] 统一 Chat Template。
- [x] 构造 Input IDs。
- [x] 构造 Attention Mask。
- [x] 构造 Labels。
- [x] 实现 Completion-only Mask。
- [x] 检查截断和 Padding。

验收：抽样可视化 Token 与 Label 对齐。

实测记录：固定 Qwen2.5-0.5B Base 和 Tokenizer 到同一提交。多轮正文与结束符标签通过单元测试，补位与 causal shift 已独立核对。512 token 下，v1 的 5,649 条训练样本有 5,101 条保留回答标签。标签边界抽样见《学习笔记》第 6、7 节。

#### Day 9：SFT 训练实现

- [x] 加载 Base Model。
- [x] 加载 LoRA。
- [x] 统计可训练参数。
- [x] 配置 Trainer。
- [x] 编写训练入口。
- [x] 编写 YAML 配置。

验收：能够完成少量训练 Step。

实测记录：本机 RTX 3060 Laptop 6GB 上完成真实 LoRA 短跑，保存 Adapter 和 Tokenizer，重载后与 Base 各生成 20 条固定测试回答。短跑验证损失由 1.31044 降至 1.30699，CUDA 已分配峰值 1,888 MiB。记录见 `outputs/models/sft/qwen-512-smoke/` 和 `outputs/sft_evaluation/qwen-512-smoke/`。

#### Day 10：SFT 正式小实验

- [x] 训练小规模 SFT。
- [x] 记录 Train Loss。
- [x] 记录 Eval Loss。
- [x] 保存 Adapter。
- [x] 保存 Run Metadata。
- [x] 检查显存和训练耗时。

验收：能加载 SFT Adapter 并生成回答。

2026-12-02 复跑记录：固定 128 条验证样本在 RTX 3060 Laptop 6GB 上完成 E1 三组、E2 两组的一轮训练。2K 与 5K 组的验证损失分别为 1.378624 和 1.371039，训练与验证耗时分别为 223.2 秒和 544.1 秒。5K 组峰值 CUDA 已分配显存为 3,930 MiB，保存的 Adapter 目录为 `outputs/models/sft/v1-e2-clean-5000/adapter/`。结果表见 `docs/SFT_RESULTS.md`。

#### Day 11：SFT 评测

- [x] 准备固定 Prompt。
- [x] Base 生成。
- [x] SFT 生成。
- [x] 保存回答。
- [x] 由 Codex 按规约盲审 Base / 5K、E1 等量与 E2 规模，共 60 组。 [SFT 同题盲审](docs/JUDGE_REVIEW.md)
- [x] 完成清洗前后对比（E1）及 SFT 数据规模对比（E2）。
- [x] 生成初步 SFT 报告。

验收：Base 与 SFT 有可比较的真实结果。

2026-12-02 复跑记录：Base 和五份 Adapter 在同一批 20 条独立测试 Prompt 上共生成 120 条回答。五组训练及等量对照已完成，Canny、海牛和多整数 GCD 的失败案例见 `docs/SFT_RESULTS.md`。Codex 已按规约完成三组阶段盲审，并保存逐题依据。

#### Day 12：Reward Model 数据处理

- [x] 读取 Preference 数据。
- [x] 解析 Prompt。
- [x] 解析 Chosen。
- [x] 解析 Rejected。
- [x] 检查 Prompt 一致性。
- [x] Tokenize Chosen/Rejected。
- [x] 检查截断。

验收：Reward Model Dataset 能正常加载。

#### Day 13：Reward Model 训练

- [x] 从 SFT checkpoint 加载 Reward Backbone，并记录初始化方式。
- [x] 添加 Scalar Reward Head。
- [x] 实现 Bradley-Terry Loss 或使用兼容的 RewardTrainer。
- [x] 训练 Reward Model。
- [x] 保存模型。

验收：完成一次真实训练，Loss 有记录。

#### Day 14：Reward Model 评测

- [x] 计算 Pairwise Accuracy。
- [x] 计算 Reward Margin。
- [x] 绘制 Reward 分布。
- [x] 检查误判样本。
- [x] 检查长度偏差。
- [x] 完成 Reward Model 数据质量对比（E3）。
- [x] 形成 Reward Model 报告。

验收：Reward Model 能独立给回答打分。

### 第 3 周：DPO 与统一评测

#### Day 15：DPO 数据和模型关系

- [x] 整理 DPO 数据。
- [x] 检查 chosen/rejected。
- [x] 加载 SFT Model。
- [x] 建立 Policy。
- [x] 建立 Reference。
- [x] 验证 Reference 冻结。
- [x] 验证 Policy 可训练。

验收：Policy/Reference 初始关系正确。

#### Day 16：DPO 核心算法

- [x] 实现或阅读 Log Probability。
- [x] 实现 Causal Shift。
- [x] 实现 Response Mask。
- [x] 实现 DPO Loss。
- [x] 检查 Beta。
- [x] 与 TRL 对照数值。

验收：Loss 和关键 Log Probability 通过测试。

#### Day 17：DPO 训练

- [x] 配置 DPOTrainer。
- [x] 从 SFT Checkpoint 初始化。
- [x] 执行训练。
- [x] 记录 Loss。
- [x] 记录 Reward Margin。
- [x] 保存 Adapter。

验收：DPO Policy 参数更新且可加载。

#### Day 18：DPO Beta 消融

- [x] Beta 0.05。
- [x] Beta 0.1。
- [x] Beta 0.2。
- [x] 对比 Preference Accuracy。
- [x] 对比 Reward Margin。
- [x] 对比 KL 和输出长度。

验收：生成 Beta 消融表。

#### Day 19：统一生成评测

- [x] Base 模型生成。
- [x] SFT 模型生成。
- [x] DPO 模型生成。
- [x] 固定生成参数。
- [x] 保存所有回答。
- [x] 检查 Adapter 加载关系。

验收：所有模型使用相同 Prompt 生成。

#### Day 20：评测指标

- [x] 指令遵循评分。
- [x] 偏好胜率。
- [x] Reward Model 评分。
- [x] 输出长度。
- [x] 重复率。
- [x] MMLU/GSM8K 或适合模型的能力基准。
- [x] 使用既有规约完成 Base、5K SFT 与 DPO Beta 0.10 的阶段模型辅助复核，共 40 组。 [DPO 同题复核](docs/JUDGE_REVIEW.md)
- [x] 真实 PPO 完成后保留四模型辅助复核的逐条裁决。

验收：生成 Base/SFT/DPO 的阶段评测表。

#### Day 21：阶段报告

- [x] 整理 SFT 结果。
- [x] 整理 Reward Model 结果。
- [x] 整理 DPO 结果。
- [x] 记录失败实验。
- [x] 分析能力变化。
- [x] 更新 README。

验收：形成 V1.0 的前三条训练主线实验报告。

### 第 4 周：PPO、综合分析和项目交付

#### Day 22：PPO 代码阅读

- [x] 阅读 PPOTrainer。
- [x] 理解 Policy。
- [x] 理解 Reference。
- [x] 理解 Reward Model。
- [x] 理解 Value Head。
- [x] 理解 Rollout。
- [x] 理解 GAE。

验收：能画出 PPO 的数据流和参数更新关系。

#### Day 23：PPO 组件检查

- [x] 加载 SFT Policy。
- [x] 加载 Reference。
- [x] 加载 Reward Model。
- [x] 添加 Value Head。
- [x] 检查 `requires_grad`。
- [x] 检查 Optimizer 参数。
- [x] 检查输入输出维度。

验收：四个组件关系正确，冻结和可训练参数符合预期。

#### Day 24：PPO Tiny Smoke Test

- [x] 构造极小模型与 Tiny 测试样本。
- [x] 生成 Rollout。
- [x] 计算 Reward。
- [x] 计算 KL。
- [x] 计算 GAE。
- [x] 执行 PPO Update。
- [x] 检查 Policy/Value 参数变化。

验收：Tiny PPO 端到端通过。

#### Day 25：PPO 小规模训练

- [x] 在同一个真实 SFT checkpoint 上启动 PPO。若本地显存不足，按附录 A 切换云 GPU。
- [x] 使用少量 Prompt。
- [x] 进行有限训练 Step。
- [x] 记录 Reward。
- [x] 记录 KL。
- [x] 记录 Policy/Value Loss。
- [x] 记录 Response Length。

验收：小规模真实 PPO 训练完成。保存真实训练日志，验证 PPO checkpoint 能重新加载。

#### Day 26：PPO 诊断与分析

- [x] 检查 KL 是否异常增长。
- [x] 检查 Reward 是否下降。
- [x] 检查回答长度是否膨胀。
- [x] 检查重复生成。
- [x] 检查 Reward Hacking 迹象。
- [x] 把真实 PPO 加入统一评测，完成 DPO 与 PPO 对照（E5）及四模型辅助复核。
- [ ] 保存独立人工盲测记录。

验收：形成 PPO 诊断报告、四模型对照表和人工盲测记录。

#### Day 27：工程完善

- [x] 完善配置。
- [x] 完善日志。
- [x] 补充单元测试。
- [x] 补充 Smoke Test。
- [x] 检查 Checkpoint 恢复。
- [ ] 清理无用文件。
- [x] 完善 `.gitignore`。
- [x] 完善 README 的运行和复现步骤。
- [x] 完善学习笔记及架构文档中的权重来源与设计理由。

验收：其他人按 README 能复现最小流程。

#### Day 28：最终交付

- [x] 整理代码结构。
- [x] 整理数据卡。
- [x] 整理训练配置。
- [x] 整理模型结果。
- [x] 整理评测表和图。
- [x] 整理限制和未来工作。
- [x] 检查本项目、模型、数据和依赖的许可证及必要引用。
- [x] 提交 GitHub。

验收：PostTrainLab V1.0 达到第 17 章标准。

---

## 17. 最终验收标准

### 17.1 数据工程

- [x] 至少一份 SFT 数据集完成清洗。
- [x] 至少一份 Preference 数据集完成清洗。
- [x] 有数据来源和上游许可证记录。
- [x] 有精确去重。
- [x] 有长度过滤。
- [x] 有质量抽样。
- [x] 有 Train/Validation/Test 划分。
- [x] 有数据质量报告。
- [x] 有数据版本、上游来源和分区条数。

### 17.2 SFT

- [x] 真实模型完成 SFT。
- [x] Completion-only Loss 逻辑正确。
- [x] 能保存和加载 Adapter。
- [x] 有 Train/Eval Loss。
- [x] 有 Base/SFT 回答对比。
- [x] 完成清洗前后对比（E1）和数据规模对比（E2）。

### 17.3 Reward Model

- [x] 真实模型完成 Reward Model 训练。
- [x] Bradley-Terry Loss 正确。
- [x] Pairwise Accuracy 可计算。
- [x] Reward Margin 可计算。
- [x] 有独立测试集。
- [x] 有误判样本分析。
- [x] 从 SFT checkpoint 初始化骨干，完成数据质量对比（E3）。

### 17.4 DPO

- [x] Policy 从 SFT 初始化。
- [x] Reference 正确冻结。
- [x] Log Probability 正确。
- [x] Response Mask 正确。
- [x] DPO Loss 正确。
- [x] 完成真实模型训练与三组 Beta 消融（E4）。
- [x] 有 Preference Accuracy 和 Reward Margin。
- [x] 最终 Adapter 能正确加载。

### 17.5 PPO

- [x] Policy、Reference、Reward、Value 关系正确。
- [x] Policy 和 Value 可训练。
- [x] Reference 和 Reward 冻结。
- [x] Rollout 正常。
- [x] Reward 正常。
- [x] KL 正常。
- [x] GAE 和 PPO Update 正常。
- [x] Tiny PPO 完成端到端验证，Policy 与 Value 参数均更新。
- [x] 从和 DPO 相同的 SFT checkpoint 完成小规模真实 PPO，并验证保存和重新加载。
- [x] Tiny 与真实训练各有日志。真实 PPO 有 Reward、KL、Loss 和输出长度记录。

### 17.6 综合评测

- [x] Base/SFT/DPO/真实 PPO 使用统一评测 Prompt。
- [x] 完成 DPO 与 PPO 对照（E5）。
- [ ] 完成按第 13.4 节抽样的独立人工盲测并保存原始判定。
- [x] 评测结果可复现。
- [x] 有偏好评测。
- [x] 有能力保持评测。
- [x] 有回答案例。
- [x] 有失败案例。
- [x] 有模型对比表。
- [x] 没有将 Reward Model 与生成模型混为一谈。

### 17.7 工程化

- [x] 配置文件独立。
- [x] 日志和配置快照保存。
- [x] Windows 依赖版本锁定。
- [x] 核心单元测试通过。
- [x] Tiny Smoke Test 通过。
- [x] README 和学习笔记说明复现与实验设计，架构文档交代 Reward Model 初始化理由。
- [x] 模型、数据和核心依赖的上游许可证记录。
- [ ] 确定项目代码自身的许可证。
- [x] 没有上传密钥或大体积模型文件。

---

## 18. 简历和面试交付

### 18.1 最终 GitHub 仓库应该展示

- 项目简介。
- 系统架构图。
- 数据处理流程图。
- SFT/RM/DPO/PPO 算法流程图。
- 核心配置。
- 训练和评测命令。
- 真实实验结果。
- Loss / Reward / KL 曲线。
- Base/SFT/DPO/PPO 回答对比。
- 数据质量报告。
- 消融实验。
- 失败案例和局限。
- 项目、模型、数据和依赖的许可证说明。
- 学习笔记中的算法原理、设计判断、实现验证与实验复盘。

### 18.2 面试必须能回答的问题

#### SFT

- 为什么需要 SFT？
- Completion-only Loss 为什么屏蔽 Prompt？
- LoRA 如何减少可训练参数？
- Gradient Accumulation 有什么作用？
- 如何判断模型过拟合？

#### Reward Model

- Bradley-Terry 模型是什么？
- Reward Model 为什么输出一个标量？
- Pairwise Accuracy 怎么计算？
- Reward Hacking 是什么？
- Reward Model 为什么会有长度偏差？

#### DPO

- DPO 与 PPO 有什么区别？
- 为什么 DPO 不需要独立 Reward Model？
- Reference Policy 的作用是什么？
- DPO Loss 中 Beta 控制什么？
- Log Probability 为什么只计算 Response？
- DPO 为什么要防止 Reference 和 Policy 不一致？

#### PPO

- Policy、Reference、Reward、Value 分别是什么？
- Rollout 是什么？
- GAE 为什么需要 Value？
- Advantage 是什么？
- Clipped Objective 为什么能限制更新幅度？
- KL Penalty 的作用是什么？
- 如何发现 Policy 没有真正更新？
- 如何发现 Reward Hacking？

#### 数据与评测

- 为什么数据清洗不能只删除空值？
- 精确去重与语义去重有什么区别？
- 如何防止 Train/Test 泄漏？
- 如何证明清洗后数据真的更好？
- 为什么不能只用训练 Reward Model 给 PPO 评分？
- 如何公平比较 Base/SFT/DPO/PPO？

### 18.3 简历描述模板（完成后填写真实数据）

**PostTrainLab：大语言模型后训练与偏好对齐实验平台**

- 基于 Qwen 小参数模型搭建 SFT、Reward Model、DPO、PPO 后训练实验流程，使用 Transformers、TRL、PEFT 和 PyTorch 实现参数高效微调及偏好优化。
- 构建公开指令与偏好数据处理流水线，实现数据格式标准化、异常过滤、精确/近似去重、Token 长度分析、质量抽样和数据版本管理。
- 基于 Bradley-Terry 目标训练 Reward Model，使用 Pairwise Accuracy、Reward Margin 等指标分析偏好建模效果。
- 基于 SFT Policy 实现 DPO 和 PPO 两条偏好优化路线，分析 Beta、KL、Reward、GAE 和 PPO Clip 等参数对训练过程的影响。
- 建立 Base/SFT/DPO/PPO 统一评测流程，从指令遵循、偏好胜率、通用能力和回答质量等维度进行对比，并分析能力退化及 Reward Hacking 风险。

简历按实际验证范围说明 PPO 的 Tiny 测试、小规模真实训练和评测分别取得了哪些结果，量化描述以保存的实验记录为准。

---

## 19. 后续扩展路线

V1.0 完成后再考虑：

| 扩展 | 技术 | 价值 | 优先级 |
| --- | --- | --- | --- |
| ORPO | Odds Ratio Preference Optimization | 比较不同偏好优化目标 | P2 |
| KTO | Kahneman-Tversky Optimization | 学习单样本反馈优化 | P2 |
| GRPO | Group Relative Policy Optimization | 学习另一类强化学习训练方式 | P2 |
| Rejection Sampling | Best-of-N + Reward Model | 研究采样和筛选 | P2 |
| Reward Ensemble | 多奖励模型集成 | 降低单一 RM 偏差 | P2 |
| Online Preference | 在线采样和偏好反馈 | 研究数据闭环 | P2 |
| FastAPI | 推理服务 | 工程化展示 | P2 |
| vLLM | 高吞吐推理 | 模型部署 | P2 |
| Docker | 环境封装 | 复现和部署 | P2 |
| DeepSpeed | 分布式训练 | 扩展更大模型 | P2 |

---

## 20. 项目启动总清单

从这里开始，按顺序打勾。

### 启动前

- [x] 已理解 PostTrainLab 的目标和范围。
- [x] 已确认 SFT、RM、DPO、PPO 四条主线。
- [x] 已理解 DPO 和 PPO 是两条不同偏好优化路线。
- [x] 已确认本地显存限制和附录 A 的云 GPU 使用流程。
- [x] 已保存本实施计划。

### 第一个开发任务

- [x] 在 `D:\LLMProjects\` 下创建 `PostTrainLab` 自己的项目目录。
- [x] 初始化 Git。
- [x] 创建 Conda 环境 `posttrainlab`。
- [x] 检查 Python、PyTorch、CUDA 和依赖版本。
- [x] 按第 2.4 节在线阅读并运行本项目的 Smoke Test。
- [x] 记录结果和报错。

第一阶段完成时，确认环境可用、线上阅读已完成、本项目 Smoke Test 结果明确。通过检查后，再开始下载正式训练数据与启动实验。

---

## 21. 参考资料与链接

### GitHub 参考项目

1. 主参考：<https://github.com/jujuliaa12/rlhf-compact-llm>
2. 算法参考：<https://github.com/Mattral/rlpost>
3. 工程参考：<https://github.com/sudsho/lora-dpo-finetuning-pipeline>

### 数据集

1. UltraChat 200k：<https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k>
2. UltraFeedback Binarized：<https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized>
3. Anthropic HH-RLHF：<https://huggingface.co/datasets/Anthropic/hh-rlhf>
4. OpenAssistant OASST1：<https://huggingface.co/datasets/OpenAssistant/oasst1>
5. BAAI COIG：<https://huggingface.co/datasets/BAAI/COIG>
6. COIG-CQIA 候选：<https://huggingface.co/datasets/hqili/COIG-CQIA>

### 官方工具文档

1. PyTorch：<https://pytorch.org/docs/stable/index.html>
2. Transformers：<https://huggingface.co/docs/transformers/index>
3. PEFT：<https://huggingface.co/docs/peft/index>
4. TRL：<https://huggingface.co/docs/trl/index>
5. Datasets：<https://huggingface.co/docs/datasets/index>
6. Accelerate：<https://huggingface.co/docs/accelerate/index>
7. BitsAndBytes：<https://huggingface.co/docs/bitsandbytes/index>
8. unittest：<https://docs.python.org/3/library/unittest.html>
9. W&B：<https://docs.wandb.ai/>

---

## 22. 最终执行原则

公开数据筛选与清洗为后训练提供输入。完成 SFT 后，从同一 checkpoint 分别开展 DPO 和 PPO，Reward Model 从 SFT 初始化，为 PPO 提供奖励。最终以统一评测、E1–E5 实验和复现材料交付。

对每个模块都遵循四步：

1. 在线阅读参考代码，理解整体流程。
2. 明确输入、输出、模型参数和核心算法。
3. 协作独立实现模块，并记录关键设计决定。
4. 运行测试和实验，分析结果。

README 记录如何运行和复现。学习笔记记录为什么这样实现、如何发现问题以及怎样验证修正。

**项目最终验收的标准不是代码文件数量，而是每条训练主线都有正确的实现、可复现的运行记录、可信的评测结果和清晰的技术解释。**

---

## 附录 A. 使用云 GPU 运行 PostTrainLab

本附录以 **Windows PowerShell + Linux 单卡云实例** 为例。平台提供的 SSH 用户名、地址、端口和挂载目录优先。训练命令在第 6.2 节的入口、锁定文件和对应配置实现后使用。

### A.1 选择实例

1. **本地准备。** 本地完成数据清洗、单元测试和 Tiny PPO。尝试用真实 SFT 与 RM 跑 1～3 次 PPO 更新，记录 rollout 和更新阶段的显存峰值。本地 6GB 显存不足时迁移到云端。
2. **云端规格。** 首次可用一张 24GB 显存的 Ampere 或更新架构 GPU 对 Qwen2.5-0.5B 短跑。显存需求随生成长度、rollout batch 和精度变化。根据短跑实测选择正式训练的实例规格。
3. **镜像和驱动。** 选择预装 NVIDIA 驱动的 Linux x86_64 GPU 镜像，有 Conda 会更方便。NVIDIA 对应 CUDA 13.0 GA 的 Linux x86_64 驱动版本为 580.65.06 或更新。镜像若采用更新的 CUDA 小版本，按该版本要求核对驱动，再以 A.4 的 PyTorch 实测为准。[NVIDIA CUDA 13.0 发布说明](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-toolkit-release-notes/index.html)
4. **磁盘和预算。** 估算环境、数据、模型缓存和多份 checkpoint 的总大小，第一次可按约 100GB 估算。确认系统盘和数据盘哪些会跨停止保留。用控制台核对按量单价、最小计费单位及磁盘、快照和出网费用，给上传、验收和回传预留时间。

### A.2 从 Windows 连接云实例

用 Windows OpenSSH 创建一把带口令的 SSH 密钥。在云平台控制台登记 `.pub` 公钥，私钥留在本机。已有专用密钥可直接使用。[Windows OpenSSH 文档](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh-overview)

```powershell
Get-Command ssh, scp, ssh-keygen
$CloudKey = Join-Path $env:USERPROFILE '.ssh\posttrainlab_cloud'
New-Item -ItemType Directory -Path (Split-Path -Parent $CloudKey) -Force | Out-Null
ssh-keygen -t ed25519 -f $CloudKey
Get-Content -LiteralPath "$CloudKey.pub"
```

用控制台给出的连接信息替换占位符。若可配置防火墙，将 SSH 入站限制到自己的公网 IP。首次连接时核对平台提供的主机密钥指纹。

```powershell
$CloudHost = 'REPLACE_WITH_CLOUD_HOST'
$CloudUser = 'REPLACE_WITH_CLOUD_USER'
$CloudPort = 22
$CloudTarget = "${CloudUser}@${CloudHost}"
ssh -i $CloudKey -p $CloudPort $CloudTarget
```

登录后在 Linux 核对 GPU、系统架构和持久盘挂载点。

```bash
uname -m
nvidia-smi
df -h
lsblk -f
```

### A.3 同步代码、数据和模型

1. 在云端拉取自己的 PostTrainLab 仓库，切到实际验证过的 Git commit。私有仓库使用仅限该仓库的只读凭证，或通过平台提供的授权方式同步。
2. 真实 PPO 需要清洗后的训练 Prompt、数据 manifest、真实 SFT checkpoint 和训练好的 RM checkpoint。根据运行配置核对文件路径、数据版本和样本数。评测集仅供评测入口读取。
3. 下载公开模型和数据时固定 revision。如果需要 Hugging Face 授权，在云端交互登录或使用平台密钥管理。将 `HF_HUB_CACHE` 设置为确认可写的持久盘目录，并在启动 Python 前导出。[Hugging Face 环境变量](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)

以持久盘挂载到 `/mnt/posttrainlab` 为例，以下环境变量也应在正式训练的 tmux 会话中设置。先核对当前实例的挂载目录。

```bash
export HF_HUB_CACHE=/mnt/posttrainlab/huggingface/hub
mkdir -p "$HF_HUB_CACHE"
```

在 Linux 上执行以下代码，替换仓库地址和 commit。

```bash
git clone 'REPLACE_WITH_YOUR_POSTTRAINLAB_REMOTE_URL' "$HOME/PostTrainLab"
cd "$HOME/PostTrainLab"
git switch --detach 'REPLACE_WITH_COMMIT_SHA'
git rev-parse HEAD
mkdir -p "$HOME/incoming"
```

在本地 PowerShell 打包并上传。按实际配置修改归档里的相对路径，请一并检查大文件的传输权限。

```powershell
$LocalRepo = 'D:\LLMProjects\PostTrainLab'
$TransferDir = Join-Path $env:TEMP ("posttrainlab-" + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
New-Item -ItemType Directory -Path $TransferDir | Out-Null
$PpoInputs = Join-Path $TransferDir 'ppo-inputs.tar.gz'

tar.exe -czf $PpoInputs -C $LocalRepo `
  data/processed/v1/preference data/manifests outputs/models/sft outputs/models/reward
if ($LASTEXITCODE -ne 0) { throw '打包失败，请核对目录。' }
scp -i $CloudKey -P $CloudPort $PpoInputs "${CloudTarget}:~/incoming/"
```

回到云端检查归档内路径，再解压到本次工作目录。重复运行前检查同名文件，按跑次保留原始输入和输出。

```bash
cd "$HOME/PostTrainLab"
tar -tzf "$HOME/incoming/ppo-inputs.tar.gz" | head -30
tar -xzf "$HOME/incoming/ppo-inputs.tar.gz" -C "$HOME/PostTrainLab"
```

### A.4 安装依赖并验证 CUDA

以下命令假定镜像自带 Conda。按第 5.4 节安装 PyTorch，再装已在目标平台验证的锁定依赖。[PyTorch 官方 CUDA 13.0 Wheel 索引](https://download.pytorch.org/whl/cu130/torch/)

```bash
cd "$HOME/PostTrainLab"
conda create -n posttrainlab python=3.11 pip -y
conda activate posttrainlab
python -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.1+cu130'
python -X utf8 -m pip install -r requirements-lock.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python -c 'import posttrainlab; print(posttrainlab.__file__)'
```

用真实张量计算核对设备。`nvidia-smi` 用来检查驱动与卡的状态，`torch.version.cuda` 显示当前 PyTorch 构建的 CUDA 版本。

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__, "CUDA build:", torch.version.cuda)
assert torch.__version__ == "2.14.1+cu130"
assert torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0))
print("BF16:", torch.cuda.is_bf16_supported())
x = torch.rand((128, 128), device="cuda")
y = x @ x
torch.cuda.synchronize()
assert torch.isfinite(y).all().item()
PY

python scripts/smoke_test.py
```

### A.5 分阶段运行 PPO

| 阶段 | 使用的模型和数据 | 通过条件 |
| --- | --- | --- |
| Tiny PPO | 极小模型和 Tiny 样本 | 跑通 rollout、Reward、KL、GAE 和更新，验证冻结和可训练参数 |
| 真实模型短跑 | 真实 SFT、冻结 Reference、冻结 RM、可训练 Value、少量训练 Prompt | 成功生成和更新，显存有余量且 Loss 和 Reward 为有限值 |
| 小规模真实 PPO | 与 DPO 同源的真实 SFT、固定训练 Prompt 池、种子、预算和保存频率 | 检查参数更新，checkpoint 能重新加载，可作为 E5 和统一评测输入 |

确认镜像已安装 `tmux`，再执行 `tmux new -s ptl-ppo`。进入会话后激活环境，为本次运行生成唯一目录。再根据 `configs/ppo.yaml` 的实际字段创建本次的 `config.yaml`。配置应载入真实 SFT 和 RM，读取训练 Prompt，并将 checkpoint 写入打印出的模型目录。先按短跑配置运行，随后为正式训练建立新的跑次目录。

```bash
conda activate posttrainlab
cd "$HOME/PostTrainLab"

run_id="ppo-$(date -u +%Y%m%dT%H%M%SZ)"
log_dir="outputs/logs/$run_id"
mkdir -p "$log_dir"
cp configs/ppo.yaml "$log_dir/config.yaml"
printf 'config=%s\nmodel_output=outputs/models/%s\n' "$log_dir/config.yaml" "$run_id"
```

编辑配置后，在同一个 tmux 窗格内执行。`pipefail` 让训练进程失败时保留真实退出值，即使日志仍通过 `tee` 写出。

```bash
git rev-parse HEAD > "$log_dir/git_commit.txt"
nvidia-smi > "$log_dir/gpu.txt"
python -m pip freeze > "$log_dir/python_env.txt"
set -o pipefail
python -u scripts/train_ppo.py --config "$log_dir/config.yaml" --output-dir "outputs/models/$run_id" 2>&1 | tee "$log_dir/train.log"
run_status=$?
printf 'exit_status=%s\n' "$run_status" | tee "$log_dir/exit_status.txt"
```

按 `Ctrl+b` 后按 `d` 离开会话。重新登录后用 `tmux attach -t ptl-ppo` 返回。另开一个 SSH 终端用 `nvidia-smi -l 5` 看显存，或用 `tail -f outputs/logs/<run_id>/train.log` 查看进度。将已导出的 Policy 和 Value Head 存入持久盘。若实例在导出前被回收，使用已保存的配置和输入权重重新运行该跑次。训练完成后按第 13 章在相同 Prompt 和生成设置下纳入真实 PPO，并分别保留 Tiny 和真实训练日志。

### A.6 回传、验证及释放实例

1. 检查退出状态、最后 checkpoint 和重新加载。保留有效配置、Git commit、数据 manifest、指标、原始生成和评测结果。
2. 在云端归档本次运行。以下示例包含日志和模型。如果评测也在云端完成，把该次评测的 JSONL、表格和报告加入同一归档。

```bash
cd "$HOME/PostTrainLab"
run_id='REPLACE_WITH_RUN_ID'
tar -czf "$HOME/${run_id}-results.tar.gz" \
    "outputs/logs/$run_id" "outputs/models/$run_id"
```

3. 将归档复制到本地。检查归档清单后解压到独立目录，确认 checkpoint 能加载且报告可读。

```powershell
$RunId = 'REPLACE_WITH_RUN_ID'
$ResultDir = Join-Path $LocalRepo "outputs\cloud_import\$RunId"
New-Item -ItemType Directory -Path $ResultDir -Force | Out-Null
scp -i $CloudKey -P $CloudPort "${CloudTarget}:~/${RunId}-results.tar.gz" $ResultDir
$Results = Join-Path $ResultDir "${RunId}-results.tar.gz"
tar.exe -tzf $Results
# 检查归档清单后解压
tar.exe -xzf $Results -C $ResultDir
```

4. 本地验证通过后，在控制台停止或释放实例并确认 GPU 计费状态。检查数据盘、快照和公网 IP 的单独计费，明确需要保留哪些资源。撤销为该实例单独创建且已用完的访问凭证。

### A.7 常见问题

| 现象 | 检查与处理 |
| --- | --- |
| SSH 超时或连接被拒 | 核对控制台地址、端口、实例状态和 SSH 入站规则 |
| `Permission denied (publickey)` | 核对登录用户名、私钥路径和云端对应的公钥 |
| `nvidia-smi` 正常，PyTorch 无 CUDA | 核对 Conda 环境、torch 版本、驱动和容器 GPU 透传，重跑 A.4 |
| 安装报 `No matching distribution` | 核对 CPython 3.11、机器架构、官方 Wheel 索引和锁定条目 |
| 云端显存仍不足 | 区分 OOM 在加载、rollout 还是更新，适当降低生成长度或 batch，保留四个组件和正确性检查 |
| checkpoint 保存失败 | 检查 `df -h`、`df -i`、输出目录权限和磁盘挂载状态 |
| 日志正常但 Policy 未更新 | 检查 Adapter 的 `requires_grad`、Optimizer 及更新前后的参数差异，再核对 Advantage、mask 和 KL |
| SSH 中断或实例回收 | 先确认 tmux 和日志状态。若实例已停止，从最近一个已验证的 checkpoint 恢复 |
