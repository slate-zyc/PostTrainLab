# PostTrainLab

PostTrainLab 是一个面向通用指令遵循和回答质量的小模型后训练实验项目。默认模型为 Qwen2.5-0.5B，首版覆盖数据处理、SFT、Reward Model、DPO、PPO 和统一评测。

## 项目进度

已完成 v1 数据准备、离线 Tiny SFT 验证和 Qwen2.5-0.5B LoRA 训练。本机完成 E1 清洗对照和 E2 的 2K／5K 数据规模对照。

## 环境与运行

在项目根目录使用 Python 3.11 独立环境。锁定依赖已在 Windows x86_64 上验证。

```powershell
conda create -n posttrainlab python=3.11 pip -y
conda activate posttrainlab
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.1+cu130"
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps --no-build-isolation -e .
```
最后一行命令是为了把当前目录的 Python 项目以可编辑模式安装到当前环境。如果换到一个从未安装过 PostTrainLab 的环境，直接运行项目脚本时，`from posttrainlab.data.prepare import prepare_main` 通常会报 ModuleNotFoundError，因为 Python 默认找不到 src 下面的包。
- `--no-deps` 表示跳过项目运行依赖的安装。像 PyTorch、Transformers 这些库，需要提前装好。
- `--no-build-isolation` 表示直接用当前环境里的构建工具。本项目用 setuptools，所以当前环境里需要已经装好 setuptools。
- `-e`	--editable 的缩写，表示可编辑安装。对 PostTrainLab 来说，安装后 Python 会直接从项目的 src 目录加载源码，改完 .py 文件后下次运行就能用到。
- `.`	当前目录。在 PostTrainLab 根目录执行时，pip 会读取这里的 `pyproject.toml`。`pyproject.toml` 是项目需要提供的配置文件。

```powershell
python scripts/smoke_test.py
python scripts/smoke_test.py --device cpu
python scripts/smoke_test.py --device cuda
```

默认自动选择可用设备。通过时输出数据与标签检查、loss 和参数更新检查、Adapter 重载检查。`--config` 可指定其他 YAML 文件。配置中的 `fixture` 相对于该配置文件所在目录解析。 自定义样本使用单轮 user/assistant 对话，并至少包含两种序列长度，以覆盖 padding。

## 数据准备

当前数据版本为 `v1`。数据来源、固定提交和处理范围见[数据卡](docs/DATA_CARD.md)。

按 `configs/data_sources.yaml` 中固定的 Hugging Face revision 抽查候选数据。原始样本缓存在 `data/raw/`，文件名使用本地版本、拆分和抽样参数，例如 `v1-train_sft-n120-s42-b512.jsonl`。更换上游提交或指定分片时，递增对应数据源的 `cache_version`。

```powershell
python scripts/download_datasets.py --mode audit
python scripts/inspect_dataset.py
python scripts/data_candidates.py  # 可选，生成清洗预览
```

选定首版来源后，下载训练子集和官方测试子集，再执行格式转换、清洗、去重和划分。两个准备入口读取本地数据，使用 Qwen Tokenizer 统计正文长度。

```powershell
python scripts/download_datasets.py --mode train
python scripts/prepare_sft_data.py --config configs/data_sft.yaml
python scripts/prepare_preference_data.py --config configs/data_preference.yaml
python scripts/analyze_data.py --sft-config configs/data_sft.yaml
```

清单保存在 `data/manifests/dataset_v1.json`，记录每份 JSONL 的路径、条数和上游来源。报告和待复核样本保存在 `outputs/data_quality/`。数据阶段的离线单元测试可用下面的命令运行。

```powershell
python -m unittest discover -s tests -p test_data_pipeline.py
```

## SFT 训练与评测

本节复现 [SFT 实验记录](docs/SFT_RESULTS.md) 中的 E1 清洗对照和 E2 数据规模对照。先完成上面的环境安装和数据准备，再从项目根目录在同一个 PowerShell 终端依次运行以下命令。本次实测使用 RTX 3060 Laptop 6 GB、Python 3.11.18、PyTorch 2.14.1+cu130 和 BF16。训练配置见 [configs/sft.yaml](configs/sft.yaml)，其中固定 Qwen2.5-0.5B Base 和 Tokenizer 的版本。首次运行需要从 Hugging Face 获取它们。

### 1. 准备 E1 数据，生成 `outputs/sft_ablation/`

`$outputRoot = 'outputs'` 对应已有实验的目录名。复跑时可改成新的根目录，例如 `outputs/repro-v1`，以下四个目录会一起切换。各脚本会创建自己的末级输出目录。

```powershell
$outputRoot = 'outputs'
$ablationDir = "$outputRoot/sft_ablation/v1-protocol"
$modelDir = "$outputRoot/models/sft"
$logDir = "$outputRoot/logs/sft-experiments-v1"
$evalDir = "$outputRoot/sft_evaluation/v1-e1-e2"

python scripts/prepare_sft_ablation.py --manifest data/manifests/dataset_v1.json --samples 384 --output-dir $ablationDir
if ($LASTEXITCODE -ne 0) { throw 'E1 数据准备失败' }
```

`outputs/sft_ablation/v1-protocol/` 下的三个文件均由 `prepare_sft_ablation.py` 生成。脚本读取 UltraChat 的原始训练样本和 v1 清单，排除与验证、测试 Prompt 重叠的样本，再按配置中的种子 42 抽样。

| 文件 | 内容和来源 |
| --- | --- |
| `uncleaned.jsonl` | 从排除重叠后的原始池抽出的 384 条，保留原始回答正文和训练组内部重复。 |
| `cleaned.jsonl` | 按原始样本 ID 从 v1 清洗后训练集取交集，得到 293 条。 |
| `data.json` | 记录原始数据来源、抽样种子、排除原因和两组条数。 |

384 和 293 是训练编码前的条数。套用 Chat Template 并截断到 512 token 后，清洗前、清洗后分别有 336 和 257 条保留了回答标签。等量组用训练参数从清洗前文件取 257 条。

### 2. 训练五组 Adapter，生成 `outputs/models/` 和 `outputs/logs/`

五组都使用 `configs/sft.yaml`，训练 1 个 epoch，使用同一批 128 条保留回答标签的验证样本。E1 通过 `--train-file` 切换训练数据。E2 从清单指定的 v1 SFT 训练集取样，2K 和 5K 使用同一随机顺序。

```powershell
$commonArgs = @('--config', 'configs/sft.yaml', '--device', 'cuda', '--eval-samples', '128')
$runs = [ordered]@{
    'v1-e1-cleaned'           = @('--train-file', "$ablationDir/cleaned.jsonl")
    'v1-e1-uncleaned'         = @('--train-file', "$ablationDir/uncleaned.jsonl")
    'v1-e1-uncleaned-matched' = @('--train-file', "$ablationDir/uncleaned.jsonl", '--train-samples', '257')
    'v1-e2-clean-2000'        = @('--train-samples', '2000')
    'v1-e2-clean-5000'        = @('--train-samples', '5000')
}

New-Item -ItemType Directory -Path $logDir -Force -ErrorAction Stop | Out-Null
foreach ($run in $runs.Keys) {
    $trainArgs = $runs[$run]
    python scripts/train_sft.py @commonArgs --output-dir "$modelDir/$run" @trainArgs 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath "$logDir/$run.log"
    if ($LASTEXITCODE -ne 0) { throw "训练失败：$run" }
}
```

模型目录在 `outputs/models/sft/`，日志目录在 `outputs/logs/sft-experiments-v1/`。表中的 `.log` 由 PowerShell 的 `Tee-Object` 保存训练命令的标准输出和标准错误。直接运行 Python 训练入口时，这些内容会输出到终端。

| 运行目录 | 训练条数 | 检查点目录 | 日志文件 |
| --- | ---: | --- | --- |
| `v1-e1-cleaned` | 257 | `checkpoint-33/` | `v1-e1-cleaned.log` |
| `v1-e1-uncleaned` | 336 | `checkpoint-42/` | `v1-e1-uncleaned.log` |
| `v1-e1-uncleaned-matched` | 257 | `checkpoint-33/` | `v1-e1-uncleaned-matched.log` |
| `v1-e2-clean-2000` | 2,000 | `checkpoint-250/` | `v1-e2-clean-2000.log` |
| `v1-e2-clean-5000` | 5,000 | `checkpoint-625/` | `v1-e2-clean-5000.log` |

每个运行目录的文件名称和生成方式如下。检查点名中的数字表示优化器更新步数。

| 路径（相对于单次运行目录） | 生成方式 |
| --- | --- |
| `run.json` | `sft.py` 在训练前写入本次配置、数据、环境和运行信息。 |
| `metrics.json` | `sft.py` 在训练后写入实际步数、验证损失、耗时、显存和损失历史。 |
| `loss.png` | `sft.py` 用 Matplotlib 从同一份损失历史绘制。 |
| `trainer_state.json` | Hugging Face `Trainer.save_state()` 保存的运行状态。 |
| `adapter/adapter_model.safetensors`、`adapter/adapter_config.json` | `Trainer.save_model()` 调用 PEFT 导出最佳验证检查点的 LoRA 权重和配置。 |
| `adapter/tokenizer.json`、`adapter/tokenizer_config.json`、`adapter/chat_template.jinja` | 导出 Adapter 时一并保存的分词器和聊天模板。 |
| `adapter/README.md`、`adapter/training_args.bin` | PEFT 自动生成的模型卡与 Trainer 自动保存的训练参数。 |
| `checkpoint-N/` | Trainer 在 epoch 结束时保存，包含 `adapter/` 所列的同名七个文件，并另外保存 `optimizer.pt`、`scheduler.pt`、`rng_state.pth` 和 `trainer_state.json`。 |

### 3. 同题生成，得到 `outputs/sft_evaluation/`

训练完成后，按原实验顺序传入五个 Adapter。评测从 v1 独立测试集按种子 42 固定抽出 20 条首轮提问。Base 与五个 Adapter 使用相同模板和贪心解码，每条回答最多生成 192 个 token，本次批量大小为 20。

```powershell
$adapters = @($runs.Keys | ForEach-Object { "$modelDir/$_/adapter" })
python scripts/evaluate_models.py --config configs/sft.yaml --adapter @adapters --count 20 --seed 42 --max-new-tokens 192 --batch-size 20 --output-dir $evalDir
if ($LASTEXITCODE -ne 0) { throw 'SFT 同题生成失败' }
```

| 文件 | 内容和来源 |
| --- | --- |
| `outputs/sft_evaluation/v1-e1-e2/answers.jsonl` | `evaluate_models.py` 写入 20 行，每行保存题目、参考回答、Base 回答和五个 Adapter 的回答，共 120 条模型生成回答。 |
| `outputs/sft_evaluation/v1-e1-e2/evaluation.json` | 同一脚本记录模型版本、测试文件、Adapter 路径及生成参数。 |

[SFT 实验记录](docs/SFT_RESULTS.md) 的表格和案例分析是另行整理的。表格取数于各组的 `run.json`、`metrics.json` 和 E1 的 `data.json`，案例分析根据 `answers.jsonl` 中对应样本的回答逐项整理。

核对复现时可先检查各组训练条数、更新步数，以及评测的 20 个题目 ID 和 120 条生成回答。绝对路径、时间戳、耗时和显存随运行环境变化，GPU 复跑的损失也可能有少量差异。

## 实验主线

1. 筛选、清洗并划分公开指令和偏好数据。
2. 完成 SFT，在训练好的 SFT 骨干上初始化独立的 Reward Model。
3. 从同一 SFT checkpoint 完成 DPO 和 PPO，保存并验证模型。
4. 在统一评测集上比较 Base、SFT、DPO 和真实 PPO，记录消融实验、人工盲测和失败案例。

算法原理、模型权重关系、设计理由和验证记录见[学习笔记](学习笔记.md)。
