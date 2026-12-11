# PostTrainLab

PostTrainLab 是一个面向通用指令遵循和回答质量的小模型后训练实验项目。默认模型为 Qwen2.5-0.5B，首版覆盖数据处理、SFT、Reward Model、DPO、PPO 和统一评测。

## 项目进度

已完成 v1 数据准备、离线 Tiny SFT 验证和 Qwen2.5-0.5B LoRA 训练。本机完成 E1 清洗对照、E2 的 2K／5K 数据规模对照、Reward Model 的 E3 训练、DPO 的 E4 三组 Beta 消融，以及 PPO 的 Tiny 验证、真实训练和 E5 对照。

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

## Reward Model 训练与 E3

评分模型使用 `configs/reward.yaml`。先按 SFT 的固定版本加载 Qwen2.5-0.5B，再从 `outputs/models/sft/v1-e2-clean-5000/adapter/` 载入 LoRA 张量，在骨干上加一个新初始化的标量评分头 `score`。正式跑次固定种子 42，训练 1 轮，每批 2 个偏好对，梯度累积 4 次，学习率为 0.0001，每个分支最多 512 个 token。三个模型都用 v1 偏好验证集的前 128 对选检查点，再用完整的独立测试集比较。

### 1. 准备 E3 清洗对照

先按上面的数据和 SFT 步骤生成 `data/manifests/dataset_v1.json`、原始 UltraFeedback 缓存及 `v1-e2-clean-5000` Adapter。在项目根目录运行以下 PowerShell 命令。

```powershell
$outputRoot = 'outputs'
$ablationDir = "$outputRoot/reward_ablation/v1-protocol"
$modelDir = "$outputRoot/models/reward"
$logDir = "$outputRoot/logs/reward-experiments-v1"
$evalDir = "$outputRoot/reward_evaluation/v1-e3"
python -B -u -X utf8 scripts/prepare_reward_ablation.py --manifest data/manifests/dataset_v1.json --samples 1000 --output-dir $ablationDir
if ($LASTEXITCODE -ne 0) { throw 'E3 数据准备失败' }
```

| `$ablationDir` 下的文件 | 来源 |
| --- | --- |
| `uncleaned.jsonl` | 脚本从原始训练拆分排除与固定验证集和测试集重叠的 Prompt，再取样 1,000 对。保留原始回答文本。 |
| `cleaned.jsonl` | 脚本通过同一批来源 ID 回查 v1 清洗后的偏好训练集，得到 970 对。 |
| `data.json` | 脚本记录源文件和评测集路径、抽样种子、去重阈值和各阶段条数。 |

### 2. 训练三组评分 Adapter

同一 PowerShell 会话中继续运行。清洗前等量组使用清洗后实际进入训练的对数，仍从第一个步骤生成的 `uncleaned.jsonl` 固定顺序取样。若要保留已有实验，第一步将 `$outputRoot` 改为新路径。训练脚本要求每个跑次子目录尚未存在，准备和评测脚本会重写目标目录内的同名文件。首次运行由 Hugging Face 下载 Base 和 Tokenizer，缓存已就绪时可在当前会话设置 `$env:HF_HUB_OFFLINE = '1'` 和 `$env:HF_DATASETS_OFFLINE = '1'`。

```powershell
$commonArgs = @('--config', 'configs/reward.yaml', '--device', 'cuda', '--eval-samples', '128')
$runs = [ordered]@{
    'v1-e3-cleaned'           = 'cleaned.jsonl'
    'v1-e3-uncleaned'         = 'uncleaned.jsonl'
    'v1-e3-uncleaned-matched' = 'uncleaned.jsonl'
}
New-Item -ItemType Directory -Path $logDir -Force -ErrorAction Stop | Out-Null
foreach ($run in $runs.Keys) {
    $trainArgs = @('--train-file', "$ablationDir/$($runs[$run])")
    if ($run -eq 'v1-e3-uncleaned-matched') {
        $matched = (Get-Content "$modelDir/v1-e3-cleaned/run.json" -Raw | ConvertFrom-Json).train.rows
        $trainArgs += @('--train-samples', "$matched")
    }
    python -B -u -X utf8 scripts/train_reward.py @commonArgs --output-dir "$modelDir/$run" @trainArgs 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath "$logDir/$run.log"
    if ($LASTEXITCODE -ne 0) { throw "Reward Model 训练失败：$run" }
}
```

`$logDir` 下的 `v1-e3-cleaned.log`、`v1-e3-uncleaned.log` 和 `v1-e3-uncleaned-matched.log` 由 PowerShell 的 `Tee-Object` 写入，记录终端训练和验证输出。

| 每个 `$modelDir/<run>/` 下的文件 | 来源 |
| --- | --- |
| `run.json` | 训练脚本记录配置、SFT Adapter、数据来源、实际编码条数和环境。 |
| `metrics.json`、`loss.png` | 训练脚本整理 Trainer 日志、最佳验证损失、耗时和显存，并绘制训练与验证损失。 |
| `trainer_state.json` | Trainer 导出的步数、日志及最佳检查点路径。 |
| `adapter/adapter_model.safetensors`、`adapter/adapter_config.json` | PEFT 导出的最佳 LoRA 权重、标量评分头和加载配置。 |
| `adapter/tokenizer.json`、`adapter/tokenizer_config.json`、`adapter/chat_template.jinja` | Trainer 随 Adapter 保存的 Tokenizer、配置和 Qwen 聊天模板。 |
| `adapter/training_args.bin`、`adapter/README.md` | Trainer 保存的训练参数和 PEFT 自动生成的模型卡。 |
| `checkpoint-122/` 或 `checkpoint-125/` | Trainer 在轮末保存的检查点，命名数字为优化器更新步数。包含与 `adapter/` 对应的七个文件，以及 `optimizer.pt`、`scheduler.pt`、`rng_state.pth`、`trainer_state.json`。三组分别为 122、125、122 步。 |

### 3. 独立重载并评测

评测在新进程中逐个加载已保存的评分 Adapter，对验证过输入一致的 593 对测试样本分别打分，共写出 1,779 条逐对模型分数。评测以可见的回答正文 token 统计长度，记录 `Chosen 分数 − Rejected 分数`。分差严格大于 0 才计为正确，同分单列统计。

```powershell
$adapters = @($runs.Keys | ForEach-Object { "$modelDir/$_/adapter" })
python -B -u -X utf8 scripts/evaluate_reward.py --config configs/reward.yaml --checkpoint @adapters --device cuda --batch-size 4 --output-dir $evalDir
if ($LASTEXITCODE -ne 0) { throw 'Reward Model 评测失败' }
```

| `$evalDir` 下的文件 | 来源 |
| --- | --- |
| `metrics.json` | 评测脚本汇总公共设置、逐模型准确率、损失、分差、类别及长度统计。 |
| `scores.jsonl` | 评测脚本逐模型逐对保存样本 ID、两侧得分、分差、有效回答长度和排序结果。 |
| `errors.jsonl` | 评测脚本对每个模型最多保存 10 条分差最小的误判，附上原测试题和两侧原文。 |
| `reward_diagnostics.png` | 评测脚本用逐对分数绘制两侧得分、分差分布和分数与长度的关系。 |

[Reward Model 实验记录](docs/REWARD_RESULTS.md) 根据 `data.json`、各组 `run.json` 和 `metrics.json` 汇总对照结果，案例分析根据 `errors.jsonl` 和原测试文本整理。

代码入口分别是 `scripts/prepare_reward_ablation.py`、`scripts/train_reward.py` 和 `scripts/evaluate_reward.py`。核心实现中，`src/posttrainlab/reward_data.py` 负责编码和组批，`src/posttrainlab/reward.py` 负责加载、训练和保存，`src/posttrainlab/reward_eval.py` 负责评测。`tests/test_reward.py` 用真实 Qwen Tokenizer 和可手算的分数检查截断、补位、排序损失、梯度累积与同分口径。

## DPO 训练与 E4

完成 v1 偏好数据准备和 SFT 5K 训练后，在项目根目录执行下面的 PowerShell 命令。DPO 用 `configs/dpo.yaml` 中的 `v1-e2-clean-5000` Adapter 初始化 Policy。锁定版本 TRL 把这份 LoRA 的初值复制为冻结的 `ref`，两个 Adapter 共用同一套 Qwen2.5-0.5B Base。最终导出的 LoRA 可直接装回原始 Base。训练使用 v1 清洗后的 512 对偏好训练样本和 128 对验证样本，每组训练一轮，固定种子 42，每批 1 对、累积 4 批，单侧长度最多 512 token。三个跑次只改 Beta。

### 1. 训练三组 Policy

下面的编码设置同时作用于当前终端与 Python 进程，便于保存中文日志。首次加载使用 Hugging Face Hub。若 Base、Tokenizer 和数据缓存已就绪，可以在当前会话设置 `HF_HUB_OFFLINE=1` 和 `HF_DATASETS_OFFLINE=1`。复用输出路径会重写同名文件。保留原结果时使用不同的 `$outputRoot`。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
$env:TQDM_DISABLE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'

$outputRoot = 'outputs'
$modelDir = "$outputRoot/models/dpo"
$logDir = "$outputRoot/logs/dpo-experiments-v1"
$evalDir = "$outputRoot/dpo_evaluation/v1-e4"
$runs = [ordered]@{
    'v1-e4-beta-0p05' = '0.05'
    'v1-e4-beta-0p10' = '0.1'
    'v1-e4-beta-0p20' = '0.2'
}

New-Item -ItemType Directory -Force -Path $logDir -ErrorAction Stop | Out-Null
foreach ($run in $runs.Keys) {
    python -B -u -X utf8 scripts/train_dpo.py --config configs/dpo.yaml --device cuda --beta $runs[$run] --output-dir "$modelDir/$run" 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath "$logDir/$run.log"
    if ($LASTEXITCODE -ne 0) { throw "DPO 训练失败：$run" }
}
```

| 每个 `$modelDir/<run>/` 下的文件 | 来源 |
| --- | --- |
| `run.json` | 脚本记录实际配置、偏好拆分、抽样条数、环境和 Policy／Reference 来源。 |
| `metrics.json`、`loss.png` | 脚本汇总训练与验证日志、耗时、CUDA 峰值、冻结和损失核对，并绘制损失曲线。 |
| `trainer_state.json` | Trainer 保存全局步数和日志历史。 |
| `adapter/adapter_model.safetensors`、`adapter/adapter_config.json`、`adapter/README.md` | PEFT 保存更新后的 Policy LoRA、加载配置和模型卡。 |
| `adapter/tokenizer.json`、`adapter/tokenizer_config.json`、`adapter/chat_template.jinja` | Tokenizer 保存词表和聊天模板。 |

三组各更新 128 步，轮末导出 Policy。PowerShell 的 `Tee-Object` 分别把终端信息写入 `$logDir` 下的 `v1-e4-beta-0p05.log`、`v1-e4-beta-0p10.log` 和 `v1-e4-beta-0p20.log`。

### 2. 生成同题回答并独立评测

继续在同一 PowerShell 会话执行。生成复用 SFT 阶段的 20 条首轮测试题，比较 Base、5K SFT 和三个 DPO Policy，统一用贪心解码和 192 个新增 token 的上限。偏好评测逐组重载 Policy，在 v1 独立偏好测试集上与同一 SFT Reference 比较。KL 在固定的答案 token 前缀上计算整个词表的 `KL(Policy || Reference)`，最后按有效答案 token 数平均。

```powershell
$dpoAdapters = @($runs.Keys | ForEach-Object { "$modelDir/$_/adapter" })
$generationAdapters = @('outputs/models/sft/v1-e2-clean-5000/adapter') + $dpoAdapters
python -B -u -X utf8 scripts/evaluate_models.py --config configs/sft.yaml --adapter @generationAdapters --count 20 --seed 42 --max-new-tokens 192 --batch-size 20 --output-dir "$evalDir/generation"
if ($LASTEXITCODE -ne 0) { throw 'DPO 同题生成失败' }

python -B -u -X utf8 scripts/evaluate_dpo.py --config configs/dpo.yaml --adapter @dpoAdapters --generation-file "$evalDir/generation/answers.jsonl" --device cuda --batch-size 2 --projection-chunk 64 --output-dir "$evalDir/preference"
if ($LASTEXITCODE -ne 0) { throw 'DPO 偏好评测失败' }
```

| `$evalDir` 下的文件 | 来源 |
| --- | --- |
| `generation/answers.jsonl` | `evaluate_models.py` 保存 20 道同题记录，每行含原题、参考答案和五个模型回答，共 100 条生成回答。 |
| `generation/evaluation.json` | 同一脚本记录模型路径、数据拆分、抽样种子和生成参数。 |
| `preference/scores.jsonl` | `evaluate_dpo.py` 逐组逐对保存两侧序列 log probability、隐式奖励、KL 总和及有效 token 数。 |
| `preference/metrics.json` | 同一脚本汇总偏好准确率、损失、分差、每 token KL 和同题回答的长度、重复及拒答开头统计。 |

训练入口为 `scripts/train_dpo.py`，`src/posttrainlab/dpo.py` 复用偏好编码并接入锁定版本的 TRL。`src/posttrainlab/dpo_loss.py` 提供可逐步核对的 log probability 和损失计算。独立评测入口为 `scripts/evaluate_dpo.py`，核心统计位于 `src/posttrainlab/dpo_eval.py`。`tests/test_dpo_loss.py` 核对掩码、因果移位、换序与分块 KL。

三组的验证、独立测试和同题案例已按 2026-12-09 的训练复跑与 2026-12-10 的评测产物更新。报告根据各跑次 `run.json`、`metrics.json` 及两份评测输出整理。 [DPO 与 E4 实验记录](docs/DPO_RESULTS.md)

## PPO 训练与 E5

PPO 与 DPO 从同一份 5K SFT LoRA 出发。Policy 和冻结 Reference 共用一份 Qwen Base，单独重载 E3 清洗后组作为冻结 Reward Model。线性 Value Head 从零开始，与 Policy 一起训练。项目锁定的 TRL 负责 DPO，本节的 PPO 循环由 PyTorch、Transformers 和 PEFT 实现。

### 1. 运行 Tiny 验证与真实训练

在项目根目录激活 `posttrainlab` 环境后执行。真实组从 v1 清洗后的偏好训练集按种子 42 取 64 个 Prompt，每批采样 4 个回答，长度上限 96 token，每批做两轮小批次更新，共 128 次优化器更新。复用相同的 `$modelDir`会重写同名产物。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
$env:TQDM_DISABLE = '1'
$modelDir = 'outputs/models/ppo/v1-e5-ppo'
$logDir = 'outputs/logs/ppo-experiments-v1'
$evalDir = 'outputs/ppo_evaluation/v1-e5'
New-Item -ItemType Directory -Force -Path $logDir -ErrorAction Stop | Out-Null

python -B -u -X utf8 scripts/train_ppo.py --tiny --device cpu 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -FilePath "$logDir/tiny-ppo.log"
if ($LASTEXITCODE -ne 0) { throw 'Tiny PPO 失败' }

python -B -u -X utf8 scripts/train_ppo.py --config configs/ppo.yaml --device cuda --output-dir $modelDir 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -FilePath "$logDir/v1-e5-ppo.log"
if ($LASTEXITCODE -ne 0) { throw '正式 PPO 失败' }
```

| 训练产物 | 来源 |
| --- | --- |
| `$logDir/tiny-ppo.log`、`$logDir/v1-e5-ppo.log` | PowerShell 将小模型端到端检查和正式训练输出分别写入两份日志。 |
| `$modelDir/run.json` | 训练脚本记录配置、SFT 与 RM 来源、选入的训练 Prompt ID、设备和软件版本。 |
| `$modelDir/metrics.json` | 训练脚本保存优化器步数、损失、每批 Reward／KL／长度、耗时、显存和参数变化统计。 |
| `$modelDir/rollouts.jsonl`、`$modelDir/ppo_diagnostics.png` | 训练脚本写出每条采样回答、长度、终止与 RM 分数，并绘制训练曲线与长度散点图。 |
| `$modelDir/value_head.safetensors` | 脚本保存最终 Value Head 的权重和偏置。 |
| `$modelDir/adapter/` | PEFT 保存 `adapter_config.json`、`adapter_model.safetensors` 和 `README.md`。Tokenizer 保存 `tokenizer_config.json`、`tokenizer.json` 和 `chat_template.jinja`。 |

### 2. 评测 Base、SFT、DPO 与 PPO

E5 沿用 E4 的 20 道固定生成题、贪心解码和 192 个新增 token 上限。DPO 继续使用阶段 Judge 中的 Beta 0.10。偏好排序和逐 token KL 使用 v1 全部 593 对独立测试样本，两种 Policy 共用同一个 SFT Reference 和同一评分尺度。生成回答再由冻结 RM 打分。

```powershell
$ppoAdapter = "$modelDir/adapter"
$adapters = @('outputs/models/sft/v1-e2-clean-5000/adapter', 'outputs/models/dpo/v1-e4-beta-0p10/adapter', $ppoAdapter)
python -B -u -X utf8 scripts/evaluate_models.py --config configs/sft.yaml --adapter @adapters --count 20 --seed 42 --max-new-tokens 192 --batch-size 20 --output-dir "$evalDir/generation"
if ($LASTEXITCODE -ne 0) { throw 'E5 同题生成失败' }

python -B -u -X utf8 scripts/evaluate_ppo.py --config configs/ppo.yaml --device cuda --ppo-adapter $ppoAdapter --generation-file "$evalDir/generation/answers.jsonl" --output-dir "$evalDir/comparison"
if ($LASTEXITCODE -ne 0) { throw 'E5 对照评测失败' }
```

GSM8K 另外使用从 Hugging Face 官方 `test` 固定抽出的 32 道题。首次下载需要联网。评测统一用贪心解码，最多生成 128 token。匹配标准答案时优先提取显式末答案，缺少标记时取最后出现的数值，并记录使用了哪种格式。

```powershell
$env:HF_HUB_DOWNLOAD_TIMEOUT = '120'
python -B -u -X utf8 scripts/evaluate_gsm8k.py --config configs/ppo.yaml --adapter @adapters --count 32 --seed 42 --max-new-tokens 128 --batch-size 8 --output-dir "$evalDir/gsm8k"
if ($LASTEXITCODE -ne 0) { throw 'GSM8K 评测失败' }
```

| `$evalDir` 下的文件 | 来源 |
| --- | --- |
| `generation/answers.jsonl`、`generation/evaluation.json` | `evaluate_models.py` 保存 20 条同题记录、共 80 条生成回答，以及固定生成设置。 |
| `comparison/preference_scores.jsonl` | `evaluate_ppo.py` 保存 DPO、PPO 的 1,186 条逐对分数。 |
| `comparison/generation_rewards.jsonl`、`comparison/metrics.json` | 同一脚本保存 80 条 RM 分数、训练后策略的偏好排序与 KL，以及同题生成统计。 |
| `gsm8k/answers.jsonl`、`gsm8k/metrics.json` | `evaluate_gsm8k.py` 保存 128 条回答及数值匹配结果，并记录数据版本和抽样设置。 |

训练入口为 `scripts/train_ppo.py`。`src/posttrainlab/ppo.py` 负责 rollout 与更新，`src/posttrainlab/ppo_loss.py` 展开 KL 奖励、GAE 和剪切目标。`tests/test_ppo_loss.py` 核对四项核心计算。案例复查与对照结果由 Codex 根据实际产物整理。 [PPO 与 E5 实验记录](docs/PPO_RESULTS.md) · [Judge 逐条记录](docs/JUDGE_REVIEW.md)

## 阶段复核

评分规约记录了 A/B 匿名流程、评分维度和逐条判定格式。报告由 Codex 对已有产物逐条复核并整理，包含 SFT 的 60 组对照、RM 的 18 个去重案例、UltraFeedback 的 20 个同分异答，以及数据清洗复算。DPO 复核复用 E4 的 20 道生成题，Beta 0.10 分别与 Base、5K SFT 比较，共 40 组。E5 复核包含 PPO 对 DPO、5K SFT 和 Base 的 40 组对照。报告末尾说明数据入口、匿名映射与核对方式。 [评分规约](judge_prompt.md) · [阶段复核记录](docs/JUDGE_REVIEW.md)

## 实验主线

1. 筛选、清洗并划分公开指令和偏好数据。
2. 完成 SFT，在训练好的 SFT 骨干上初始化独立的 Reward Model。
3. 从同一 SFT checkpoint 完成 DPO 和 PPO，保存并验证模型。
4. 在统一评测集上比较 Base、SFT、DPO 和真实 PPO，记录消融实验、人工盲测和失败案例。

算法原理、模型权重关系、设计理由和验证记录见[学习笔记](学习笔记.md)。
