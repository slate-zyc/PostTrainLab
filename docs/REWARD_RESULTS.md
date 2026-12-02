# Reward Model 与 E3 实验记录

在 v1 的 593 对独立测试样本上，清洗后组的准确率为 57.67%，清洗前全量组为 56.66%，清洗前等量组为 58.18%。等量后清洗组准确率低 0.51 个百分点，测试 Bradley–Terry 损失从 0.8234 降为 0.7408。以验证损失作为选择标准时，清洗后组是本次后续 PPO 评分模型的候选。

## 对照设置

- 三组共用 `Qwen/Qwen2.5-0.5B` 的固定版本和 `outputs/models/sft/v1-e2-clean-5000/adapter/`，训练前逐项核对了 96 个 SFT LoRA 张量。新初始化的标量头 `score` 有 896 个参数，合计训练 541,568 个参数，占模型参数的 0.1095%。
- 训练使用 `configs/reward.yaml`，单侧最长 512 token，种子 42，每批 2 对并累积 4 个微批，学习率 0.0001，训练 1 轮。各组选用同一验证集的前 128 对选最佳检查点。
- 从 Hugging Face UltraFeedback 的 6,500 对原始训练缓存中排除 638 对评测 Prompt 重叠样本，在其余 5,862 对中固定抽出 1,000 对。清洗后按同一组来源 ID 保留 970 对。30 对被移除，其中超长 11 对，清洗后回答相同 10 对，非法字符 7 对，重复 Prompt 2 对。
- 清洗前等量组按固定训练顺序从同一批原始数据中取 970 对。清洗后组与等量组都更新 122 步。两组同源等量，保留的具体样本由清洗结果和抽样顺序决定。
- 测试使用 `data/processed/v1/preference/test.jsonl` 中全部 593 对，273 对经过 Prompt 或回答截断。三个模型的测试 ID、顺序和两侧编码一致。正式训练在 RTX 3060 Laptop 6 GB 上以 BF16 运行。

## 训练与验证

| 跑次 | 训练对数 | 有截断的对数 | 原文两侧相同 | 更新步数 | 末次验证损失 | 末次验证准确率 | 训练耗时 | CUDA 分配峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1-e3-cleaned` | 970 | 421 | 0 | 122 | 0.6901 | 57.03% | 159.2 秒 | 3,371 MiB |
| `v1-e3-uncleaned` | 1,000 | 444 | 9 | 125 | 0.7387 | 58.59% | 168.2 秒 | 3,367 MiB |
| `v1-e3-uncleaned-matched` | 970 | 433 | 9 | 122 | 0.7870 | 61.72% | 163.3 秒 | 3,371 MiB |

三个模型的初始验证损失都是 1.0222。耗时用各跑次 `metrics.json` 的 `training_seconds`，包含 Trainer 的开始验证、参数更新、轮末验证与检查点流程。每份最终 Adapter 包含 96 个 LoRA 张量和 1 个形状为 `[1, 896]` 的 `score.weight`，均在独立评测进程中重载。

另用清洗后 Adapter 独立评分一个自拟问题 `In one sentence, explain why a copper wire conducts electricity.`。用相同编码流程输入回答 `Copper conducts electricity because some of its electrons can move through the metal.` 和 `Copper conducts because it is usually brown.`，重复运行得到相同分数 0.3086 和 0.3574。模型在这对样例上把错误解释排得更高。这项检查通过 `load_reward_model()`、`encode_reward_pair()` 和 `score_pairs()` 在 CUDA 上执行，结果直接记录在这里。

## 独立测试

| 跑次 | 正确对数 | Pairwise Accuracy | 测试损失 | 平均分差 | 分差 P05 / P50 / P95 | 同分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1-e3-cleaned` | 342 / 593 | 57.67% | 0.7408 | 0.1232 | −1.540 / 0.156 / 1.568 | 2 |
| `v1-e3-uncleaned` | 336 / 593 | 56.66% | 0.7585 | 0.1224 | −1.595 / 0.117 / 1.711 | 3 |
| `v1-e3-uncleaned-matched` | 345 / 593 | 58.18% | 0.8234 | 0.1238 | −2.176 / 0.141 / 2.267 | 3 |

与原始全量组相比，清洗组多排对 6 对。与等量组逐题比较，77 对只有清洗组排对，80 对只有等量组排对。三组平均分差接近，但等量组负分差尾部更宽。Bradley–Terry 损失会给分差很负的错判更大惩罚，因此准确率略高时损失也可能更高。当前结果来自一个种子和一组训练子集。

### 按任务类别

| 类别 | 对数 | 清洗后 | 清洗前全量 | 清洗前等量 |
| --- | ---: | ---: | ---: | ---: |
| code | 60 | 53.33% | 53.33% | 53.33% |
| explanation | 69 | 60.87% | 47.83% | 55.07% |
| math | 8 | 50.00% | 50.00% | 50.00% |
| other | 331 | 57.10% | 56.80% | 57.40% |
| summarization | 12 | 66.67% | 75.00% | 91.67% |
| translation | 29 | 48.28% | 58.62% | 65.52% |
| writing | 84 | 63.10% | 63.10% | 60.71% |

清洗后组在解释题比另两组多排对，翻译题则相反。摘要只有 12 对，一道题会改变 8.33 个百分点。

### 回答长度

在 500 对可见正文长度不同的样本中，长回答得分严格更高的比例分别为 63.00%、57.80%、55.00%。清洗后组在 Chosen 较长时排对 69.93%（276 对），在 Chosen 较短时排对 44.64%（224 对）。清洗后组的 Chosen 与 Rejected 长度差和分差的 Pearson 相关系数为 0.348，另外两组为 0.210 和 0.192。这里统计测试集合中的相关性，后续可用内容相同、仅改写长度的配对验证模型对长度变化的反应。

### 错判案例

| `test_prefs` 原始行号 | 跑次与分差 | 根据原文复查 |
| --- | --- | --- |
| `238` | 清洗后 −3.463 | Prompt 请续写 Romgor 的背景故事。Chosen 直接接着写人物旅程，Rejected 花较长篇幅重述设定。两侧都保留了 255 个回答 token，评分仍偏向重述。 |
| `578` | 清洗后 −3.383 | Prompt 请求 MATLAB 摩斯编码。Rejected 回避具体任务，转而建议 ASCII 或 Unicode。Chosen 尝试实现所需映射，但表里把 K 写成 `-.` 等错误，适合作为偏好标签与答案正确性分别检查的样本。 |
| `285` | 清洗前全量 −6.969，清洗前等量 −7.305 | 简支梁平均剪应力题。两组高分都给了较长的 Rejected，但其计算引入题目没有给出的体积量并混用了单位。Chosen 也错误使用了截面宽度。 |

Codex 按固定规约复核了三个跑次共 30 条最小分差记录，去重后为 18 题。11 题支持来源 Chosen，3 题支持来源 Rejected，4 题为平局。18 题中有 16 题的 Prompt 或回答在 512 token 编码时发生截断。逐条记录保留解盲映射、评分与模型实际可见长度。 [评分规约](../judge_prompt.md) · [Reward Model 误判盲审](JUDGE_REVIEW.md)

## 复现记录

在项目根目录按 README 的 Reward Model 小节准备数据、训练三组并运行独立评测。训练和显存表取自 `outputs/models/reward/<run>/run.json` 与 `metrics.json`，E3 条数取自 `outputs/reward_ablation/v1-protocol/data.json`，移除原因由两份对照 JSONL 的 ID 差集关联 `outputs/data_quality/rejected_samples.jsonl` 得到。测试表和长度统计来自 `outputs/reward_evaluation/v1-e3/metrics.json`，逐题比较来自同目录 `scores.jsonl`，案例附有原文的记录在 `errors.jsonl`。本 Markdown 为基于这些产物的整理记录。 [README 中的「Reward Model 训练与 E3」](../README.md)
