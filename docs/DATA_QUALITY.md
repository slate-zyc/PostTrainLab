# 数据质量报告

数据版本：`v1`。

| 数据 | 原始条数 | 格式有效 | Train | Validation | Test | 最终保留率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sft | 8600 | 8593 | 5649 | 628 | 489 | 78.7% |
| preference | 7100 | 7021 | 5730 | 637 | 593 | 98.0% |

## 正文 Token 长度

注：SFT 的回答长度包含所有 Assistant 回合，偏好数据的回答指好回答和坏回答中较长的那一个

| 数据 | 统计阶段 | Prompt P50 | 回答 P50 | 总长 P50 | 总长 P95 | 总长最大值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sft | 格式有效 | 160.0 | 808.0 | 1054.0 | 2179.0 | 4018 |
| sft | 最终保留 | 146.0 | 687.0 | 924.5 | 1450.0 | 1536 |
| preference | 格式有效 | 74.0 | 291.0 | 428.0 | 1043.0 | 2445 |
| preference | 最终保留 | 73.0 | 287.0 | 426.0 | 1010.0 | 1536 |

## 过滤原因

- sft：invalid_character 7 条、near_prompt_duplicate 5 条、too_long 1822 条。
- preference：empty_message 7 条、exact_prompt_duplicate 5 条、identical_preference_answers 48 条、invalid_character 18 条、near_prompt_duplicate 6 条、placeholder_or_symbols 6 条、too_long 50 条。

## 清洗与划分

- 首条 user 消息作为分组键，近似比较覆盖共享首部或尾部的候选。
- v1 在全局去除精确和近似重复。
- 只对正文计算 Qwen token 长度。SFT 的回答长度包含所有 Assistant 回合，偏好数据以较长的回答计算总长。
- 任务类型采用关键词粗分类。样本来源和标签生成方式见数据卡。

## 语言与文字

语言列来自数据源标注，非拉丁字母按首条用户消息的 Unicode 字符统计，可用于发现译文、例子或代码中的不同文字。

| 数据 | 语言标注 | Prompt 含非拉丁字母 |
| --- | --- | ---: |
| sft | en 6766 | 27 |
| preference | en 6960 | 402 |

## 复核材料

- `rejected_samples.jsonl` 记录所有过滤规则和原始行号，`duplicate_report.json` 记录精确和模糊匹配项。
- `review_samples.jsonl` 为复核队列，是从每个数据集的训练集中随机抽出的 120 条样本。为便于人工核查，另生成一份内容一致但格式方便阅读的`review_samples.json`，从指令清晰度、回答相关性、事实正确性、完整性与偏好合理性逐条检查。

![v1 数据清洗前后的正文长度分布](assets/data_lengths.png)

本页展示 v1 的聚合统计。运行复现指南中的数据发布命令可在 `outputs/data_quality/DATA_QUALITY_REPORT.md` 复算。 [数据准备](../REPRODUCIBILITY.md#数据准备) · [数据卡](DATA_CARD.md)
