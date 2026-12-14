"""
生成 UltraChat 和 UltraFeedback 的两份候选数据清洗预览 cleaning_preview.json。

输入
    项目配置、data/raw/ 下的候选样本和 固定版本的 Qwen 分词器 。
    缺少候选样本时，先运行 python scripts/download_datasets.py --mode audit。
输出
    outputs/data_quality/candidates/ 下的两份 cleaning_preview.json。
运行方式
    在项目根目录运行 python scripts/data_candidates.py。
"""

from transformers import AutoTokenizer

from posttrainlab.data.prepare import clean_rows
from posttrainlab.data.report import length_summary
from posttrainlab.data.sources import (
    PROJECT_DIR,
    SOURCES_CONFIG,
    read_raw_sample,
    read_yaml,
    write_json,
)


def main() -> None:
    """从候选样本估算正式清洗规则的保留情况。

    输入
        读取候选抽样缓存、数据源配置及两份清洗 YAML。
    输出
        写入两份清洗预览，记录保留数、长度分位数与拒收原因。
    """
    catalog = read_yaml(SOURCES_CONFIG)
    output_dir = PROJECT_DIR / "outputs" / "data_quality" / "candidates"
    previews = {}

    for kind in ("sft", "preference"):
        # 读取候选抽样缓存，沿用数据源配置里的抽样参数。
        config = read_yaml(PROJECT_DIR / "configs" / f"data_{kind}.yaml")
        dataset_id = config["dataset_id"]
        source = catalog["sources"][dataset_id]
        split = source["train_split"]
        rows, provenance = read_raw_sample(
            dataset_id, split, catalog["sample_size"], catalog["sample_seed"],
            catalog["shuffle_buffer"], source,
        )

        # 加载固定版本的 Qwen 分词器，复用项目的清洗和长度统计函数。
        tokenizer = AutoTokenizer.from_pretrained(
            config["tokenizer_id"],
            revision=config["tokenizer_revision"],
            trust_remote_code=False,
        )
        accepted, rejected, stats = clean_rows(
            rows, dataset_id, split, kind, tokenizer, config["max_content_tokens"],
        )
        before_tokens = stats["before_tokens"]
        total = length_summary(before_tokens)["total"]

        directory = dataset_id.replace("/", "--")
        path = output_dir / directory / "cleaning_preview.json"
        previews[path] = {
            "raw": stats["raw_rows"],
            "schema_valid": stats["schema_valid_rows"],
            "kept": len(accepted),
            "total_tokens_p50": total["p50"],
            "total_tokens_p95": total["p95"],
            "within_512_content_tokens": sum(row["total"] <= 512 for row in before_tokens),
            "reasons": stats["reasons"],
        }

    # 两份统计都计算完成后，再写出 JSON。
    for path, preview in previews.items():
        write_json(path, preview)
        print(f"已生成 {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
