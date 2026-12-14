# 上游来源与许可证

项目代码的许可证待定。

| 用途 | 上游项目与固定版本 | 上游标注 |
| --- | --- | --- |
| Base 和 Tokenizer | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | Apache-2.0 |
| SFT | [UltraChat 200K](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a) | MIT |
| 偏好对 | [UltraFeedback Binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/tree/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85) | MIT |
| 数学能力抽查 | [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) | MIT |
| 候选数据调研 | [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/d8d97fe9e96fcd19cc8fc31bd04ee393422abfbb) · [OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) | MIT · Apache-2.0 |

安装版本见 [依赖锁定文件](../requirements-lock.txt)，核心依赖的项目源码许可证见下表。

| 依赖 | 上游许可证 |
| --- | --- |
| PyTorch | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| Transformers | [Apache-2.0](https://github.com/huggingface/transformers/blob/main/LICENSE) |
| TRL | [Apache-2.0](https://github.com/huggingface/trl/blob/main/LICENSE) |
| PEFT | [Apache-2.0](https://github.com/huggingface/peft/blob/main/LICENSE) |
| Datasets | [Apache-2.0](https://github.com/huggingface/datasets/blob/main/LICENSE) |
| Accelerate | [Apache-2.0](https://github.com/huggingface/accelerate/blob/main/LICENSE) |
| Safetensors | [Apache-2.0](https://github.com/huggingface/safetensors/blob/main/LICENSE) |
| Hugging Face Hub | [Apache-2.0](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) |

算法学习入口见 [Bradley–Terry](https://doi.org/10.1093/biomet/39.3-4.324)、[InstructGPT](https://arxiv.org/abs/2203.02155)、[DPO](https://arxiv.org/abs/2305.18290)、[PPO](https://arxiv.org/abs/1707.06347) 与 [GAE](https://arxiv.org/abs/1506.02438)。
