# FlexiVL

**轻量化多模态增量任务适配与智能路由系统**

**[访问 FlexiVL 官网](https://flexivl.vercel.app/)** · [GitHub Pages 镜像](https://auutuumn222.github.io/FlexiVL/)

官网可直接体验 10 个图文问答历史案例，查看智能路由、增量适配和交互式实验图表。实时问答需要连接正在运行的 Gradio 服务。

FlexiVL 是一个本地智能图文学习助手。上传图片并输入问题后，可以让系统自动选择 ScienceQA、ChartQA 或 TextVQA 的 LoRA Adapter，也可以手动切换模型模式。页面显示真实回答、路由依据、实际使用的 Adapter、耗时和显存。

[项目技术报告](docs/project_report.md) · [实验复现手册](docs/reproduction.md) · [答辩大纲](docs/defense_outline.md)

## 核心功能与架构

- 三个独立 LoRA 复用一份冻结的 Qwen3-VL-2B-Instruct，基座使用 NF4 4-bit 加载。
- 默认用 CPU 上的多语言 MiniLM 语义匹配，可切换到关键词路由。意图模糊或分数不足时，由基础模型回答。
- Gradio 提供图片上传、自动识别、手动模式和可用的外部示例。模型和 Adapter 首次用到时加载。
- 数据、权重、路径、视觉 Token 和路由门槛集中在 `configs/project.toml`。

```mermaid
flowchart LR
    I[图片和问题] --> U[Gradio]
    U --> M{推理模式}
    M -->|自动| R[关键词或 CPU 语义路由]
    M -->|手动| P[本次请求的模型模式]
    R -->|任务明确| P
    R -->|证据不足| B[基础模型模式]
    P --> A[PEFT 激活或禁用 Adapter]
    B --> A
    A --> Q[共享的 NF4 Qwen3-VL-2B-Instruct]
    Q --> O[回答、Adapter、耗时与显存]
```

## 三个任务与数据集

| 任务 | 正式训练实际来源 | 任务指标 | 正式 Adapter |
| --- | --- | --- | --- |
| 科学题目问答 | [ScienceQA-IMG](https://huggingface.co/datasets/lmms-lab/ScienceQA-IMG) | 选项准确率 | `adapters/scienceqa/phase22/` |
| 图表理解 | [ChartQA Parquet](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) | Relaxed Accuracy，数值相对误差容许 5% | `adapters/chartqa/phase23/` |
| 图片文字问答 | [TextVQA Parquet 镜像](https://huggingface.co/datasets/lmms-lab-encoder/textvqa)，上游 [TextVQA](https://textvqa.org/) | 依据十条参考答案的 VQA 共识分 | `adapters/textvqa/phase23/` |

每个任务使用 500 条带图训练题和 120 条验证题。准备脚本保留上游划分，检查答案与图像 Token 的预算。项目使用公开源下载模型和数据，数据本身需要单独准备。

## 本地环境和启动

已验证 Windows 11 x64、RTX 3050 Laptop GPU（4,096 MiB 专用显存）、Python 3.12.7、NVIDIA 驱动 560.81、PyTorch 2.8.0+cu126、TorchVision 0.23.0+cu126、Transformers 4.57.6、bitsandbytes 0.48.2、PEFT 0.18.0、Gradio 5.50.0 和 CPU ONNX Runtime 1.23.2。语义权重为 AVX2 INT8 ONNX。

从项目根目录运行以下 PowerShell 命令，系统需已有 `uv` 和 Python 3.12。

```powershell
uv venv --python 3.12
$projectPython = '.\.venv\Scripts\python.exe'
uv pip install --python $projectPython --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0 torchvision==0.23.0
uv pip install --python $projectPython -r requirements.txt
uv pip check --python $projectPython
& $projectPython -m scripts.check_environment
& $projectPython -m scripts.download_model
& $projectPython -m scripts.download_router_model
& $projectPython -m scripts.prepare_samples
& $projectPython app.py
```

没有 uv 时，可用 `python -m venv .venv`，再将上面的 `uv pip install --python $projectPython` 改为 `& $projectPython -m pip install`，用 `& $projectPython -m pip check` 检查。模型默认从魔搭下载，已有完整权重时跳过，保留 SDK 缓存可从中断处继续。也可用 `--source huggingface` 选择同一官方模型的另一入口。原始权重约 3.96 GiB。`prepare_samples` 是小样本验证步骤，自行上传图片时可跳过。[魔搭模型](https://modelscope.cn/models/Qwen/Qwen3-VL-2B-Instruct) · [Hugging Face 模型](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

打开 [本地 Gradio](http://127.0.0.1:7860)。默认使用语义路由。“手动选择”可对同一题指定基础模型或本地已有的 LoRA。初次获取源码后，下载基座即可用基础模型；三种任务模式需要先在本地训练或另行取得可合法使用的 Adapter。外部示例区域会在相应本地图片和清单就绪后出现。

### LoRA 训练入口

训练前关闭 Gradio，避免两个进程同时占用这张 GPU。准备数据后，用 `python -m scripts.train_scienceqa formal` 训练 ScienceQA。ChartQA 和 TextVQA 完成探测与基线后，分别运行 `python -m scripts.run_open_vqa chartqa train` 与 `python -m scripts.run_open_vqa textvqa train`。正式 Adapter 已存在时，训练脚本保护目标目录。完整的下载、准备、探测、训练与评测顺序见 [实验复现手册](docs/reproduction.md)。

## 实验结果

三项指标含义各异。耗时为 500 条样本训练一轮的循环时间，显存取整卡采样峰值。

| 任务指标 | 基础模型 | LoRA | 变化 | 训练耗时 | 整卡峰值 | Adapter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScienceQA 选项准确率 | 76.67% | 81.67% | +5.00 个百分点 | 1,101.95 秒 | 2,356 MiB | 33.3 MiB |
| ChartQA Relaxed Accuracy | 43.33% | 50.00% | +6.67 个百分点 | 314.04 秒 | 2,143 MiB | 33.3 MiB |
| TextVQA VQA 共识分 | 59.00% | 57.67% | −1.33 个百分点 | 337.11 秒 | 2,141 MiB | 33.3 MiB |

| 路由方法（独立 120 题） | 整体准确率 | 已路由准确率 | 回退率 | 平均耗时 |
| --- | ---: | ---: | ---: | ---: |
| 关键词 | 65.00% | 100.00% | 35.00% | 4.52 ms |
| 语义匹配 | 84.17% | 98.06% | 14.17% | 8.86 ms |

外部 30 张图片中，语义路由正确选择 25 次，5 次回退。基础模型与自动模式均答对 **29/30**，强制对应 LoRA 答对 **28/30**。逐步注册三个 Adapter 后，固定旧题的原始回答和权重校验值一致。[实验分析](docs/project_report.md#9-实验设计与结果分析) · [实验汇总索引](docs/experiment_summary.json)

## 真实页面截图

![FlexiVL 在 Gradio 中实际激活 ScienceQA Adapter 的结果](docs/assets/flexivl-gradio.png)

截图中的植物细胞图为公共领域素材。[来源与署名记录](docs/third_party.md)

## 局限

小字、细线和颜色容易受到 128 个视觉 Token 的限制。语义扩展覆盖率的同时带来两次独立验证误选，回退也可能回答错误。TextVQA 指标下降，外部集每类只有十题，基础模型已经得分很高。Phase 4 记录中的首条 Gradio 请求冷启动用时 59.82 秒。逐步注册实验的结论限于权重和固定样本一致性。

## 参考论文

1. Hu 等，[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)，ICLR 2022。
2. Dettmers 等，[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)，NeurIPS 2023。
3. Yu 等，[Progressive LoRA for Multimodal Continual Instruction Tuning](https://aclanthology.org/2025.findings-acl.143/)，Findings of ACL 2025。FlexiVL 借鉴逐任务增加 LoRA 的思想，实现独立训练和请求级适配器选择，未复现论文的完整方法。

[第三方素材与使用条款](docs/third_party.md)
