# FlexiVL 项目技术报告

**轻量化多模态增量任务适配与智能路由系统**  
Lightweight Multimodal Incremental Adaptation and Intelligent Routing  
应用场景为本地智能图文学习助手。

## 1. 摘要

FlexiVL 让用户上传一张图片并输入问题，由一份 Qwen3-VL-2B-Instruct 基座完成图文问答。科学选择题、图表理解和图片文字问答各有一个独立的 LoRA。训练在 Windows 11、RTX 3050 Laptop GPU 4GB 上完成，基座使用 NF4 4-bit 双重量化并冻结视觉编码器和语言基座，显存主要用于基座推理和少量 LoRA 参数的反向传播。默认路由在 CPU 上用量化 MiniLM 比较问题与示例的语义相似度，证据不足时回退到基础模型。

本机正式训练每项使用 500 张带图训练题和 120 道固定验证题。ScienceQA 选项准确率提高 5.00 个百分点，ChartQA Relaxed Accuracy 提高 6.67 个百分点，TextVQA VQA 共识分下降 1.33 个百分点。在 120 道独立路由题上，语义路由的整体正确率从关键词基线的 65.00% 提高到 84.17%。在 30 道外部题上，自动模式和基础模型均答对 29 题，强制对应 LoRA 答对 28 题。逐步注册实验中，已有权重的 SHA-256 保持一致，固定旧题的原始答案保持一致。

## 2. 研究背景与意义

学生提出的图文问题有时是在问科学概念，有时是在找最大的一根柱，有时只想读出照片上的路牌。基础视觉语言模型能处理三类输入，专门训练有机会改善解题格式或特定能力。普通学习电脑只有有限显存，反复维护完整模型或全量训练的成本较高。该项目测试两件可在课程规模内核验的事。第一，4GB 设备能否完成小规模的真实多模态训练并独立保存三个任务增量。第二，轻量路由能否减少用户手工切换，并在任务意图不明确时保留通用模式。

## 3. 相关研究与参考论文

- **LoRA** 将某层的可学习更新表达为低秩矩阵乘积，保留原权重，优化两个更小的矩阵。FlexiVL 将这类更新插在语言层投影，为每个任务保存独立文件。 [Hu 等，ICLR 2022](https://arxiv.org/abs/2106.09685)
- **QLoRA** 将梯度通过冻结的 4-bit 基座传给 LoRA，原论文提出 NF4、双重量化和分页优化器等方案。FlexiVL 使用 NF4 和双重量化，并用本机 PyTorch AdamW 更新语言层 LoRA。 [Dettmers 等，NeurIPS 2023](https://arxiv.org/abs/2305.14314)
- **ProgLoRA** 在多模态持续指令微调中为新增任务扩充 LoRA 池，并研究任务感知分配与任务回忆。FlexiVL 借鉴了逐任务增加 LoRA 的思想。项目分别从冻结基座训练独立 Adapter，用外部路由处理请求，未完整复现 ProgLoRA 的算法或基准。 [Yu 等，Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.143/)
- **多模态基座和语义编码** 分别采用 Qwen3-VL-2B-Instruct 与多语言 MiniLM-L12-v2。基座读取图片和文本，语义编码器主要分析文字，缩略图的颜色结构只用于辅助。 [Qwen3-VL 官方模型卡](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [MiniLM 模型卡](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)

## 4. 系统总体架构

[系统架构和四张流程图](diagrams.md)

| 层 | 实现 | 职责 |
| --- | --- | --- |
| 交互层 | `app.py`、Gradio | 接收图片与问题，选择自动或手动模式，展示生成结果 |
| 路由层 | `src/routing.py`、`configs/router_examples.json` | 关键词与语义分类，输出得分依据、耗时与回退决定 |
| 权重注册 | `src/adapter_registry.py`、`configs/project.toml` | 将可用任务映射到本地 Adapter，检查配置和权重文件存在 |
| 推理层 | `src/inference.py`、Transformers、PEFT、bitsandbytes | 在一份量化基座上加载和切换 Adapter，生成答案并测显存 |
| 数据层 | `src/dataset_sources.py`、`src/scienceqa.py`、`src/open_vqa.py` | 下载或按范围读取、准备训练样本与验证清单、评分 |
| 实验层 | `scripts/` | QLoRA、独立进程重载、路由划分、测试运行和图表生成 |

数据准备从原始划分读取图片与问题，把任务需要的答案整理成监督目标。训练得到三个独立权重目录。在线请求从 Gradio 进入，自动模式先得出任务，手动模式直接用用户选择。推理层通过 PEFT 的 `set_adapter` 激活并核查当前 Adapter，基础模型分支使用 `disable_adapter`。GPU 中共享一份基座，已有 Adapter 按需加载并留在进程中。请求在 Gradio 队列中串行推理，避免更换 Adapter 时状态互相影响。

## 5. 数据集与数据预处理

Phase 1 先从公开源准备三类小样本，实际保存 ScienceQA 64 条、ChartQA 76 条和 TextVQA 96 条。使用 Pillow 检查解码，从原始划分保留行号、问题、图片和答案。对于 Parquet，项目优先用 HTTP Range 读取所需文件片段。下载和错误信息保留在本地记录。正式训练针对三类任务分别准备 500 条训练、120 条验证，种子为 42，并保持原始 train 与验证划分。

| 任务 | 实际数据源与划分 | 监督信号 | 验证规则 |
| --- | --- | --- | --- |
| ScienceQA | [ScienceQA-IMG](https://huggingface.co/datasets/lmms-lab/ScienceQA-IMG) `train` / `validation` | 用原始答案索引映射为选项字母，题干保留提示和选项 | 接受单独字母或开头的明确选项标号，以全部 120 题为分母 |
| ChartQA | [ChartQA Parquet](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) `train` / `val` | 图表、问题和简短数值或类别名 | 数值相对误差在 5% 内得分，百分比统一成小数，零值精确比较，文本按规则匹配 |
| TextVQA | [TextVQA Parquet 镜像](https://huggingface.co/datasets/lmms-lab-encoder/textvqa) `train` / `validation` | 训练取规范化后票数最高的答案所对应的一条原文，保留全部十条用于验证 | 预测和参考采用相同标准化，对十条参考逐一留出后取共识分均值 |

三项任务均先检查图片、序列长度和答案 Token。超预算题被筛除，避免切断图像或答案。训练时仅在回答及 EOS 处计算损失。ScienceQA 正式预算 64 视觉 Token，ChartQA 和 TextVQA 为 128。三者训练序列上限 224，答案与 EOS 上限分别为 4、12、12。这里每个视觉 Token 对应 1,024 个预算像素，保留原始长宽比的实际 Token 数可低于上限。

外部测试另取三类各 10 张图，每图一题。ScienceQA 与 TextVQA 来自 Wikimedia Commons。科学题通过图像和来源说明核对，OCR 题按实图转录。ChartQA 使用 OWID 的已发布图表，从相应 CSV 核对读数。全部 30 条都通过源证据核对，评测前冻结清单与评分。SHA-256 和近似图像特征扫描了本地实际持有的 3,034 张图片，未命中。此范围只能覆盖本地已下载的数据图。 [外部图像来源与许可](third_party.md)

## 6. QLoRA 增量任务适配

### 6.1 为什么本机能运行

基础模型权重约 3.96 GiB，加载后适合量化的 CUDA 线性层用 NF4，双重量化进一步压缩量化参数，计算使用 FP16。原始基座和视觉编码器冻结。训练只在语言模型 28 层、每层七类投影中加 LoRA，合计 196 个目标模块、392 个可训练张量、8,716,288 个 FP32 参数。正式权重每个 34,922,600 字节，约 33.3 MiB。

| 配置 | 实际设置 |
| --- | --- |
| 量化与注意力 | NF4 4-bit 双重量化，FP16 计算，SDPA |
| LoRA | rank 8、alpha 16、dropout 0，无 bias |
| 目标投影 | q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj |
| 更新 | batch size 1，梯度累积 4，AdamW 学习率 1e-4，梯度裁剪 1.0 |
| 训练规模 | 每任务一轮、500 次 backward、125 次 optimizer.step |
| 训练内存措施 | 语言层非重入 gradient checkpointing、训练关闭 KV cache、仅将预测答案和 EOS 的位置投影到完整词表 |
| 正式训练停止条件 | NVIDIA 整卡采样达 3,695 MiB 时退出，保留约 400 MiB 安全空间 |

训练采用 Transformers 的 Qwen3-VL、PEFT 及直接 PyTorch 循环。脚本校验目标参数集合、冻结权重梯度、优化器步数及磁盘重载后的张量。分任务各自从同一基座出发，正式 Adapter 保存时使用暂存目录，已有正式目录受覆盖保护。

### 6.2 先测通，再扩大

Phase 2.1 在 4 道真实 ScienceQA 图文题上做 4 次 backward、1 次 AdamW 更新，检查到 196 个 LoRA 张量发生变化。Loss 均值 4.0118，训练循环 3.80 秒，整卡峰值 2,703 MiB。保存后在独立进程比较 392 个张量，并用另一张验证图生成答案。ScienceQA 再用 100 题跑 25 次更新进行短验证，随后独立开始 500 题正式训练。ChartQA 做过 64 和 128 视觉 Token 两档的 8 题可行性探测。TextVQA 的 64/128 Token 对照显示，更高预算能恢复部分小字，仍有字符无法完整读出。

## 7. 智能任务路由

关键词基线对中英文图表术语、选项结构、文字读取意图等加权。最高规则分至少 3 且领先至少 2 才接受。显示命中的依据，用户可以判断分派为什么发生。

语义方案用多语言 MiniLM-L12-v2 的官方 AVX2 INT8 ONNX 模型，权重大小为 118,453,870 字节，约 113 MiB。ONNX Runtime 使用 CPU，两线程，输入上限 128 Token。问题向量通过掩码均值池化和 L2 归一化处理。每个任务和通用类别有一组手写中英示例，输入与示例的归一化向量点积等于余弦相似度。每类取最相近三条的均值。图表外观可给 ChartQA 加 0.015，选择题格式可给 ScienceQA 加 0.060，这两项只参与排序。最高项是有效任务、原始余弦均值达到 0.24、加权排序比第二名领先 0.02 时才使用对应 Adapter。

明显含糊的句子提前回退。通用类排第一、最高分不足、两个候选接近、语义模型不可用或对应 Adapter 缺失时，最终推理由基础模型完成。本项目的“置信度”是门槛与排序差提供的判定依据，分数未经概率校准。系统在每次请求开始时只选一个已保存的 Adapter 或基础模型。模型内部没有逐 Token 的专家门控。 [智能路由流程图](diagrams.md#智能路由)

## 8. 系统实现与 UI

当前页面名为 FlexiVL，服务绑定 `127.0.0.1:7860`。用户可上传图片，也可从可用的外部案例中选择预填输入，点击“开始推理”才触发实际 GPU 生成。手动模式可用基础模型或已落盘的三个 LoRA。界面显示识别任务、实际模式、路由原因、路由耗时、推理耗时、后端总耗时、PyTorch 峰值及 Token 数。收尾时重新启动服务并在 Edge 浏览器上传植物细胞图，实际激活 ScienceQA LoRA 并答出 B，该次冷启动总耗时为 60.44 秒。

Qwen3-VL 以确定性方式生成。默认视觉上限 128、问题上限 256、输出上限 48 Token。生成遇到 CUDA OOM 时，推理尝试一次 64 视觉 Token 和 24 输出 Token。服务在首次请求加载模型，首次使用语义方式及新 Adapter 也会有初始化成本。用户可在同一输入上手动切换做对照。 [真实页面截图](assets/flexivl-gradio.png)

## 9. 实验设计与结果分析

### 9.1 系统与显存口径

Windows 11 25H2，Python 3.12.7，RTX 3050 Laptop GPU 4,096 MiB 专用显存、计算能力 8.6、NVIDIA 驱动 560.81。PyTorch 2.8.0+cu126 运行时为 CUDA 12.6，NF4 CUDA 内核已实测。PyTorch 峰值“已分配”指程序张量用量，“已保留”含缓存分配器持有空间。整卡峰值由 `nvidia-smi` 每约 100 ms 采样，含桌面及其他进程，有可能略过短时峰值。训练表用训练循环的整卡采样，训练用时另列，不含模型载入。路由延迟以预热后的后端运行时间为主。

Phase 1 首批样例验证三类图片能真实推理。默认设置下单次推理约 3.53–4.61 秒，PyTorch 峰值分配约 1,565 MiB。已出现图表颜色答错，三个默认样例也都触及 48 个输出 Token。该阶段定位为链路检查。

### 9.2 微调前后

每项基础模型和 LoRA 比较使用相同验证清单和相同任务内评分。各任务的指标衡量不同能力。

| 任务指标 | 训练 / 验证 | 基础模型 | LoRA | 变化 | 训练循环 | 整卡训练峰值 | 权重大小 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ScienceQA 选项准确率 | 500 / 120 | 92/120，76.67% | 98/120，81.67% | +5.00 pp | 1,101.95 秒 | 2,356 MiB | 33.3 MiB |
| ChartQA Relaxed Accuracy | 500 / 120 | 43.33% | 50.00% | +6.67 pp | 314.04 秒 | 2,143 MiB | 33.3 MiB |
| TextVQA VQA 共识分 | 500 / 120 | 59.00% | 57.67% | −1.33 pp | 337.11 秒 | 2,141 MiB | 33.3 MiB |

ScienceQA 可解析回答从 118 道增至 120 道。基线在训练前依据最终明确选项规则重新解析原始生成，相关记录保留。ChartQA 的验证值在同一协议上改善。TextVQA 的正式训练末十步平均损失比首十步低，独立验证分反而下降，说明训练拟合和泛化须分开看。实测有漏掉网址连字符、忽略细小 OCR 字符的例子。分辨率、样本覆盖与训练规模是可能影响因素，现有实验未能分离各自作用。 [微调前后对比图](assets/phase2-performance.png)

### 9.3 路由方法

每类从原始验证划分中固定 12 道用于门槛校准、40 道最终测试、6 道演示候选，按问题和图片隔离。总测试数 120。整体按所有题计算，回退算未命中。已路由准确率只在系统决定使用任务 Adapter 的题中计算。

| 路由 | 整体正确 | 已路由正确 | 回退率 | 平均路由耗时 |
| --- | ---: | ---: | ---: | ---: |
| 关键词 | 78/120，65.00% | 78/78，100.00% | 42/120，35.00% | 4.52 ms |
| 语义匹配 | 101/120，84.17% | 101/103，98.06% | 17/120，14.17% | 8.86 ms |

语义路由多覆盖了隐含 OCR 意图，TextVQA 路由正确数由 8/40 变为 31/40。与此同时，整体出现两次误选，已路由准确率下降 1.94 个百分点，表明覆盖和接受后准确率之间有取舍。两种方法在另六条模糊问题上均回退。 [两种路由方法对比图](assets/phase3-routing.png)

### 9.4 真实外部图片

按同图、同问题比较自动语义路由、禁用 Adapter 的基础模型和手动激活对应 Adapter。自动正确选中对应权重时，该次真实生成也用于指定 LoRA 对照。Choice 接受选项字母或明确选项文本，图表数字按题目精度作精确比较，短文本按规范化后的字面匹配。它与上面的数据集原指标独立。

| 任务 | 验证答案数 | 路由正确 | 回退 | 基础模型 | 自动模式 | 对应 LoRA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScienceQA | 10 | 7 | 3 | 10/10 | 10/10 | 10/10 |
| ChartQA | 10 | 10 | 0 | 10/10 | 9/10 | 9/10 |
| TextVQA | 10 | 8 | 2 | 9/10 | 10/10 | 9/10 |
| 总计 | 30 | 25 | 5 | 29/30 | 29/30 | 28/30 |

五次回退均实际由基础模型回答，误选 Adapter 为零。平均路由 14.99 ms，自动推理阶段 0.96 秒，自动后端总耗时 1.04 秒，整卡采样峰值 1,957 MiB。ChartQA 有一题 LoRA 将标准值 0.6 答成 0.7。禁烟标志题触发回退，基础模型返回完整词组，对应 TextVQA LoRA 只答出 “no”。另有一题基础模型在解释和列表中写出了 RED ROUTE，未通过预设短文本规则。Phase 4 Gradio 三个案例的实际回答为 B、2020、stop，首次冷启动后端总耗时 59.82 秒。小样本、较高基线和格式规则共同限制了结论。 [外部图片端到端结果图](assets/external-results.png)

### 9.5 增量注册

在同一进程复用基座，依次只注册 ScienceQA、新增 ChartQA、新增 TextVQA。每一步写入该阶段的启用配置，读取后真实加载新增 Adapter。复跑 Phase 3 演示划分的固定任务样本。

| 阶段 | 启用任务 | 写入与读取配置 | 新权重加载 | Adapter 目录总占用 | 整卡峰值 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | ScienceQA | 9.19 ms | 0.53 秒 | 33.3 MiB | 2,025 MiB |
| 2 | ScienceQA + ChartQA | 8.43 ms | 0.33 秒 | 66.6 MiB | 2,059 MiB |
| 3 | ScienceQA + ChartQA + TextVQA | 13.47 ms | 0.38 秒 | 99.9 MiB | 2,091 MiB |

阶段 1→2 的两条 ScienceQA 回答完全一致，阶段 2→3 的两条 ScienceQA 与两条 ChartQA 回答完全一致。三个 Adapter 的权重及配置 SHA-256 在前后相同。ScienceQA 固定题为 2/2，ChartQA 固定题为 1/2，新增后分数未变。这说明现有任务模块可以在同一基座上分阶段注册及复用。持续学习研究一般涉及持续参数更新、知识迁移和遗忘测量，这些需要相应的实验协议。 [增量注册示意](diagrams.md#增量注册示意)

[结构化实验摘要与本地原始记录索引](experiment_summary.json)

## 10. 项目特色与技术亮点

1. **低资源设备上的模块化增量适配。** 在 RTX 3050 Laptop 4GB 专用显存内完成三项真实 QLoRA，冻结共享基座，每任务仅存约 33.3 MiB。逐项注册已有独立权重，旧任务无需重训，固定旧题输出一致。
2. **带回退的 CPU 语义路由。** 保留关键词基线，用 INT8 ONNX 对问题做语义编码，结合多个示例和两道门槛，在独立路由集上将整体正确率由 65.00% 提至 84.17%。保留规则分、相似度、回退和误选记录，便于追溯。

两点属于课程项目的方法改进和工程实现。解题质量、路由性能、权重一致性分别用相应的证据说明。

## 11. 局限性与未来展望

正式训练每任务只做 500 条和一个种子，缺少多次重复和更丰富的验证。外部题每类只有 10 张，且图表集中于一个开放站点。固定旧题只有每任务两条，能验证注册链路稳定，代表性有限。语义路由主要依赖问题，缩略图只能给弱结构线索。小字、细线和颜色容易受 Token 预算影响；首轮初始化对演示时延明显。后续可在独立数据上扩大样本和重复次数，比较清晰度、覆盖率和时延，补充格式稳健性检查及更系统的 OCR 误差分析。

## 12. 总结

FlexiVL 验证了 4GB 本机上能完成三个独立 QLoRA Adapter 的训练、重载、真实路由及逐步注册。语义路由覆盖更广，部分任务在数据集验证中得分改善。TextVQA 的下降和外部集上基础模型与自动模式持平是同等重要的结果。项目可从本地 Gradio 展示完整推理链路，并通过保留的独立实验材料核对各项结论。

## 13. 参考文献

1. Hu, E. J., et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022. [论文](https://arxiv.org/abs/2106.09685)
2. Dettmers, T., et al. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS, 2023. [论文](https://arxiv.org/abs/2305.14314)
3. Yu, Y., Zhang, D., Ren, Y., Zhao, X., Chen, X., and Chu, C. Progressive LoRA for Multimodal Continual Instruction Tuning. Findings of ACL, 2025, pp. 2779–2796. [论文](https://aclanthology.org/2025.findings-acl.143/)
4. Lu, P., et al. Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering. NeurIPS, 2022. [论文](https://arxiv.org/abs/2209.09513)
5. Masry, A., et al. ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning. Findings of ACL, 2022. [论文](https://arxiv.org/abs/2203.10244)
6. Singh, A., et al. Towards VQA Models That Can Read. CVPR, 2019. [论文](https://arxiv.org/abs/1904.08920) · [VQA 评测规则](https://visualqa.org/evaluation.html)
7. Qwen Team. Qwen3-VL. [官方模型与用法](https://github.com/QwenLM/Qwen3-VL)
8. Sentence Transformers. Paraphrase Multilingual MiniLM-L12-v2. [模型说明](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
