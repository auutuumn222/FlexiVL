# FlexiVL 架构与流程图

## 系统总体架构

```mermaid
flowchart LR
    Input["图片 + 问题"] --> UI["Gradio · app.py"]
    UI --> Mode{"自动或手动"}
    Mode -->|自动| Router["CPU 路由 · src/routing.py"]
    Mode -->|手动| Choose["用户选定模式"]
    Router -->|接受任务| Registry["本地 Adapter 注册 · src/adapter_registry.py"]
    Router -->|回退| Base["基础模式"]
    Choose --> Registry
    Choose --> Base
    Registry -->|"PEFT：加载并激活一个"| Engine["共享 Qwen3-VL-2B-Instruct · GPU NF4"]
    Base -->|"PEFT：禁用已载入 Adapter"| Engine
    Engine --> Result["实时回答、Adapter、耗时、GPU 指标"]
```

## QLoRA 增量任务适配

```mermaid
flowchart TB
    Split["原始 train / validation 分开"] --> Filter["解码图片，检查视觉与文本预算"]
    Filter -->|训练题| Pack["图片、问题、答案；屏蔽提示词的 Loss"]
    Filter -->|验证题| Hold["固定验证清单，供基础模型与 LoRA 对比"]
    Base["官方权重 → NF4 双量化，冻结基座和视觉编码器"] --> Lora["语言层投影加入 rank 8 LoRA"]
    Pack --> Lora
    Lora --> Run["每次 1 样本，累积 4 次梯度再做 AdamW 更新"]
    Run --> Save["独立保存 ScienceQA / ChartQA / TextVQA Adapter"]
    Save --> Eval["独立加载、对照验证"]
    Hold --> Eval
```

## 智能路由

```mermaid
flowchart TB
    R["问题规范化 + 缩略图弱线索"] --> A{"明显模糊或无明确意图"}
    A -->|是| F["基础模型"]
    A -->|否| M{"路由方法"}
    M -->|关键词| K["中英文规则计分，比较首位与次位"]
    M -->|语义| S["CPU MiniLM INT8 ONNX 编码"]
    S --> C["各类取最相似 3 条余弦平均，加入选项和图表弱线索"]
    C --> T{"任务第一，原始相似度 ≥ 0.24，排序领先 ≥ 0.02"}
    K --> U{"规则分 ≥ 3，排序领先 ≥ 2"}
    T -->|是| P["激活对应 Adapter"]
    U -->|是| P
    T -->|否| F
    U -->|否| F
```

## 增量注册示意

```mermaid
flowchart LR
    S1["阶段 1：ScienceQA"] -->|"只增加 ChartQA 注册项"| S2["阶段 2：ScienceQA + ChartQA"]
    S2 -->|"只增加 TextVQA 注册项"| S3["阶段 3：ScienceQA + ChartQA + TextVQA"]
    S1 --> C["逐阶段读取文件 SHA-256，复跑固定旧题"]
    S2 --> C
    S3 --> C
    C --> R["旧题原始回答一致；三个权重文件哈希一致"]
```

实验图可直接用于答辩。 [微调前后](assets/phase2-performance.png) · [路由方法](assets/phase3-routing.png) · [外部端到端](assets/external-results.png) · [Gradio 真实截图](assets/flexivl-gradio.png)
