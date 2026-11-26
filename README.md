# FlexiVL

**Lightweight Multimodal Incremental Adaptation and Intelligent Routing**

FlexiVL is a local image-and-text learning assistant. Upload a science illustration, chart, or photo with visible text and ask a question. A lightweight CPU router can select one of three independently trained LoRA adapters. The browser interface reports the generated answer, active adapter, routing rationale, latency, and PyTorch GPU memory.

[简体中文](README_zh.md) · [Project report (Chinese)](docs/project_report.md) · [Reproduction guide](docs/reproduction.md) · [Defense outline (Chinese)](docs/defense_outline.md)

## Features

- Science multiple-choice questions, data chart interpretation, and text reading from images.
- Automatic semantic routing or a keyword baseline, with base-model fallback for ambiguous requests.
- Manual selection of the base model or any locally available task adapter.
- One frozen Qwen3-VL-2B-Instruct model on the GPU. PEFT loads each adapter as needed.
- Local Gradio UI, fixed evaluation protocols, and scripts for dataset preparation, QLoRA training, and regression checks.

## System architecture

```mermaid
flowchart LR
    A[Image and question] --> B[Local Gradio]
    B --> C{Selection}
    C -->|Automatic| D[CPU task router]
    C -->|Manual| E[Requested mode]
    D -->|Task accepted| F[Local PEFT adapter]
    D -->|Uncertain or general| G[Base mode]
    E --> F
    E --> G
    F --> H[Shared NF4 Qwen3-VL-2B-Instruct]
    G --> H
    H --> I[Answer, active adapter, time, and memory]
```

`app.py` handles requests and UI state. `src/routing.py` scores task intent. `src/adapter_registry.py` resolves enabled adapters from `configs/project.toml`. `src/inference.py` loads the base model, activates or disables PEFT adapters, and generates answers. `scripts/` holds the download, training, evaluation, and plotting commands.

## Tasks and datasets

| Task | Actual training source | Validation metric | Local adapter |
| --- | --- | --- | --- |
| ScienceQA | [ScienceQA-IMG](https://huggingface.co/datasets/lmms-lab/ScienceQA-IMG) | Option accuracy | `adapters/scienceqa/phase22/` |
| ChartQA | [ChartQA Parquet](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) | Relaxed Accuracy with 5% relative numeric tolerance | `adapters/chartqa/phase23/` |
| TextVQA | [TextVQA Parquet mirror](https://huggingface.co/datasets/lmms-lab-encoder/textvqa), based on [TextVQA](https://textvqa.org/) | VQA consensus score against ten references | `adapters/textvqa/phase23/` |

The formal experiments used 500 image-containing training examples and 120 validation examples per task. The preparation scripts preserve upstream splits, check the token budget, and write local manifests. Dataset images and released model files are fetched separately under their source terms.

## Verified Windows setup

Windows 11 x64, NVIDIA RTX 3050 Laptop GPU with **4,096 MiB dedicated VRAM**, Python 3.12.7, NVIDIA driver 560.81, PyTorch 2.8.0+cu126, TorchVision 0.23.0+cu126, Transformers 4.57.6, bitsandbytes 0.48.2, PEFT 0.18.0, Gradio 5.50.0, and CPU ONNX Runtime 1.23.2. The semantic model uses an AVX2 INT8 export. Check CUDA and the NF4 kernel before loading the model. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

Run these PowerShell commands from the project root with Python 3.12 and `uv` available.

```powershell
uv venv --python 3.12
$projectPython = '.\.venv\Scripts\python.exe'
uv pip install --python $projectPython --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0 torchvision==0.23.0
uv pip install --python $projectPython -r requirements.txt
uv pip check --python $projectPython
& $projectPython -m scripts.check_environment
```

With pip, run `python -m venv .venv` and replace each `uv pip install --python $projectPython` with `& $projectPython -m pip install`. Use `& $projectPython -m pip check` for the dependency check.

## Download, prepare data, and run

```powershell
& $projectPython -m scripts.download_model
& $projectPython -m scripts.download_router_model
& $projectPython -m scripts.prepare_samples
& $projectPython app.py
```

The model downloader uses ModelScope by default, resumes downloads when the SDK cache is available, and validates the local checkpoint against its expected size and SHA-256. The official original Transformers weights are about 3.96 GiB. `--source huggingface` selects the alternate official endpoint. `prepare_samples` is optional for plain uploads. It downloads a small local sample set for smoke tests. [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-VL-2B-Instruct) · [Hugging Face](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

Open [Gradio at 127.0.0.1:7860](http://127.0.0.1:7860). Upload an image and enter a question, or choose an external example if its assets are available locally. Automatic mode defaults to semantic routing. Manual mode lists the base model and the adapters present on disk. A clean checkout can use the base model after downloading its weights. The three adapter options require local training or a separately obtained authorized copy.

### Reproduce QLoRA training

Close the Gradio process before using the same GPU for training. Use the task-specific download and preparation commands first. Train ScienceQA with `python -m scripts.train_scienceqa formal`. Train ChartQA and TextVQA with `python -m scripts.run_open_vqa chartqa train` and `python -m scripts.run_open_vqa textvqa train` after the prescribed probes and baselines. Existing formal adapter directories are protected from overwrites. See the guide for exact commands and the order of preparation, training, and scoring. [Reproduction guide](docs/reproduction.md)

## Recorded experiments

The three dataset scores use different metrics. Training times are for the 500-sample, one-epoch loops. Peaks are device-wide NVIDIA samples.

| Task metric | Base | LoRA | Change | Training time | GPU peak | Adapter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScienceQA option accuracy | 76.67% | 81.67% | +5.00 pp | 1,101.95 s | 2,356 MiB | 33.3 MiB |
| ChartQA Relaxed Accuracy | 43.33% | 50.00% | +6.67 pp | 314.04 s | 2,143 MiB | 33.3 MiB |
| TextVQA VQA consensus | 59.00% | 57.67% | −1.33 pp | 337.11 s | 2,141 MiB | 33.3 MiB |

| Router on 120 held-out inputs | Overall | Among routed | Fallback | Mean routing |
| --- | ---: | ---: | ---: | ---: |
| Keywords | 65.00% | 100.00% | 35.00% | 4.52 ms |
| Semantic | 84.17% | 98.06% | 14.17% | 8.86 ms |

The external evaluation contained 30 images with verified answers. Semantic routing selected the correct task on 25 and fell back on the other five. The base and automatic modes both answered **29/30** under the frozen scoring rules. Forcing the corresponding adapter scored **28/30**. Incremental registration kept the saved weights and exact answers on a small set of fixed earlier-task examples unchanged. [Experiment details](docs/project_report.md#9-实验设计与结果分析) · [Release experiment summary](docs/experiment_summary.json)

## Screenshot

![FlexiVL live Gradio result with the selected ScienceQA LoRA](docs/assets/flexivl-gradio.png)

The screenshot captures a real model response to a public-domain plant cell diagram. [Image source and attribution](docs/third_party.md)

## Limitations

The verified setup is a single Windows CUDA machine. Limited visual tokens can obscure small OCR text and fine chart details. A routing fallback responds with the base model and can still yield an incorrect answer. The external set is small, and the TextVQA validation score declined after tuning. The first cold request in the Phase 4 Gradio record took 59.82 seconds.

This is request-level adapter selection. The application uses one adapter per specialized request and the frozen base for fallback. The current experiments measure modular registration and fixed-sample behavior. Conclusions about continual learning across new data or general performance gains would require additional experiments.

## References

1. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.
2. Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314), NeurIPS 2023.
3. Yu et al., [Progressive LoRA for Multimodal Continual Instruction Tuning](https://aclanthology.org/2025.findings-acl.143/), Findings of ACL 2025. FlexiVL borrows the task-wise expansion idea. Its implementation uses independently trained adapters and a separate request router.

See [third-party materials and terms](docs/third_party.md) for attribution and upstream sources.

