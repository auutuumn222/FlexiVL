# FlexiVL 复现实验命令

以下为 Windows PowerShell 命令，从项目根目录运行。先按 [README](../README_zh.md) 安装依赖和获取模型。GPU 训练和命令行推理前关闭本项目的 Gradio 服务。首次复现可使用干净工作目录，正式权重目录存在时脚本会保护现有文件，部分实验命令会重写同名结果报告。

```powershell
$projectPython = '.\.venv\Scripts\python.exe'
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
New-Item -ItemType Directory -Force -Path results | Out-Null
& $projectPython -m scripts.check_environment
& $projectPython -m scripts.download_model
& $projectPython -m scripts.download_router_model
```

## Phase 1 与 QLoRA 冒烟

```powershell
& $projectPython -m scripts.prepare_samples
& $projectPython -m scripts.smoke_inference
& $projectPython -m scripts.qlora_smoke
& $projectPython -m scripts.smoke_adapter
```

默认小样本写入 `datasets/<task>/`。`scripts.download_full_datasets <task>` 可先查看完整包计划，显式加 `--download` 才获取完整数据。

## ScienceQA 正式验证

```powershell
& $projectPython -m scripts.download_scienceqa --split train --count 700
& $projectPython -m scripts.download_scienceqa --split validation --count 175
& $projectPython -m scripts.prepare_scienceqa
& $projectPython -m scripts.evaluate_scienceqa baseline
& $projectPython -m scripts.train_scienceqa pilot
& $projectPython -m scripts.train_scienceqa formal
& $projectPython -m scripts.evaluate_scienceqa lora
& $projectPython -m scripts.evaluate_scienceqa compare
```

## ChartQA 与 TextVQA

```powershell
& $projectPython -m scripts.download_open_vqa chartqa train --count 580
& $projectPython -m scripts.download_open_vqa chartqa validation --count 160
& $projectPython -m scripts.run_open_vqa chartqa prepare
& $projectPython -m scripts.run_open_vqa chartqa probe --visual-tokens 64
& $projectPython -m scripts.run_open_vqa chartqa probe --visual-tokens 128
foreach ($stage in 'baseline', 'train', 'lora', 'compare') {
    & $projectPython -m scripts.run_open_vqa chartqa $stage
    if ($LASTEXITCODE -ne 0) { break }
}

& $projectPython -m scripts.download_open_vqa textvqa train --count 145
& $projectPython -m scripts.download_open_vqa textvqa validation --count 160
foreach ($shard in 6, 12, 19) {
    & $projectPython -m scripts.download_open_vqa textvqa train --count 145 --shard $shard
    if ($LASTEXITCODE -ne 0) { break }
}
& $projectPython -m scripts.run_open_vqa textvqa prepare --train-shards 6 12 19
& $projectPython -m scripts.run_open_vqa textvqa probe --visual-tokens 128
foreach ($stage in 'baseline', 'train', 'lora', 'compare') {
    & $projectPython -m scripts.run_open_vqa textvqa $stage
    if ($LASTEXITCODE -ne 0) { break }
}
```

## 路由与真实场景

先在已经准备好的验证数据上建立路由划分。复查校准和最终测试互斥，保持 `configs/project.toml` 中发布时的门槛。

```powershell
& $projectPython -m scripts.benchmark_router prepare
& $projectPython -m scripts.benchmark_router calibrate
& $projectPython -m scripts.benchmark_router test
```

已有外部冻结清单时可直接运行评测。干净工作目录可按以下 ID 重新收集。源站图片和数据表可能更新，需要再核对图片、许可和正确答案，保留新生成的清单哈希。收集出错时按站点限制处理。

```powershell
& $projectPython -m scripts.collect_phase4 --thumbnails
& $projectPython -m scripts.collect_phase4 --finalize s01 s02 s03 s04 s05 s06 s08 s09 s10 s11 c01 c02 c03 c04 c05 c06 c07 c08 c09 c10 t01 t03 t04 t05 t06 t08 t11 t13 t15 t17
& $projectPython -m scripts.run_phase4 external
& $projectPython -m scripts.run_phase4 incremental
```

图表渲染是可选步骤。历史图用 Matplotlib 3.9.2 生成，系统需要可用的中文字体。

```powershell
uv pip install --python $projectPython matplotlib==3.9.2
$env:MPLCONFIGDIR = "$PWD\.cache\mpl-phase4"
& $projectPython -m scripts.plot_phase4
```

## Gradio

```powershell
& $projectPython app.py
```

页面为 [http://127.0.0.1:7860](http://127.0.0.1:7860)。另一个终端可运行 `python -m scripts.smoke_router_ui`。脚本使用 Phase 3 演示清单和已保存的 Adapter，会更新同名本地运行记录。
