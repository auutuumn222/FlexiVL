import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEST = RESULTS / "phase4"
TASKS = ("scienceqa", "chartqa", "textvqa")
NAMES = {"scienceqa": "ScienceQA", "chartqa": "ChartQA", "textvqa": "TextVQA"}
COLORS = ("#52738e", "#07837d", "#cb6a39")


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def labeled_bars(ax, categories, series, decimals=1):
    width = 0.74 / len(series)
    for index, (label, values) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        bars = ax.bar([i + offset for i in range(len(categories))], values, width * 0.9,
                      label=label, color=COLORS[index], zorder=3)
        ax.bar_label(bars, labels=[f"{value:.{decimals}%}" for value in values], padding=4, fontsize=9)
    ax.set_xticks(range(len(categories)), categories)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.2, zorder=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncols=len(series), frameon=False)


def finish(fig, filename):
    fig.savefig(DEST / filename, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def phase2_figure():
    rows = [read(path) for path in ("phase22-comparison.json", "phase23-chartqa-comparison.json",
                                  "phase23-textvqa-comparison.json")]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    labeled_bars(ax, ["ScienceQA\n选项准确率", "ChartQA\nRelaxed Accuracy", "TextVQA\nVQA 共识分"], [
        (label, [row[key].get("accuracy", row[key].get("score")) for row in rows])
        for label, key in (("基础模型", "baseline"), ("对应 LoRA", "lora"))
    ])
    ax.set_title("原验证集微调前后对比 · 每个任务 120 题", loc="left", pad=14)
    finish(fig, "phase2-performance.png")


def phase3_figure():
    methods = read("phase3-routing-benchmark.json")["methods"]
    keys = ("keyword", "semantic")
    fig, (ax, time_ax) = plt.subplots(1, 2, figsize=(10.8, 4.1), width_ratios=(1.65, 1))
    labeled_bars(ax, ["关键词", "语义匹配"], [
        (label, [methods[key][field] for key in keys])
        for label, field in (("整体准确率", "accuracy_with_fallbacks_as_errors"), ("回退率", "fallback_rate"))
    ])
    ax.set_title("任务路由性能 · 独立测试 120 题", loc="left")
    values = [methods[key]["mean_ms"] for key in keys]
    bars = time_ax.bar(["关键词", "语义匹配"], values, color=COLORS[:2], width=0.53, zorder=3)
    time_ax.bar_label(bars, labels=[f"{x:.2f}" for x in values], padding=5)
    time_ax.set_ylim(0, max(values) * 1.22)
    time_ax.set_ylabel("毫秒")
    time_ax.set_title("预热后的平均路由耗时", loc="left")
    time_ax.grid(axis="y", alpha=0.2, zorder=0)
    fig.subplots_adjust(wspace=0.32)
    finish(fig, "phase3-routing.png")


def external_figure(stats):
    fig, (ax, route_ax) = plt.subplots(1, 2, figsize=(12.4, 4.1), width_ratios=(1.55, 1))
    categories = [NAMES[key] for key in TASKS]
    labeled_bars(ax, categories, [
        (label, [stats[key]["scores"][mode]["accuracy"] for key in TASKS])
        for label, mode in (("基础模型", "base"), ("自动路由", "auto"), ("指定对应 LoRA", "task_adapter"))
    ], decimals=0)
    ax.set_title("外部图片图文问答正确率", loc="left")
    prior = [0] * len(TASKS)
    for k, (label, key) in enumerate((("路由正确", "routing_correct"), ("回退", "fallbacks"),
                                      ("误选 Adapter", "wrong_adapter"))):
        count = [stats[task][key] for task in TASKS]
        bars = route_ax.bar(categories, count, bottom=prior, color=COLORS[k], width=0.6)
        route_ax.bar_label(bars, labels=[str(n) if n else "" for n in count],
                           label_type="center", color="white", fontweight="bold")
        prior = [a + b for a, b in zip(prior, count)]
    route_ax.set_title("语义路由去向 · 按真实任务", loc="left")
    route_ax.set_ylabel("题数")
    route_ax.legend(("路由正确", "回退", "误选 Adapter"), loc="lower center",
                    bbox_to_anchor=(0.5, -0.28), ncols=3, frameon=False)
    fig.subplots_adjust(wspace=0.26)
    finish(fig, "external-results.png")


def write_report(manifest, external, incremental):
    stats = external["statistics"]
    licenses = Counter(case["license"] for case in manifest["cases"])
    predictions = {row["id"]: row for row in map(
        json.loads, (DEST / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    )}
    rows = [
        "# Phase 4 本地真实场景验证",
        "",
        "使用 Windows 本机 RTX 3050 Laptop GPU、Qwen3-VL-2B-Instruct NF4 与现有三个独立 LoRA。"
        "沿用 Phase 3 语义路由配置；评测开始前冻结图片清单、答案与评分规则。",
        "",
        "## 图片、许可与评分",
        "",
        f"收集 {len(manifest['cases'])} 张图，三类各 10 张，每张对应一题。"
        "ScienceQA 与 TextVQA 使用 Commons 公开许可素材，ChartQA 使用 OWID 公开渲染图。"
        "ScienceQA 由源图或机构说明核对，ChartQA 以公开 CSV 指定年份和国家核对，TextVQA 逐张转录清晰文字。",
        f"已扫描本地同类数据图片 {manifest['dedup']['scanned']} 张，SHA-256 与近似图像特征未命中现有素材。"
        "核对范围为本地实际持有的样本。",
        "",
        "许可分布为 " + "、".join(f"{key} {count} 张" for key, count in sorted(licenses.items())) + "。"
        "逐图作者、下载入口、原始图片网址、许可和答案证据见 [冻结清单](manifest.json)。"
        "保留 Commons 源文件或其标准尺寸栅格预览，各文件的再传播义务按清单许可执行。",
        "",
        "选项题接受字母或明确选项文本，年份和规定精度的读数按数字精确核对，短文本做大小写、标点和空白等规范化后精确匹配。"
        "三个推理条件使用同图同问。自动正确选中对应 LoRA 时，共用该次真实生成做指定 Adapter 对照。",
        "",
        "## 真实外部结果",
        "",
        "| 任务 | 核实题数 | 路由正确 | 回退 | 误选 | 基础模型 | 自动端到端 | 指定对应 LoRA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in (*TASKS, "all"):
        item = stats[key]
        total = item["verified_quantitative"]
        values = [f'{item["scores"][mode]["correct"]}/{total}' for mode in ("base", "auto", "task_adapter")]
        rows.append(f'| {NAMES.get(key, "合计")} | {total} | {item["routing_correct"]}/{total} | '
                    f'{item["fallbacks"]} | {item["wrong_adapter"]} | ' + " | ".join(values) + " |")
    totals = stats["all"]
    anomaly, notice, sign = (predictions[key] for key in ("c07", "t04", "t17"))
    rows += [
        "",
        f"平均语义路由 {totals['mean_route_ms']:.2f} ms，"
        f"自动推理阶段 {totals['scores']['auto']['mean_inference_s']:.2f} 秒，"
        f"自动后端总耗时 {totals['scores']['auto']['mean_total_s']:.2f} 秒。"
        f"整卡采样峰值 {external['gpu_device_peak_mib']} MiB，"
        f"PyTorch 峰值分配约 {external['torch_peak_allocated_mib']:.0f} MiB。",
        "",
        f"- 温度异常图 `{anomaly['id']}` 路由正确，但 ChartQA LoRA 回答 "
        f"`{anomaly['auto']['answer']}`，原始数据按一位小数为 `{anomaly['answers'][0]}`。",
        f"- 禁烟标识 `{notice['id']}` 触发回退，基础模型写出完整的 "
        f"`{notice['auto']['answer']}`，指定 TextVQA LoRA 只返回 `{notice['task_adapter']['answer']}`。",
        f"- 巴士站标识 `{sign['id']}` 的基础模型将 RED 与 ROUTE 列在解释和项目符号里，"
        f"未通过预设短文本匹配。自动选中的 TextVQA LoRA 返回 `{sign['auto']['answer']}`。",
        "",
        "[外部效果图](external-results.png) · [逐题预测](predictions.jsonl) · [量化汇总](external-summary.json)",
        "",
        "## 逐步注册 Adapter",
        "",
        "在同一进程中按 ScienceQA、ChartQA、TextVQA 顺序增加启用项。"
        "每一步通过相同注册函数解析配置，再真实加载并激活新增 Adapter。"
        "用固定的 Phase 3 演示划分样本重新推理旧任务，比较原始字符串与任务得分。"
        "这是一项共享冻结基座的模块化注册实验，结论限于这组固定样本。",
        "",
        "| 阶段 | 已注册任务 | 写入并读取配置 | 新 Adapter 加载 | Adapter 目录大小 | 整卡峰值 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for stage in incremental["stages"]:
        rows.append(f'| {stage["stage"]} | {", ".join(NAMES[t] for t in stage["registered"])} | '
                    f'{stage["registration_seconds"] * 1000:.2f} ms | {stage["new_adapter_gpu_load_seconds"]:.2f} 秒 | '
                    f'{stage["adapter_directory_bytes"] / 2**20:.1f} MiB | {stage["device_peak_mib"]} MiB |')
    table = ["| 前后阶段 | 旧任务 | 相同原始回答 | 注册前得分 | 注册后得分 |",
             "| --- | --- | ---: | ---: | ---: |"]
    for item in incremental["old_task_comparison"]:
        table.append(f'| {item["from_stage"]} → {item["to_stage"]} | {NAMES[item["task"]]} | '
                     f'{item["identical_outputs"]}/{item["n"]} | {item["before_score"]:.0%} | '
                     f'{item["after_score"]:.0%} |')
    (DEST / "incremental-table.md").write_text("# 增量注册前后旧任务对照\n\n"
                                               + "\n".join(table) + "\n", encoding="utf-8")
    rows += ["", *table, "", "三个 Adapter 配置和权重的 SHA-256 检查结果见 [增量记录](incremental.json)。",
             "", "## Gradio 演示", "",
             "选择“示例图片”填入外部图和原问题，点击“开始推理”运行默认语义路由。"
             "页面保留手动模式。展示案例从已评测的图片中选出，整体指标仍覆盖完整外部集。"]
    demo_path = DEST / "gradio-examples.json"
    if demo_path.is_file():
        demos = read("phase4/gradio-examples.json")["cases"]
        rows += ["", "| 示例 | 实际 Adapter | 实际回答 | 后端总耗时 |",
                 "| --- | --- | --- | ---: |"]
        for demo in demos:
            elapsed = re.search(r"总耗时 (.*)", demo["metrics"]).group(1)
            active = re.search(r"实际使用的 Adapter (.*)", demo["metrics"]).group(1)
            rows.append(f'| {demo["id"]} | {active} | {demo["answer"].strip()} | {elapsed} |')
        rows += ["", "首条请求计入全新的 Gradio 进程初始化语义编码器与 GPU 模型的耗时。"
                 "[页面实测记录](gradio-examples.json)"]
    rows += ["", "## 已有实验", "", "[微调前后对比图](phase2-performance.png) · "
             "[关键词与语义路由图](phase3-routing.png)", "",
             "本轮外部集每类只有 10 道经核实的题。图表中小字和颜色受 128 视觉 Token 上限影响。"
             "得分同时受路由和模型回答格式影响，逐题记录保留原始输出供复核。", ""]
    (DEST / "report.md").write_text("\n".join(rows), encoding="utf-8")


def main():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"):
        if family in installed:
            plt.rcParams["font.family"] = family
            break
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#243645", "text.color": "#182d3e",
                         "axes.unicode_minus": False})
    phase2_figure()
    phase3_figure()
    external = read("phase4/external-summary.json")
    external_figure(external["statistics"])
    write_report(read("phase4/manifest.json"), external, read("phase4/incremental.json"))


if __name__ == "__main__":
    main()
