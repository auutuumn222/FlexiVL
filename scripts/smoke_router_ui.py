import argparse
import re
import subprocess
from tempfile import TemporaryFile
from time import sleep

import requests
from gradio_client import Client, handle_file

from scripts.benchmark_router import read_rows, result_path, save_report, sha
from src.routing import LABELS
from src.settings import CONFIG, ROOT

MODE_NAMES = {
    "scienceqa": "ScienceQA LoRA", "chartqa": "ChartQA LoRA", "textvqa": "TextVQA LoRA",
    None: "基础模型",
}


def adapter_hashes():
    paths = {
        "scienceqa": CONFIG["scienceqa_training"]["adapter"],
        **{task: CONFIG["open_vqa_training"][task]["adapter"] for task in ("chartqa", "textvqa")},
    }
    return {task: sha(ROOT / path / "adapter_model.safetensors") for task, path in paths.items()}


def connect(url):
    for attempt in range(30):
        try:
            response = requests.get(f"{url}/config", timeout=3)
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 29:
                raise
            sleep(1)
    radios = {component["props"]["label"]: component["props"]
              for component in response.json()["components"] if component["type"] == "radio"}
    if radios["任务选择"]["value"] != "自动识别" or set(
        choice[1] for choice in radios["模型模式"]["choices"]
    ) != set(MODE_NAMES.values()):
        raise RuntimeError("默认自动识别或四种手动模式未加载。")
    return Client(url, verbose=False)


def run_cases(client):
    demos = {row["case_id"]: row for row in read_rows(result_path("demo-cases", "jsonl"))}
    records = []

    def call(name, case_id, task, method="语义匹配", question=None, manual=False):
        row = demos[case_id]
        question = row["question"] if question is None else question
        answer, metrics = client.predict(
            handle_file(ROOT / row["image"]), question,
            "手动选择" if manual else "自动识别", MODE_NAMES[None], method, api_name="/answer",
        )
        expected_adapter = f"实际使用的 Adapter {MODE_NAMES[task]}"
        expected_task = LABELS[task or "other"] if not manual else "通用问答"
        if not answer.strip() or expected_adapter not in metrics or f"识别任务 {expected_task}" not in metrics:
            raise RuntimeError(f"{name}: 推理与预期不符。{metrics}")
        if name == "ambiguity" and "使用基础模型" not in metrics:
            raise RuntimeError("模糊问题缺少回退依据。")
        record = {
            "name": name, "source_case": case_id, "expected_task": task,
            "image": row["image"], "question": question, "answer": answer, "metrics": metrics,
        }
        records.append(record)
        print(f"{name}: {MODE_NAMES[task]}", flush=True)

    call("science_auto", "scienceqa:validation:21", "scienceqa")
    chart = "chartqa:val:142"
    chart_question = "请读出柱状图里最短一根柱子对应的数值。"
    call("chart_auto_keyword", chart, "chartqa", method="关键词", question=chart_question)
    call("chart_manual_base", chart, None, question=chart_question, manual=True)
    call("chart_auto_again", chart, "chartqa", question=chart_question)
    call("text_auto", "textvqa:validation:0", "textvqa", question="请看机身上的字，这台相机是什么牌子？")
    call("ambiguity", "textvqa:validation:104", None, question="这张图是什么意思？")
    if records[1]["answer"] != records[3]["answer"]:
        raise RuntimeError("同题切回 ChartQA Adapter 后回答发生变化。")
    return records


def main():
    parser = argparse.ArgumentParser(description="用真实图片验证 Gradio 自动/手动切换")
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    args = parser.parse_args()
    before = adapter_hashes()
    client = connect(args.url)
    with TemporaryFile() as stream:
        process = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=stream, stderr=subprocess.DEVNULL,
        )
        try:
            records = run_cases(client)
        finally:
            process.terminate()
            process.wait(timeout=5)
        stream.seek(0)
        samples = [int(line) for line in stream.read().splitlines() if line.strip().isdigit()]
    peaks = [
        tuple(map(int, re.search(r"显存 (\d+) MiB.*? / (\d+) MiB", row["metrics"]).groups()))
        for row in records
    ]
    if before != adapter_hashes():
        raise RuntimeError("Adapter 权重校验值发生变化。")
    save_report("gradio-smoke", {
        "status": "passed", "address": args.url, "cases": records, "unchanged_adapter_sha256": before,
        "device_peak_mib": max(samples, default=None), "device_samples": len(samples),
        "torch_peak_allocated_mib": max(peak[0] for peak in peaks),
        "torch_peak_reserved_mib": max(peak[1] for peak in peaks),
    })


if __name__ == "__main__":
    main()
