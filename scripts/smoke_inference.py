import argparse
import json
import subprocess

from PIL import Image

from src.inference import ImageQA
from src.settings import CONFIG, DATA_DIR, RESULTS_DIR


def read_device_memory():
    try:
        result = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        return int(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description="用真实数据集图片验证 Qwen3-VL 推理")
    parser.add_argument("--task", choices=(*CONFIG["datasets"], "all"), default="all")
    args = parser.parse_args()
    tasks = CONFIG["datasets"] if args.task == "all" else [args.task]
    engine = ImageQA()
    baseline = read_device_memory()
    report = {"device_used_before_load_mib": baseline, "cases": []}
    succeeded = True
    for task in tasks:
        directory = DATA_DIR / task
        manifests = [directory / f"{split}.jsonl" for split in ("validation", "val", "test", "train")]
        manifest = next((path for path in manifests if path.is_file() and path.stat().st_size), None)
        if manifest is None:
            report["cases"].append({"task": task, "error": "缺少数据样本"})
            succeeded = False
            continue
        with manifest.open(encoding="utf-8") as stream:
            row = json.loads(next(stream))
        question = row["question"]
        if task == "scienceqa":
            hint = row["original"].get("hint")
            if hint:
                question = f"{question}\n{hint}"
            question += "\nOptions: " + " | ".join(row["original"]["choices"])
        case = {"task": task, "source": row["source"], "split": row["split"],
                "image": row["image"], "question": question, "reference_answers": row["answers"]}
        try:
            with Image.open(directory / row["image"]) as image:
                result = engine.answer(image, question)
            case.update(result)
            case["device_used_after_mib"] = read_device_memory()
            if not result["answer"]:
                case["error"] = "模型返回空文本"
                succeeded = False
        except Exception as exc:
            case["error"] = f"{type(exc).__name__}: {exc}"
            succeeded = False
        report["cases"].append(case)
        print(json.dumps(case, ensure_ascii=False), flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "inference-smoke.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
