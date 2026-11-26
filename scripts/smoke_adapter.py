import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftModel, get_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file

from scripts.qlora_smoke import science_question
from src.inference import ImageQA, load_nf4
from src.settings import CONFIG, DATA_DIR, RESULTS_DIR, ROOT

SETTINGS = CONFIG["qlora_smoke"]


def read_rows(file):
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def main():
    default = ROOT / SETTINGS["adapter_root"] / SETTINGS["run_name"]
    parser = argparse.ArgumentParser(description="重新加载测试 Adapter，用 ScienceQA 验证图像问答")
    parser.add_argument("--adapter", type=Path, default=default)
    args = parser.parse_args()
    adapter = args.adapter.resolve()
    saved = load_file(adapter / "adapter_model.safetensors", device="cpu")
    started = perf_counter()
    processor, base = load_nf4()
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False, local_files_only=True).eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    restored = get_peft_model_state_dict(model)
    if set(restored) != set(saved) or not all(
        torch.equal(value.detach().cpu(), saved[name]) for name, value in restored.items()
    ):
        raise RuntimeError("重新加载的 Adapter 张量与磁盘文件不一致。")
    if model.active_adapters != ["default"] or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Adapter 推理模式未正确启用。")

    directory = DATA_DIR / "scienceqa"
    train_report = json.loads(
        (RESULTS_DIR / f"{adapter.name}-train.json").read_text(encoding="utf-8")
    )
    training_images = {
        hashlib.sha256((ROOT / row["image"]).read_bytes()).digest()
        for row in train_report["samples"]
    }
    for row in read_rows(directory / "validation.jsonl"):
        image_path = directory / row["image"]
        if hashlib.sha256(image_path.read_bytes()).digest() not in training_images:
            break
    else:
        raise RuntimeError("缺少与训练图片不同的验证样本。")

    engine = ImageQA()
    engine.model, engine.processor = model, processor
    engine.adapter_names[adapter] = "default"
    question = science_question(row)
    with Image.open(image_path) as image:
        result = engine.answer(image, question, adapter_path=adapter)
    if not result["answer"]:
        raise RuntimeError("Adapter 推理未返回有效文字。")
    report = {
        **result, "status": "passed", "model_load_seconds": load_seconds, "adapter": str(adapter),
        "active_adapters": model.active_adapters, "verified_tensors": len(saved),
        "image": image_path.relative_to(ROOT).as_posix(), "split": row["split"],
        "question": question, "reference_answers": row["answers"],
    }
    path = RESULTS_DIR / f"{adapter.name}-reload.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
