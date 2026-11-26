import argparse
import hashlib
import json
from statistics import mean
from time import perf_counter

import torch

from scripts.qlora_smoke import DeviceMemory
from src.inference import attach_adapter, load_nf4
from src.scienceqa import ADAPTER, DIRECTORY, SETTINGS, encode, parse_letter, read_rows, write_rows
from src.settings import RESULTS_DIR


def outcomes(reply, row):
    choice_count = len(row["original"]["choices"])
    expected = row["answer_letter"]
    predicted = parse_letter(reply, choice_count)
    strict = parse_letter(reply, choice_count, strict=True)
    return {"predicted": predicted, "correct": predicted == expected,
            "strict_predicted": strict, "strict_correct": strict == expected}


def save_evaluation(mode, predictions, report):
    total = len(predictions)
    valid = sum(p["predicted"] is not None for p in predictions)
    correct = sum(p["correct"] for p in predictions)
    report.update(
        total=total, valid_predictions=valid, correct=correct, accuracy=correct / total,
        unparsed_rate=1 - valid / total,
        standalone_option_predictions=sum(p["strict_predicted"] is not None for p in predictions),
        standalone_option_correct=sum(p["strict_correct"] for p in predictions),
        parser="standalone option or explicit leading option marker",
    )
    write_rows(RESULTS_DIR / f"phase22-{mode}-predictions.jsonl", predictions)
    (RESULTS_DIR / f"phase22-{mode}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


def inference(model, processor, row):
    torch.cuda.synchronize()
    started = perf_counter()
    inputs, stats = encode(processor, row)
    with torch.inference_mode():
        inputs = inputs.to("cuda:0")
        generated = model.generate(
            **inputs, do_sample=False, temperature=None, top_p=None, top_k=None,
            max_new_tokens=SETTINGS["max_new_tokens"],
        )
        reply = processor.decode(generated[0, inputs.input_ids.shape[1]:].tolist(),
                                 skip_special_tokens=True).strip()
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    return {
        "case_id": row["case_id"], "expected": row["answer_letter"],
        "response": reply, **outcomes(reply, row),
        "seconds": elapsed, "prompt_tokens": stats["prompt_tokens"],
        "visual_tokens": stats["visual_tokens"],
    }


def verify_checkpoint(model, directory=ADAPTER):
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(directory / "adapter_model.safetensors", device="cpu")
    restored = get_peft_model_state_dict(model)
    if (set(saved) != set(restored) or not all(
        torch.equal(value, restored[key].detach().cpu()) for key, value in saved.items()
    ) or model.active_adapters != ["default"]):
        raise RuntimeError("ScienceQA Adapter 未正确激活，或权重与磁盘文件不一致。")
    return len(saved)


def compare():
    baseline, adapted = [json.loads(
        (RESULTS_DIR / f"phase22-{mode}.json").read_text(encoding="utf-8")
    ) for mode in ("baseline", "lora")]
    if baseline["validation_sha256"] != adapted["validation_sha256"]:
        raise RuntimeError("两次评测使用了不同的验证清单。")
    base_rows, lora_rows = [
        read_rows(RESULTS_DIR / f"phase22-{mode}-predictions.jsonl")
        for mode in ("baseline", "lora")
    ]
    cases = read_rows(DIRECTORY / "validation-ready.jsonl")
    groups = {key: {"count": 0, "examples": []} for key in
              ("corrected", "regressed", "both_correct", "both_wrong")}
    for row, base, lora in zip(cases, base_rows, lora_rows, strict=True):
        if not (base["case_id"] == lora["case_id"] == row["case_id"] and
                base["expected"] == lora["expected"] == row["answer_letter"]):
            raise RuntimeError("两组预测的题目或答案未对齐。")
        group = {
            (False, True): "corrected", (True, False): "regressed",
            (True, True): "both_correct", (False, False): "both_wrong",
        }[base["correct"], lora["correct"]]
        entry = groups[group]
        entry["count"] += 1
        if len(entry["examples"]) < 6:
            entry["examples"].append({
                "case_id": row["case_id"], "image": row["image"], "question": row["question"],
                "choices": row["original"]["choices"], "expected": row["answer_letter"],
                "baseline": base["response"], "lora": lora["response"],
            })
    report = {"baseline": baseline, "lora": adapted, "case_groups": groups,
              "accuracy_change_points": 100 * (adapted["accuracy"] - baseline["accuracy"])}
    (RESULTS_DIR / "phase22-comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Accuracy: {baseline['accuracy']:.2%} -> {adapted['accuracy']:.2%} "
          f"({report['accuracy_change_points']:+.2f} pp)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="同一 ScienceQA 验证集上的基础模型与 LoRA 比较")
    parser.add_argument("mode", choices=("baseline", "lora", "compare", "rescore-baseline"))
    args = parser.parse_args()
    if args.mode == "compare":
        compare()
        return

    manifest = DIRECTORY / "validation-ready.jsonl"
    rows = read_rows(manifest)
    if len(rows) < 100 or any(row["split"] != "validation" for row in rows):
        raise RuntimeError("评测需要至少 100 条独立 validation 记录。")
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if args.mode == "rescore-baseline":
        report = json.loads((RESULTS_DIR / "phase22-baseline.json").read_text(encoding="utf-8"))
        if report["validation_sha256"] != manifest_sha:
            raise RuntimeError("保存的基线使用了不同的验证清单。")
        predictions = read_rows(RESULTS_DIR / "phase22-baseline-predictions.jsonl")
        for prediction, row in zip(predictions, rows, strict=True):
            if prediction["case_id"] != row["case_id"] or prediction["expected"] != row["answer_letter"]:
                raise RuntimeError("基线预测与验证清单未对齐。")
            prediction.update(outcomes(prediction["response"], row))
        save_evaluation("baseline", predictions, report)
        return
    with DeviceMemory() as monitor:
        started = perf_counter()
        processor, model = load_nf4()
        verified = None
        if args.mode == "lora":
            model = attach_adapter(model, ADAPTER)
            verified = verify_checkpoint(model)
        model.requires_grad_(False)
        torch.cuda.synchronize()
        loading_seconds = perf_counter() - started
        inference(model, processor, rows[0])
        torch.cuda.reset_peak_memory_stats()
        sample_start = len(monitor.samples)
        predictions = []
        for index, row in enumerate(rows, 1):
            predictions.append(inference(model, processor, row))
            if index % 20 == 0 or index == len(rows):
                print(f"{args.mode}: {index}/{len(rows)}", flush=True)
        report = {
            "mode": args.mode,
            "mean_seconds": mean(p["seconds"] for p in predictions),
            "model_load_seconds": loading_seconds,
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "device_peak_mib": max(monitor.samples[sample_start:], default=None),
            "validation_sha256": manifest_sha,
        }
        if verified is not None:
            report["verified_adapter_tensors"] = verified
            report["adapter_bytes"] = (ADAPTER / "adapter_model.safetensors").stat().st_size
    save_evaluation(args.mode, predictions, report)


if __name__ == "__main__":
    main()
