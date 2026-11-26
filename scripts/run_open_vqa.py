import argparse
import json
import random
from collections import Counter
from functools import partial
from statistics import mean
from time import perf_counter

import torch
from PIL import Image, ImageDraw, ImageOps
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

from scripts.evaluate_scienceqa import verify_checkpoint
from scripts.qlora_smoke import DeviceMemory
from scripts.train_scienceqa import save_adapter, train
from src.inference import attach_adapter, load_nf4
from src.open_vqa import METRICS, TASKS, clean_response, encode_case, file_sha, prompt_for
from src.open_vqa import task_score, task_settings, training_target
from src.scienceqa import TokenLimit, prepare_image, read_rows, write_rows
from src.settings import MODEL_DIR, MODEL_ID, RESULTS_DIR, ROOT


def result_path(task, name, suffix="json"):
    return RESULTS_DIR / f"phase23-{task}-{name}.{suffix}"


def save_report(task, stage, report):
    path = result_path(task, stage)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def read_report(task, stage):
    return json.loads(result_path(task, stage).read_text(encoding="utf-8"))


def manifest(settings, split):
    return ROOT / settings["directory"] / f"{split}-ready.jsonl"


def image_keys(task, row, digest):
    return {digest, row["original"]["image_id"]} if task == "textvqa" else {digest}


def training_rows(directory, shards):
    initial = read_rows(directory / "train.jsonl")
    if not shards:
        return initial, {"0": len(initial)}
    limit = 145
    rows = initial[:limit]
    counts = {"0": len(rows)}
    for shard in shards:
        path = directory / f"shard-{shard}"
        part = read_rows(path / "train.jsonl")[:limit]
        counts[str(shard)] = len(part)
        rows.extend({**row, "image": f"{path.name}/{row['image']}"} for row in part)
    return rows, counts


def prepare(settings, *, shards=(), keep_validation=False):
    task = settings["task"]
    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    directory = ROOT / settings["directory"]
    baseline = None
    frozen_keys = set()
    if keep_validation:
        prior = read_report(task, "protocol")
        baseline = read_report(task, "baseline")
        checksum = file_sha(manifest(settings, "validation"))
        if (prior["settings"] != settings or prior["data"]["validation"]["sha256"] != checksum
                or baseline["validation_sha256"] != checksum
                or baseline["protocol_sha256"] != file_sha(result_path(task, "protocol"))):
            raise RuntimeError("现有基线与固定的验证清单或推理设置不符。")
        for row in read_rows(manifest(settings, "validation")):
            frozen_keys.update(image_keys(task, row, row["image_sha256"]))
    selected_images = set()
    stats = {}
    raw_train, shard_counts = training_rows(directory, shards)
    for split in ("train", "validation"):
        if split == "validation" and keep_validation:
            stats[split] = prior["data"][split]
            continue
        upstream = split if split == "train" else settings["validation_split"]
        raw = raw_train if split == "train" else read_rows(directory / f"{upstream}.jsonl")
        random.Random(settings["seed"]).shuffle(raw)
        cap = settings[f"{split}_samples"]
        rows, seen = [], set()
        skipped = Counter()
        for row in raw:
            if row["split"] != upstream:
                raise RuntimeError(f"{task}: 上游划分不一致。")
            try:
                digest = file_sha(directory / row["image"])
                keys = image_keys(task, row, digest)
                question_image = (digest, row["question"].casefold())
                excluded = selected_images if split == "validation" else frozen_keys
                if keys.intersection(excluded) or question_image in seen:
                    skipped["duplicate"] += 1
                    continue
                case = {
                    **row, "case_id": f"{upstream}:{row['source_row']}", "image_sha256": digest,
                    "target": training_target(task, row["answers"]),
                    "prompt": prompt_for(task, row["question"]),
                }
                if task == "textvqa" and split == "train":
                    case["case_id"] = f"train:{row['original']['question_id']}"
                _, case["token_counts"] = encode_case(processor, case, settings, supervised=True)
            except TokenLimit as exc:
                skipped[str(exc)] += 1
                continue
            except (OSError, ValueError):
                skipped["image_or_resize"] += 1
                continue
            rows.append(case)
            seen.add(question_image)
            if split == "train":
                selected_images.update(keys)
            if len(rows) == cap:
                break
        stats[split] = {"downloaded": len(raw), "selected": len(rows), "skipped": dict(skipped),
                        "original_split": upstream,
                        "maximum_counts": {k: max((r["token_counts"][k] for r in rows), default=0)
                                           for k in ("sequence_tokens", "visual_tokens", "answer_tokens")}}
        if len(rows) < (settings["train_samples"] if split == "train" else 100):
            save_report(task, "prepare-failed", stats)
            raise RuntimeError(f"{task} {split} 可用样本不足：{len(rows)}")
        write_rows(manifest(settings, split), rows)
        stats[split]["sha256"] = file_sha(manifest(settings, split))
    save_report(task, "protocol", {
        "settings": settings, "data": stats, "metric": METRICS[task], "train_shard_counts": shard_counts,
    })
    if keep_validation:
        baseline.update(
            original_protocol_sha256=baseline["protocol_sha256"],
            protocol_sha256=file_sha(result_path(task, "protocol")),
            reused_frozen_predictions=True,
        )
        save_report(task, "baseline", baseline)


def get_protocol(task):
    protocol = read_report(task, "protocol")
    settings = protocol["settings"]
    if settings["task"] != task or any(
        file_sha(manifest(settings, split)) != protocol["data"][split]["sha256"]
        for split in ("train", "validation")
    ):
        raise RuntimeError("训练或验证清单与已准备的实验协议不符。")
    return settings


def inference(model, processor, row, settings):
    torch.cuda.synchronize()
    started = perf_counter()
    batch, stats = encode_case(processor, row, settings)
    with torch.inference_mode():
        batch = batch.to("cuda:0")
        generated = model.generate(
            **batch, do_sample=False, temperature=None, top_p=None, top_k=None,
            max_new_tokens=settings["max_new_tokens"],
        )
        reply_ids = generated[0, batch.input_ids.shape[1]:].tolist()
        reply = processor.decode(reply_ids, skip_special_tokens=True).strip()
    torch.cuda.synchronize()
    seconds = perf_counter() - started
    return {
        "case_id": row["case_id"], "image": row["image"], "question": row["question"],
        "references": row["answers"], "response": reply, "normalized_reply": clean_response(reply),
        "score": task_score(settings["task"], reply, row["answers"]),
        "seconds": seconds, "generated_tokens": len(reply_ids), **stats,
    }


def ocr_preview(processor, rows, settings):
    width, height = 342, 230
    sheet = Image.new("RGB", (width * 3, height * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        image_file = ROOT / settings["directory"] / row["image"]
        with Image.open(image_file) as image:
            original = image.convert("RGB")
        images = [original]
        for limit in (64, 128):
            spec = prepare_image(processor, image_file, {**settings, "max_visual_tokens": limit})
            views, _ = process_vision_info(
                [{"role": "user", "content": [spec]}],
                image_patch_size=processor.image_processor.patch_size,
            )
            images.append(views[0])
        for column, (label, image) in enumerate(zip(("original", "64 tokens", "128 tokens"), images)):
            x, y = column * width, index * height
            draw.text((x + 4, y + 4), f"{row['case_id']} {label} {image.width}x{image.height}", fill="black")
            thumb = ImageOps.contain(image, (width - 8, height - 26))
            sheet.paste(thumb, (x + 4, y + 24))
    sheet.save(result_path("textvqa", "ocr-previews", "png"))


def require_probe(settings):
    task = settings["task"]
    visual = settings["max_visual_tokens"]
    report = read_report(task, f"probe-{visual}")
    if report["status"] != "passed" or report["settings"] != settings:
        raise RuntimeError(f"{task}: 当前配置尚未完成训练与推理探测。")
    if task == "chartqa":
        for limit in (64, 128):
            read_report(task, f"probe-{limit}")


def run_training(task, settings, mode, probe_visual):
    probe = mode == "probe"
    destination = ROOT / settings["adapter"]
    protocol_checksum = file_sha(result_path(task, "protocol"))
    rows = read_rows(manifest(settings, "train"))
    if probe:
        settings = {**settings, "max_visual_tokens": probe_visual}
        rows = rows[:settings["probe_samples"]]
    else:
        require_probe(settings)
        baseline = read_report(task, "baseline")
        if baseline["protocol_sha256"] != protocol_checksum:
            raise RuntimeError("当前实验协议需要先跑冻结基础模型基线。")
        if destination.exists():
            raise RuntimeError(f"已有 Adapter，停止写入：{destination}")
    label = f"probe-{probe_visual}" if probe else "train"
    report = {
        "status": "failed", "settings": settings, "protocol_sha256": protocol_checksum,
        "base_model": MODEL_ID, "gpu": torch.cuda.get_device_name(), "epochs": 1,
        "samples": len(rows), "rank": 8, "alpha": 16, "batch_size": 1,
        "quantization": "NF4 double quantization, FP16 compute",
        "backward_calls": 0, "optimizer_steps": 0,
    }
    with DeviceMemory() as monitor, result_path(task, f"{label}-steps", "jsonl").open(
        "w", encoding="utf-8",
    ) as history:
        try:
            loaded = None
            if probe:
                report["stage"] = "probe_inference"
                processor, base = loaded = load_nf4()
                if task == "textvqa" and probe_visual == 128:
                    ocr_preview(processor, rows[:4], settings)
                    report["ocr_probe_64"] = [
                        inference(base, processor, row, {**settings, "max_visual_tokens": 64})
                        for row in rows
                    ]
                torch.cuda.reset_peak_memory_stats()
                offset = len(monitor.samples)
                report["inference_cases"] = [inference(base, processor, row, settings) for row in rows]
                report["inference_device_peak_mib"] = max(monitor.samples[offset:], default=None)
                report["inference_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                for row in rows:
                    _, row["token_counts"] = encode_case(processor, row, settings, supervised=True)
            model = train(rows, report, monitor, history, settings=settings,
                          encoder=partial(encode_case, settings=settings), loaded=loaded)
            if not probe:
                report["stage"] = "save_adapter"
                report["adapter_bytes"] = save_adapter(model, destination)
                report["adapter"] = str(destination)
            report.update(status="passed", stage="complete")
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            report["device_peak_mib"] = max(monitor.samples, default=None)
            report["device_initial_mib"] = monitor.samples[0] if monitor.samples else None
            save_report(task, label, report)


def evaluate(task, settings, mode):
    require_probe(settings)
    rows = read_rows(manifest(settings, "validation"))
    adapter = ROOT / settings["adapter"]
    with DeviceMemory() as monitor:
        started = perf_counter()
        processor, model = load_nf4()
        verified = None
        if mode == "lora":
            model = attach_adapter(model, adapter)
            verified = verify_checkpoint(model, adapter)
        model.requires_grad_(False)
        torch.cuda.synchronize()
        loading_seconds = perf_counter() - started
        inference(model, processor, rows[0], settings)
        torch.cuda.reset_peak_memory_stats()
        offset = len(monitor.samples)
        predictions = []
        for index, row in enumerate(rows, 1):
            predictions.append(inference(model, processor, row, settings))
            if index % 20 == 0 or index == len(rows):
                print(f"{task} {mode}: {index}/{len(rows)}", flush=True)
        report = {
            "status": "passed", "mode": mode, "metric": METRICS[task],
            "total": len(predictions), "score": mean(p["score"] for p in predictions),
            "nonempty_predictions": sum(bool(p["normalized_reply"]) for p in predictions),
            "hit_token_limit": sum(p["generated_tokens"] >= settings["max_new_tokens"] for p in predictions),
            "mean_seconds": mean(p["seconds"] for p in predictions),
            "model_load_seconds": loading_seconds,
            "device_peak_mib": max(monitor.samples[offset:], default=None),
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "protocol_sha256": file_sha(result_path(task, "protocol")),
            "validation_sha256": file_sha(manifest(settings, "validation")),
        }
        if verified is not None:
            report["adapter_bytes"] = (adapter / "adapter_model.safetensors").stat().st_size
            report["verified_adapter_tensors"] = verified
    write_rows(result_path(task, f"{mode}-predictions", "jsonl"), predictions)
    save_report(task, mode, report)


def compare(task):
    base, lora = [read_report(task, mode) for mode in ("baseline", "lora")]
    if any(base[key] != lora[key] for key in ("protocol_sha256", "validation_sha256", "metric", "total")):
        raise RuntimeError("两次评测的协议或验证集不一致。")
    originals, predictions = [
        read_rows(result_path(task, f"{mode}-predictions", "jsonl"))
        for mode in ("baseline", "lora")
    ]
    groups = {group: {"count": 0, "examples": []} for group in
              ("improved", "regressed", "unchanged_positive", "both_zero")}
    for before, after in zip(originals, predictions, strict=True):
        if any(before[key] != after[key] for key in ("case_id", "question", "image", "references")):
            raise RuntimeError("逐题评测未对齐。")
        old, new = before["score"], after["score"]
        group = "improved" if new > old else "regressed" if new < old else (
            "unchanged_positive" if new > 0 else "both_zero"
        )
        groups[group]["count"] += 1
        if len(groups[group]["examples"]) < 6:
            groups[group]["examples"].append({
                **{key: before[key] for key in ("case_id", "image", "question", "references")},
                "baseline_response": before["response"], "baseline_score": old,
                "lora_response": after["response"], "lora_score": new,
            })
    save_report(task, "comparison", {
        "task": task, "baseline": base, "lora": lora,
        "score_change_points": 100 * (lora["score"] - base["score"]), "cases": groups,
    })


def main():
    parser = argparse.ArgumentParser(description="本机开放式图文问答 QLoRA 实验")
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("stage", choices=("prepare", "probe", "baseline", "train", "lora", "compare"))
    parser.add_argument("--visual-tokens", type=int, choices=(64, 128), default=128)
    parser.add_argument("--train-shards", nargs="+", type=int, default=())
    parser.add_argument("--keep-validation", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(task_settings(args.task, args.visual_tokens), shards=args.train_shards,
                keep_validation=args.keep_validation)
    elif args.stage == "compare":
        compare(args.task)
    else:
        settings = get_protocol(args.task)
        if args.stage in ("probe", "train"):
            run_training(args.task, settings, args.stage, args.visual_tokens)
        else:
            evaluate(args.task, settings, args.stage)


if __name__ == "__main__":
    main()
