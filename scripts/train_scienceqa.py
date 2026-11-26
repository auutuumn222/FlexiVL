import argparse
import hashlib
import json
import math
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from scripts.qlora_smoke import DeviceMemory, configure_lora
from src.inference import load_nf4
from src.scienceqa import ADAPTER, DIRECTORY, SETTINGS, encode, read_rows
from src.settings import MODEL_ID, RESULTS_DIR


def save_adapter(model, destination=ADAPTER):
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "adapter"
        model.save_pretrained(staging, safe_serialization=True)
        staging.rename(destination)
    return (destination / "adapter_model.safetensors").stat().st_size


def train(rows, report, monitor, history_file, *, settings=SETTINGS, encoder=encode, loaded=None):
    torch.manual_seed(settings["seed"])
    report["stage"] = "load"
    started = perf_counter()
    processor, base = loaded if loaded is not None else load_nf4()
    model, trainable = configure_lora(base, rank=8, report=report)
    torch.cuda.synchronize()
    report["model_and_lora_load_seconds"] = perf_counter() - started
    parameters = list(trainable.values())
    original = {name: p.detach().to("cpu", copy=True) for name, p in trainable.items()}
    optimizer = torch.optim.AdamW(parameters, lr=settings["learning_rate"],
                                   weight_decay=0, foreach=False)
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if optimizer_ids != {id(p) for p in parameters}:
        raise RuntimeError("优化器参数超出预期 LoRA 集合。")
    safety_limit = torch.cuda.get_device_properties(0).total_memory // 2**20 - 400
    report["device_stop_threshold_mib"] = safety_limit
    report["cache_releases"] = 0
    report["loss_scope"] = "shifted next-token cross-entropy over answer and EOS only"
    recent = len(monitor.samples)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    history = []
    try:
        for step, group in enumerate(batched(rows, settings["gradient_accumulation"]), 1):
            optimizer.zero_grad(set_to_none=True)
            if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 384 * 2**20:
                torch.cuda.empty_cache()
                report["cache_releases"] += 1
            losses = []
            step_started = perf_counter()
            for row in group:
                report.update(stage="forward", current_case=row["case_id"])
                batch, stats = encoder(processor, row, supervised=True)
                if stats != row["token_counts"] or stats["answer_tokens"] < 2:
                    raise RuntimeError(f"训练监督 Token 与准备记录不一致：{row['case_id']}")
                batch = batch.to("cuda:0")
                answer_tokens = stats["answer_tokens"]
                targets = batch.pop("labels")[:, -answer_tokens:]
                # Shift by one, as in the model's causal loss. Project only positions
                # that predict the answer and EOS to the full vocabulary.
                logits = model(**batch, use_cache=False, logits_to_keep=answer_tokens + 1).logits
                loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), targets[0])
                value = loss.detach().item()
                if loss.device.type != "cuda" or not math.isfinite(value):
                    raise RuntimeError(f"无效的 CUDA Loss：{row['case_id']}")
                losses.append(value)
                report["stage"] = "backward"
                (loss / len(group)).backward()
                report["backward_calls"] += 1
                del batch, targets, logits, loss
            report["stage"] = "optimizer_step"
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise RuntimeError("冻结的基础模型或视觉编码器出现梯度。")
            norm = torch.nn.utils.clip_grad_norm_(
                parameters, max_norm=1.0, error_if_nonfinite=True, foreach=False,
            ).item()
            if norm == 0:
                raise RuntimeError("LoRA 梯度为零。")
            optimizer.step()
            torch.cuda.synchronize()
            report["optimizer_steps"] += 1
            device_peak = max(monitor.samples[recent:], default=None)
            result = {
                "step": step, "epoch": 1, "samples": len(group), "loss": mean(losses),
                "learning_rate": optimizer.param_groups[0]["lr"], "gradient_norm_before_clip": norm,
                "seconds": perf_counter() - step_started,
                "elapsed_seconds": perf_counter() - started,
                "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "device_peak_since_start_mib": device_peak,
            }
            history_file.write(json.dumps(result) + "\n")
            history_file.flush()
            history.append(result)
            if step == 1 or step % 5 == 0:
                print(f"step {step} | loss {result['loss']:.5f} | "
                      f"{result['elapsed_seconds']:.1f}s | dedicated peak {device_peak} MiB", flush=True)
            if device_peak is not None and device_peak >= safety_limit:
                raise RuntimeError("专用显存达到安全停止阈值，请关闭其他 GPU 应用或降低 Token 上限。")
    finally:
        report.update(
            training_seconds=perf_counter() - started,
            torch_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            torch_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            training_device_peak_mib=max(monitor.samples[recent:], default=None),
        )
    changed = sum(not torch.equal(p.detach().cpu(), original[name]) for name, p in trainable.items())
    state = [int(s["step"].item()) for s in optimizer.state.values()]
    if (len(state) != len(parameters) or set(state) != {len(history)} or changed == 0):
        raise RuntimeError("未观察到与训练步数匹配的 AdamW 和 LoRA 权重更新。")
    report.update(
        changed_lora_tensors=changed, base_gradients_absent=True,
        mean_loss=mean(step["loss"] for step in history),
        first_10_step_mean_loss=mean(step["loss"] for step in history[:10]),
        last_10_step_mean_loss=mean(step["loss"] for step in history[-10:]),
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="本地 ScienceQA QLoRA 单轮训练")
    parser.add_argument("stage", choices=("pilot", "formal"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("当前 PyTorch 无法使用 CUDA。")
    if args.stage == "formal":
        if ADAPTER.exists():
            parser.error(f"正式 Adapter 已存在：{ADAPTER}")
        pilot = json.loads((RESULTS_DIR / "phase22-pilot-train.json").read_text(encoding="utf-8"))
        if pilot["status"] != "passed":
            parser.error("请先完成 100 条 pilot。")

    manifest = DIRECTORY / "validation-ready.jsonl"
    baseline = json.loads((RESULTS_DIR / "phase22-baseline.json").read_text(encoding="utf-8"))
    if baseline["validation_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        parser.error("当前独立验证集尚未完成基线评测。")
    train_file = DIRECTORY / "train-ready.jsonl"
    rows = read_rows(train_file)
    count = SETTINGS["pilot_samples"] if args.stage == "pilot" else SETTINGS["train_samples"]
    if len(rows) < count or any(row["split"] != "train" for row in rows):
        parser.error("有效 train 样本不足，或原始训练划分不正确。")
    rows = rows[:count]
    validation_hashes = {row["image_sha256"] for row in read_rows(manifest)}
    if validation_hashes.intersection(row["image_sha256"] for row in rows):
        parser.error("训练与验证集中出现相同图片。")
    report = {
        "status": "failed", "run": args.stage, "base_model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes")},
        "requested_samples": count, "batch_size": 1, "epochs": 1, "rank": 8, "alpha": 16,
        "quantization": "NF4 double quantization, FP16 compute",
        "gradient_accumulation": SETTINGS["gradient_accumulation"],
        "learning_rate": SETTINGS["learning_rate"], "max_visual_tokens": SETTINGS["max_visual_tokens"],
        "max_sequence_tokens": SETTINGS["max_sequence_tokens"],
        "max_answer_tokens": SETTINGS["max_answer_tokens"], "backward_calls": 0, "optimizer_steps": 0,
        "train_manifest_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
    }
    path = RESULTS_DIR / f"phase22-{args.stage}-train.json"
    history_path = RESULTS_DIR / f"phase22-{args.stage}-steps.jsonl"
    with DeviceMemory() as monitor, history_path.open("w", encoding="utf-8") as steps:
        try:
            model = train(rows, report, monitor, steps)
            if args.stage == "formal":
                report["stage"] = "save"
                report["adapter_bytes"] = save_adapter(model)
                report["adapter"] = str(ADAPTER)
            report.update(status="passed", stage="complete")
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            report["device_peak_mib"] = max(monitor.samples, default=None)
            report["device_initial_mib"] = monitor.samples[0] if monitor.samples else None
            report["device_samples"] = len(monitor.samples)
            if report["status"] == "passed":
                report.pop("current_case", None)
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Report: {path}", flush=True)


if __name__ == "__main__":
    main()
