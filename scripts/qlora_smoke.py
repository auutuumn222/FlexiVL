import argparse
import json
import re
import subprocess
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

import torch
from bitsandbytes.nn import Linear4bit
from peft import LoraConfig, TaskType, get_peft_model
from qwen_vl_utils import process_vision_info

from src.inference import load_nf4
from src.settings import CONFIG, DATA_DIR, MODEL_ID, RESULTS_DIR, ROOT

SETTINGS = CONFIG["qlora_smoke"]
TEXT_LAYERS = "model.language_model.layers."
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class DeviceMemory:
    """Sample device-wide NVIDIA memory independently of the PyTorch allocator."""

    def __init__(self):
        self.samples = []

    def __enter__(self):
        self.process = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            encoding="ascii", errors="replace",
        )
        self.thread = Thread(target=self.read, daemon=True)
        self.thread.start()
        return self

    def read(self):
        for line in self.process.stdout:
            value = line.strip()
            if value.isdecimal():
                self.samples.append(int(value))

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait(timeout=5)
        self.thread.join(timeout=5)
        self.process.stdout.close()


def science_question(row):
    parts = [row["question"]]
    hint = row["original"].get("hint")
    if hint:
        parts.append(hint)
    parts.append("Options: " + " | ".join(row["original"]["choices"]))
    return "\n".join(parts)


def prepare_sft(processor, args, report):
    directory = DATA_DIR / "scienceqa"
    rows = [json.loads(line) for line in (directory / "train.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()]
    examples, batches = [], []
    patch = processor.image_processor.patch_size
    merge = processor.image_processor.merge_size
    pixels_per_token = (patch * merge) ** 2
    for row in rows:
        if row["split"] != "train":
            raise RuntimeError("ScienceQA 训练清单包含非 train 样本。")
        image = directory / row["image"]
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image.relative_to(ROOT).as_posix()},
                {"type": "text", "text": science_question(row)},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": row["answers"][0]}]},
        ]
        full_text = processor.apply_chat_template(messages, tokenize=False)
        prompt_text = processor.apply_chat_template(
            messages[:1], tokenize=False, add_generation_prompt=True,
        )
        vision_messages = deepcopy(messages[:1])
        vision_messages[0]["content"][0].update(
            image=str(image), min_pixels=4 * pixels_per_token,
            max_pixels=args.max_visual_tokens * pixels_per_token,
        )
        images, _ = process_vision_info(vision_messages, image_patch_size=patch)
        combined = processor(
            text=[prompt_text, full_text], images=images * 2,
            do_resize=False, return_tensors="pt", padding=True,
        )
        start = int(combined.attention_mask[0].sum())
        full_count = int(combined.attention_mask[1].sum())
        token_ids = combined.input_ids[1][combined.attention_mask[1].bool()]
        prompt_ids = combined.input_ids[0][combined.attention_mask[0].bool()]
        if not torch.equal(prompt_ids, token_ids[:start]):
            raise RuntimeError("Qwen 聊天模板的输入和完整消息前缀不一致。")
        eos = (token_ids[start:] == processor.tokenizer.eos_token_id).nonzero()
        if not len(eos):
            raise RuntimeError("Assistant 目标缺少结束 Token。")
        end = start + int(eos[0].item()) + 1
        if end - start < 2:
            raise RuntimeError("Assistant 目标为空。")
        grid = combined.image_grid_thw[1:2]
        visual_count = int(grid.prod()) // (merge ** 2)
        if (full_count > args.max_sequence_tokens or
                end - start > SETTINGS["max_answer_tokens"] or
                visual_count > args.max_visual_tokens):
            continue
        labels = torch.full_like(token_ids, -100)
        labels[start:end] = token_ids[start:end]
        image_patches = int(grid.prod())
        batches.append({
            "input_ids": token_ids.unsqueeze(0), "attention_mask": torch.ones_like(token_ids[None, :]),
            "labels": labels.unsqueeze(0), "image_grid_thw": grid,
            "pixel_values": combined.pixel_values[-image_patches:],
        })
        examples.append({"messages": messages, "split": "train", "source": row["source"],
                         "source_row": row["source_row"], "image": messages[0]["content"][0]["image"]})
        report["samples"].append({
            "source_row": row["source_row"], "image": examples[-1]["image"],
            "sequence_tokens": full_count, "visual_tokens": visual_count,
            "assistant_tokens_with_eos": end - start,
            "image_width": int(grid[0, 2]) * patch, "image_height": int(grid[0, 1]) * patch,
        })
        if len(batches) == args.samples:
            break
    if len(batches) != args.samples:
        raise RuntimeError(f"只有 {len(batches)} 条 ScienceQA 样本符合当前 Token 上限。")
    sft_path = ROOT / SETTINGS["sft"]
    if args.run_name != SETTINGS["run_name"]:
        sft_path = sft_path.with_name(f"{args.run_name}-sft.jsonl")
    with sft_path.open("w", encoding="utf-8") as stream:
        for example in examples:
            stream.write(json.dumps(example, ensure_ascii=False) + "\n")
    report["sft"] = sft_path.relative_to(ROOT).as_posix()
    return batches


def configure_lora(base, rank, report):
    base.requires_grad_(False)
    target = [
        name for name, module in base.named_modules()
        if name.startswith(TEXT_LAYERS) and name.rsplit(".", 1)[-1] in PROJECTIONS
        and isinstance(module, Linear4bit) and module.weight.device.type == "cuda"
    ]
    if len(target) != base.config.text_config.num_hidden_layers * len(PROJECTIONS):
        raise RuntimeError("语言模型的 NF4 目标层没有全部匹配。")
    model = get_peft_model(
        base, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=rank * 2, lora_dropout=0.0,
            target_modules=target, bias="none",
        ),
    )
    model.train()
    base.model.visual.eval()
    base.model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    expected = {
        f"base_model.model.{name}.lora_{side}.default.weight"
        for name in target for side in ("A", "B")
    }
    if set(trainable) != expected or any(
        p.device.type != "cuda" or p.dtype != torch.float32 for p in trainable.values()
    ):
        raise RuntimeError("训练参数集合与预期的 CUDA FP32 语言 LoRA 参数不一致。")
    if base.model.visual.training or any(p.requires_grad for p in base.model.visual.parameters()):
        raise RuntimeError("视觉编码器未冻结。")
    if not base.model.language_model.is_gradient_checkpointing:
        raise RuntimeError("语言模型 gradient checkpointing 未启用。")
    report.update(target_modules=len(target), targets=list(PROJECTIONS),
                  trainable_tensors=len(trainable),
                  trainable_parameters=sum(p.numel() for p in trainable.values()),
                  vision_frozen=True, trainable_only_language_lora=True,
                  gradient_checkpointing=True)
    return model, trainable


def train(args, output, report, monitor):
    torch.manual_seed(SETTINGS["seed"])
    report["stage"] = "load_model"
    started = perf_counter()
    processor, base = load_nf4()
    torch.cuda.synchronize()
    report["model_load_seconds"] = perf_counter() - started
    report["stage"] = "prepare_sft"
    batches = prepare_sft(processor, args, report)
    report["stage"] = "configure_lora"
    model, trainable = configure_lora(base, args.rank, report)
    parameters = list(trainable.values())
    originals = {name: p.detach().to("cpu", copy=True) for name, p in trainable.items()}
    optimizer = torch.optim.AdamW(parameters, lr=SETTINGS["learning_rate"], weight_decay=0, foreach=False)
    opt_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if opt_ids != {id(p) for p in parameters}:
        raise RuntimeError("优化器参数与 LoRA 参数集合不一致。")
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    training_samples = len(monitor.samples)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for index, batch in enumerate(batches, 1):
        step_started = perf_counter()
        report["stage"] = f"forward_{index}"
        batch = {key: tensor.to("cuda:0") for key, tensor in batch.items()}
        loss = model(**batch, use_cache=False).loss
        value = loss.detach().item()
        if loss.device.type != "cuda" or not torch.isfinite(loss).item():
            raise RuntimeError(f"无效的 CUDA 训练 Loss：{value}")
        report["stage"] = f"backward_{index}"
        (loss / len(batches)).backward()
        torch.cuda.synchronize()
        report["backward_calls"] += 1
        seconds = perf_counter() - step_started
        report["micro_steps"].append({"index": index, "loss": value, "seconds": seconds})
        print(f"sample {index}/{len(batches)} | loss {value:.6f} | {seconds:.2f}s", flush=True)
        del loss, batch

    report["stage"] = "optimizer_step"
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("冻结的基础模型参数出现了梯度。")
    report["base_gradients_absent"] = True
    grad_norm = torch.nn.utils.clip_grad_norm_(
        parameters, max_norm=1.0, error_if_nonfinite=True, foreach=False,
    ).item()
    if grad_norm <= 0:
        raise RuntimeError("LoRA 梯度为零。")
    report["pre_clip_gradient_norm"] = grad_norm
    optimizer.step()
    torch.cuda.synchronize()
    report["optimizer_steps"] += 1
    report["training_seconds"] = perf_counter() - started
    report["training_sampled_device_peak_mib"] = max(monitor.samples[training_samples:], default=None)
    report["changed_lora_tensors"] = sum(
        not torch.equal(p.detach().cpu(), originals[name]) for name, p in trainable.items()
    )
    step_state = [int(state["step"].item()) for state in optimizer.state.values()]
    if report["changed_lora_tensors"] == 0 or len(step_state) != len(parameters) or set(step_state) != {1}:
        raise RuntimeError("未观察到预期的 LoRA 权重更新和 AdamW step=1。")
    report["mean_loss"] = sum(step["loss"] for step in report["micro_steps"]) / len(batches)
    report["stage"] = "save_adapter"
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "adapter"
        model.save_pretrained(staging, safe_serialization=True)
        staging.rename(output)
    report["adapter"] = str(output)


def main():
    parser = argparse.ArgumentParser(description="本机 ScienceQA QLoRA 单步训练验证")
    parser.add_argument("--samples", type=int, choices=range(4, 9), default=SETTINGS["samples"])
    parser.add_argument("--rank", type=int, choices=(2, 4, 8), default=SETTINGS["rank"])
    parser.add_argument("--max-visual-tokens", type=int, default=SETTINGS["max_visual_tokens"])
    parser.add_argument("--max-sequence-tokens", type=int, default=SETTINGS["max_sequence_tokens"])
    parser.add_argument("--run-name", default=SETTINGS["run_name"])
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_name):
        parser.error("run-name 需要使用字母、数字、下划线或连字符。")
    if args.max_visual_tokens < 4 or args.max_sequence_tokens <= args.max_visual_tokens:
        parser.error("视觉上限至少为 4，序列上限需要大于视觉上限。")
    output = ROOT / SETTINGS["adapter_root"] / args.run_name
    if output.exists():
        parser.error(f"输出已存在，请指定新的 --run-name：{output}")
    if not torch.cuda.is_available():
        parser.error("需要 CUDA PyTorch。")
    report = {
        "status": "failed", "settings": vars(args), "base_model": MODEL_ID,
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "quantization": "NF4 double quantization, FP16 compute", "batch_size": 1,
        "gradient_accumulation": args.samples, "max_answer_tokens": SETTINGS["max_answer_tokens"],
        "optimizer": "torch.optim.AdamW", "learning_rate": SETTINGS["learning_rate"],
        "backward_calls": 0, "optimizer_steps": 0, "micro_steps": [], "samples": [],
    }
    path = RESULTS_DIR / f"{args.run_name}-train.json"
    torch.cuda.reset_peak_memory_stats()
    with DeviceMemory() as monitor:
        try:
            train(args, output, report, monitor)
            report.update(status="passed", stage="complete")
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            report.update(
                torch_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                torch_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                device_peak_mib=max(monitor.samples, default=None),
                device_initial_mib=monitor.samples[0] if monitor.samples else None,
                device_samples=len(monitor.samples),
            )
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Report: {path}", flush=True)


if __name__ == "__main__":
    main()
