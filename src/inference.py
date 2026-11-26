from contextlib import nullcontext
from time import perf_counter

from src.settings import CONFIG, MODEL_DIR, model_issues


class InferenceError(RuntimeError):
    pass


def load_nf4():
    import torch
    from bitsandbytes.nn import Linear4bit
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise InferenceError("PyTorch 无法使用 CUDA。请运行 python -m scripts.check_environment。")
    issues = model_issues()
    if issues:
        raise InferenceError("模型文件缺失或损坏，请运行下载脚本：" + "、".join(issues))

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        use_safetensors=True,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.float16,
        attn_implementation="sdpa",
    ).eval()
    if not any(
        isinstance(module, Linear4bit) and module.weight.device.type == "cuda"
        for module in model.modules()
    ):
        raise InferenceError("模型未加载 CUDA 4-bit 线性层。")
    return processor, model


def has_adapter_files(path):
    return all((path / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors"))


def attach_adapter(model, path, *, adapter_name="default"):
    if not has_adapter_files(path):
        raise InferenceError(f"Adapter 文件不完整：{path}")
    from peft import PeftModel

    return PeftModel.from_pretrained(
        model, path, adapter_name=adapter_name, is_trainable=False, local_files_only=True,
    ).eval()


class ImageQA:
    def __init__(self):
        self.model = None
        self.adapter_names = {}

    def load(self):
        if self.model is not None:
            return
        self.processor, self.model = load_nf4()

    def activate_adapter(self, path):
        if path not in self.adapter_names:
            if not has_adapter_files(path):
                raise InferenceError(f"Adapter 文件不完整：{path}")
            name = f"task_{len(self.adapter_names)}"
            try:
                if self.adapter_names:
                    self.model.load_adapter(path, adapter_name=name, is_trainable=False,
                                            local_files_only=True)
                else:
                    self.model = attach_adapter(self.model, path, adapter_name=name)
            except Exception:
                self.model = None
                self.adapter_names.clear()
                raise
            self.adapter_names[path] = name
        name = self.adapter_names[path]
        self.model.set_adapter(name)
        self.model.requires_grad_(False).eval()
        if self.model.active_adapters != [name]:
            raise InferenceError(f"Adapter 激活失败：{path}")

    def answer(self, image, question, *, adapter_path=None):
        import torch

        if image is None or not question or not question.strip():
            raise InferenceError("请上传图片并输入问题。")
        limits = CONFIG["inference"]
        question = question.strip()
        if len(question) > limits["max_question_tokens"] * 16:
            raise InferenceError(f"请把问题缩短到 {limits['max_question_tokens']} 个文本 Token 内。")
        load_started = perf_counter()
        cold_start = self.model is None or (adapter_path is not None and adapter_path not in self.adapter_names)
        self.load()
        if adapter_path is not None:
            self.activate_adapter(adapter_path)
        torch.cuda.synchronize(0)
        load_seconds = perf_counter() - load_started if cold_start else None
        token_ids = self.processor.tokenizer.encode(question, add_special_tokens=False)
        if len(token_ids) > limits["max_question_tokens"]:
            raise InferenceError(f"请把问题缩短到 {limits['max_question_tokens']} 个文本 Token 内。")
        activation = self.model.disable_adapter() if self.adapter_names and adapter_path is None else nullcontext()
        with activation:
            try:
                result = self._generate(
                    image, question, limits["max_visual_tokens"], limits["max_new_tokens"]
                )
            except torch.cuda.OutOfMemoryError:
                result = None
            if result is None:
                torch.cuda.empty_cache()
                try:
                    result = self._generate(
                        image, question, limits["retry_visual_tokens"], limits["retry_new_tokens"]
                    )
                except torch.cuda.OutOfMemoryError as exc:
                    raise InferenceError("已降低图片和输出 Token 上限，CUDA 专用显存仍不足。") from exc
                result["oom_retry"] = True
        result["model_load_seconds"] = load_seconds
        result["adapter_active"] = adapter_path is not None
        return result

    def _generate(self, image, question, visual_limit, output_limit):
        import torch
        from qwen_vl_utils import process_vision_info

        torch.cuda.reset_peak_memory_stats(0)
        started = perf_counter()
        patch_size = 16
        pixels_per_token = (patch_size * 2) ** 2
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image.convert("RGB"),
                 "min_pixels": CONFIG["inference"]["min_visual_tokens"] * pixels_per_token,
                 "max_pixels": visual_limit * pixels_per_token},
                {"type": "text", "text": question},
            ],
        }]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, _ = process_vision_info(messages, image_patch_size=patch_size)
        inputs = self.processor(
            text=[text], images=images, do_resize=False, return_tensors="pt"
        )
        visual_tokens = int(inputs.image_grid_thw.prod().item() // 4)
        if visual_tokens > visual_limit:
            raise InferenceError("图片超过视觉 Token 上限，请裁剪后重试。")
        inputs = inputs.to("cuda:0")
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=output_limit, do_sample=False,
                temperature=None, top_p=None, top_k=None,
            )
        reply = generated[:, inputs.input_ids.shape[1]:].cpu()
        answer = self.processor.batch_decode(reply, skip_special_tokens=True)[0].strip()
        torch.cuda.synchronize(0)
        return {
            "answer": answer,
            "seconds": perf_counter() - started,
            "visual_tokens": visual_tokens,
            "generated_tokens": reply.shape[1],
            "peak_allocated_mib": torch.cuda.max_memory_allocated(0) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(0) / 2**20,
            "oom_retry": False,
        }
