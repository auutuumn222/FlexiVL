import hashlib
import json
import re
import string

from PIL import Image
from qwen_vl_utils import process_vision_info

from src.settings import CONFIG, ROOT

SETTINGS = CONFIG["scienceqa_training"]
DIRECTORY = ROOT / SETTINGS["directory"]
ADAPTER = ROOT / SETTINGS["adapter"]


class TokenLimit(ValueError):
    pass


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def image_digest(row):
    return hashlib.sha256((DIRECTORY / row["image"]).read_bytes()).hexdigest()


def format_question(row):
    choices = row["original"]["choices"]
    fields = [row["question"]]
    hint = row["original"]["hint"]
    if hint:
        fields.append("Context:\n" + hint)
    fields.append("Options:\n" + "\n".join(
        f"{letter}. {choice}" for letter, choice in zip(string.ascii_uppercase, choices)
    ))
    fields.append("Answer with the option letter only.")
    return "\n\n".join(fields)


def parse_letter(reply, choice_count, *, strict=False):
    normalized = reply.strip().replace("**", "")
    match = re.fullmatch(
        r"(?:answer\s*:\s*)?(?:\(([a-z])\)|([a-z])[.)]?)",
        normalized, re.IGNORECASE | re.ASCII,
    )
    if not match and not strict:
        match = re.match(
            r"(?:answer\s*:\s*)?(?:\(([a-z])\)|([a-z])[.):])(?:\s|$)",
            normalized, re.IGNORECASE | re.ASCII,
        )
    if match:
        letter = (match[1] or match[2]).upper()
        if letter in string.ascii_uppercase[:choice_count]:
            return letter
    return None


def encode(processor, row, *, supervised=False):
    return encode_answer(
        processor, DIRECTORY / row["image"], format_question(row),
        row["answer_letter"], SETTINGS, supervised=supervised,
    )


def prepare_image(processor, image_path, settings):
    patch = processor.image_processor.patch_size
    merge = processor.image_processor.merge_size
    pixels_per_token = (patch * merge) ** 2
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
    return {"type": "image", "image": rgb, "min_pixels": 4 * pixels_per_token,
            "max_pixels": settings["max_visual_tokens"] * pixels_per_token}


def encode_answer(processor, image_path, question, answer_text, settings, *, supervised=False):
    import torch

    patch = processor.image_processor.patch_size
    merge = processor.image_processor.merge_size
    messages = [{"role": "user", "content": [
        prepare_image(processor, image_path, settings),
        {"type": "text", "text": question},
    ]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(messages, image_patch_size=patch)
    batch = processor(text=[prompt], images=images, do_resize=False, return_tensors="pt")
    grid = batch.image_grid_thw[0]
    visual_tokens = int(grid.prod()) // (merge ** 2)
    prompt_tokens = batch.input_ids.shape[1]
    if visual_tokens > settings["max_visual_tokens"]:
        raise TokenLimit("visual")
    # Evaluation and training both reserve space for an intact answer.
    if prompt_tokens + settings["max_answer_tokens"] > settings["max_sequence_tokens"]:
        raise TokenLimit("sequence")
    answer_tokens = 0
    if supervised:
        complete = processor.apply_chat_template(
            messages + [{"role": "assistant", "content": [
                {"type": "text", "text": answer_text},
            ]}],
            tokenize=False,
        )
        if not complete.startswith(prompt):
            raise RuntimeError("Qwen 模板未保留完整用户消息前缀。")
        image_token = processor.image_token
        if complete.count(image_token) != 1:
            raise RuntimeError("预期恰好一张图片。")
        expanded = complete.replace(image_token, image_token * visual_tokens, 1)
        full_ids = processor.tokenizer.encode(expanded, add_special_tokens=False)
        if full_ids[:prompt_tokens] != batch.input_ids[0].tolist():
            raise RuntimeError("训练序列与评测 Prompt 的 Token 前缀不一致。")
        eos = processor.tokenizer.eos_token_id
        answer = full_ids[prompt_tokens:]
        if eos not in answer:
            raise RuntimeError("训练目标缺少结束符。")
        answer = answer[:answer.index(eos) + 1]
        if len(answer) > settings["max_answer_tokens"]:
            raise TokenLimit("answer")
        if len(answer) < 2 or processor.tokenizer.decode(answer[:-1]).strip() != answer_text:
            raise RuntimeError("监督 Token 与参考答案不一致。")
        answer_tokens = len(answer)
        batch["input_ids"] = torch.tensor([full_ids[:prompt_tokens] + answer])
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
        batch["labels"] = torch.tensor([[-100] * prompt_tokens + answer])
    stats = {
        "prompt_tokens": prompt_tokens, "sequence_tokens": batch.input_ids.shape[1],
        "visual_tokens": visual_tokens, "answer_tokens": answer_tokens,
        "image_width": int(grid[2]) * patch, "image_height": int(grid[1]) * patch,
    }
    return batch, stats
