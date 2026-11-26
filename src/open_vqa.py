import hashlib
import re
import unicodedata
from collections import Counter
from decimal import Decimal

from src.scienceqa import encode_answer
from src.settings import CONFIG, ROOT

TASKS = ("chartqa", "textvqa")
METRICS = {"chartqa": "relaxed_accuracy_5pct", "textvqa": "vqa_consensus_accuracy"}
ARTICLES = {"a", "an", "the"}
NUMBERS = dict(zip(
    "zero one two three four five six seven eight nine ten".split(), map(str, range(11)),
))


def task_settings(task, visual_tokens):
    config = CONFIG["open_vqa_training"]
    return {
        **{key: value for key, value in config.items() if not isinstance(value, dict)},
        **config[task], "task": task, "max_visual_tokens": visual_tokens,
        "validation_split": "val" if task == "chartqa" else "validation",
    }


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prompt_for(task, question):
    instruction = {
        "chartqa": "Give only the requested value or label. Keep the answer short.",
        "textvqa": "Give only the requested text or a short answer. Use the image.",
    }[task]
    return f"{question.strip()}\n\n{instruction}"


def clean_response(text):
    text = unicodedata.normalize("NFKC", text).strip()
    text = re.sub(r"^answer\s*:\s*", "", text, flags=re.IGNORECASE)
    return " ".join(text.strip(" *`\r\n").split())


def chart_decimal(text):
    text = text.replace("−", "-").strip()
    percent = text.endswith("%")
    if percent:
        text = text[:-1].strip()
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?", text):
        return None
    value = Decimal(text)
    return value / 100 if percent else value


def chart_score(response, references):
    candidate = clean_response(response)
    if not candidate:
        return 0.0
    pred = chart_decimal(candidate)
    for ref in references:
        target = clean_response(ref)
        gold = chart_decimal(target)
        if pred is not None and gold is not None:
            if abs(pred - gold) <= abs(gold) * Decimal("0.05"):
                return 1.0
        elif candidate.rstrip(".").casefold() == target.rstrip(".").casefold():
            return 1.0
    return 0.0


def normalize_ocr(text):
    text = clean_response(text).casefold().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    text = text.replace("'", "")
    text = re.sub(r"[^\w.]+|_", " ", text)
    return " ".join(NUMBERS.get(word, word) for word in text.split() if word not in ARTICLES)


def vqa_score(response, references):
    candidate = normalize_ocr(response)
    if not candidate:
        return 0.0
    matches = sum(candidate == normalize_ocr(ref) for ref in references)
    count = len(references)
    # Each human reference is held out once, then the scores against the others are averaged.
    return (
        matches * min(1, max(0, matches - 1) / 3)
        + (count - matches) * min(1, matches / 3)
    ) / count


def task_score(task, response, references):
    return {"chartqa": chart_score, "textvqa": vqa_score}[task](response, references)


def training_target(task, references):
    if task == "chartqa":
        return " ".join(references[0].split())
    keys = [normalize_ocr(ref) for ref in references]
    candidates = Counter(key for key in keys if key)
    best = candidates.most_common(1)[0][0] if candidates else keys[0]
    return " ".join(references[keys.index(best)].split())


def encode_case(processor, row, settings, *, supervised=False):
    return encode_answer(
        processor, ROOT / settings["directory"] / row["image"], row["prompt"],
        row["target"], settings, supervised=supervised,
    )
