import json
import random
import string
from collections import Counter

from transformers import AutoProcessor

from src.scienceqa import DIRECTORY, SETTINGS, TokenLimit, encode, format_question, image_digest
from src.scienceqa import read_rows, write_rows
from src.settings import MODEL_DIR, RESULTS_DIR


def pick(processor, split, count, used_images):
    rows = read_rows(DIRECTORY / f"{split}.jsonl")
    random.Random(SETTINGS["seed"]).shuffle(rows)
    selected, seen = [], set()
    skipped = Counter()
    for row in rows:
        original = row["original"]
        letter = string.ascii_uppercase[original["answer"]]
        if row["split"] != split or letter != row["answer_letter"]:
            raise RuntimeError("ScienceQA 划分或答案索引校验失败。")
        try:
            digest = image_digest(row)
            key = (digest, row["question"], tuple(original["choices"]))
            if digest in used_images or key in seen:
                skipped["duplicate"] += 1
                continue
            _, stats = encode(processor, row, supervised=True)
        except TokenLimit as exc:
            skipped[str(exc)] += 1
            continue
        except OSError:
            skipped["image_decode"] += 1
            continue
        seen.add(key)
        selected.append({
            **row, "case_id": f"{split}:{row['source_row']}",
            "image_sha256": digest, "prompt": format_question(row), "token_counts": stats,
        })
        if len(selected) == count:
            break
    return selected, {"downloaded": len(rows), "selected": len(selected), "skipped": dict(skipped)}


def main():
    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    train, train_stats = pick(processor, "train", SETTINGS["train_samples"], set())
    validation, val_stats = pick(
        processor, "validation", SETTINGS["validation_samples"],
        {row["image_sha256"] for row in train},
    )
    report = {"train": train_stats, "validation": val_stats, "limits": SETTINGS}
    (RESULTS_DIR / "phase22-prepare.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if len(train) < SETTINGS["train_samples"] or len(validation) < 100:
        raise RuntimeError("有效样本低于训练或验证目标，请检查 phase22-prepare.json。")
    write_rows(DIRECTORY / "train-ready.jsonl", train)
    write_rows(DIRECTORY / "validation-ready.jsonl", validation)


if __name__ == "__main__":
    main()
