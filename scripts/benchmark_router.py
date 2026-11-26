import argparse
import hashlib
import json
import random
import string
from dataclasses import asdict
from statistics import mean
from time import perf_counter

from PIL import Image

from src.routing import Router, SETTINGS, TASKS, normalized
from src.settings import CONFIG, RESULTS_DIR, ROOT

COUNTS = {"calibration": 12, "test": 40, "demo": 6}
AMBIGUOUS = {
    "calibration": ("Could you tell me what this is?", "这张图是什么内容？", "What is shown here?",
                    "说说你看到了什么。", "What is going on here?", "图里有什么？"),
    "test": ("What might be happening here?", "你看到了什么？", "What does this mean?",
             "能帮我看看这个吗？", "Can you describe the scene?", "这幅图是什么意思？"),
}


def result_path(tag, suffix="json"):
    return RESULTS_DIR / f"phase3-{tag}.{suffix}"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_rows(tag, rows):
    with result_path(tag, "jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_report(tag, report):
    result_path(tag).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def task_directory(task):
    if task == "scienceqa":
        return ROOT / CONFIG["scienceqa_training"]["directory"]
    return ROOT / CONFIG["open_vqa_training"][task]["directory"]


def question_for(task, row):
    question = row["question"]
    if task == "scienceqa":
        options = "\n".join(f"{letter}. {choice}" for letter, choice in
                            zip(string.ascii_uppercase, row["original"]["choices"]))
        question = f"{question}\n\nOptions:\n{options}"
    return question


def prepare():
    anchors = json.loads((ROOT / SETTINGS["examples"]).read_text(encoding="utf-8"))
    used_questions = {normalized(text) for bank in anchors.values() for text in bank}
    used_images = set()
    splits = {split: [] for split in COUNTS}
    for task in TASKS:
        directory = task_directory(task)
        rows = read_rows(directory / "validation-ready.jsonl")
        random.Random(SETTINGS["evaluation_seed"]).shuffle(rows)
        chosen = []
        for row in rows:
            image = directory / row["image"]
            question = question_for(task, row)
            question_key = normalized(question)
            if row["split"] not in ("validation", "val"):
                raise RuntimeError("路由样本必须来自独立验证划分。")
            digest = sha(image)
            if digest != row["image_sha256"]:
                raise RuntimeError(f"图片与验证清单不符：{image}")
            if digest in used_images or question_key in used_questions:
                continue
            used_images.add(digest)
            used_questions.add(question_key)
            chosen.append({
                "case_id": f"{task}:{row['case_id']}", "expected_task": task,
                "image": image.relative_to(ROOT).as_posix(), "image_sha256": digest,
                "question": question,
            })
            if len(chosen) == sum(COUNTS.values()):
                break
        if len(chosen) < sum(COUNTS.values()):
            raise RuntimeError(f"{task} 独立图片或问题不足：{len(chosen)}")
        offset = 0
        for split, count in COUNTS.items():
            splits[split].extend(chosen[offset:offset + count])
            offset += count
    for split, rows in splits.items():
        random.Random(SETTINGS["evaluation_seed"]).shuffle(rows)
        write_rows(f"{split}-cases", rows)
        if split in AMBIGUOUS:
            fallback = [
                {**row, "case_id": f"{split}:ambiguous:{index}", "question": question, "expected_task": None}
                for index, (row, question) in enumerate(zip(rows, AMBIGUOUS[split]))
            ]
            write_rows(f"{split}-ambiguous", fallback)
    save_report("split-summary", {
        "counts_per_task": COUNTS, "disjoint_images": True, "disjoint_questions": True,
        "prototype_sha256": sha(ROOT / SETTINGS["examples"]),
        "manifests": {split: sha(result_path(f"{split}-cases", "jsonl")) for split in splits},
    })


def predict(router, rows, method):
    results = []
    for row in rows:
        with Image.open(ROOT / row["image"]) as image:
            route = asdict(router.route(image, row["question"], method))
        if route["error"]:
            raise RuntimeError(route["error"])
        results.append({**row, **route})
    return results


def summary(rows):
    answered = [row for row in rows if row["task"] is not None]
    correct = sum(row["task"] == row["expected_task"] for row in answered)
    per_task = {}
    for task in TASKS:
        group = [row for row in rows if row["expected_task"] == task]
        per_task[task] = {"correct": sum(row["task"] == task for row in group),
                          "fallbacks": sum(row["task"] is None for row in group)}
    return {
        "total": len(rows), "correct": correct, "accuracy_with_fallbacks_as_errors": correct / len(rows),
        "fallbacks": len(rows) - len(answered), "fallback_rate": 1 - len(answered) / len(rows),
        "misroutes": len(answered) - correct,
        "accepted_accuracy": correct / len(answered) if answered else None,
        "mean_ms": mean(row["seconds"] for row in rows) * 1000, "per_task": per_task,
    }


def checked_cases(split):
    report = json.loads(result_path("split-summary").read_text(encoding="utf-8"))
    path = result_path(f"{split}-cases", "jsonl")
    if report["prototype_sha256"] != sha(ROOT / SETTINGS["examples"]) or report["manifests"][split] != sha(path):
        raise RuntimeError("路由原型或评测样本清单已变动。")
    return read_rows(path), read_rows(result_path(f"{split}-ambiguous", "jsonl"))


def calibrate():
    cases, ambiguous = checked_cases("calibration")
    router = Router({**SETTINGS, "min_similarity": -1.0, "min_margin": 0.0})
    rows = predict(router, cases + ambiguous, "semantic")
    candidates = []
    for similarity in [i / 100 for i in range(18, 61, 2)]:
        for margin in [i / 100 for i in range(2, 15)]:
            correct = wrong = fallback = rejected_ambiguous = 0
            for row in rows:
                top = max(row["scores"], key=row["scores"].get) if row["scores"] else None
                task = top if (top in TASKS and row["similarities"][top] >= similarity
                               and row["margin"] >= margin) else None
                expected = row["expected_task"]
                if expected is None:
                    rejected_ambiguous += task is None
                    wrong += task is not None
                elif task is None:
                    fallback += 1
                elif task == expected:
                    correct += 1
                else:
                    wrong += 1
            candidates.append({
                "min_similarity": similarity, "min_margin": margin, "correct": correct,
                "misroutes_including_ambiguous": wrong, "fallbacks": fallback,
                "rejected_ambiguous": rejected_ambiguous,
            })
    best = max(candidates, key=lambda x: (
        x["correct"] - 3 * x["misroutes_including_ambiguous"],
        -x["misroutes_including_ambiguous"], x["min_margin"], x["min_similarity"],
    ))
    write_rows("calibration-semantic-scores", rows)
    save_report("calibration", {
        "recommendation": best, "semantic_raw": summary(rows[:len(cases)]),
        "keyword": summary(predict(router, cases, "keyword")),
        "calibration_manifest_sha256": sha(result_path("calibration-cases", "jsonl")),
    })


def test():
    cases, ambiguous = checked_cases("test")
    calibration = json.loads(result_path("calibration").read_text(encoding="utf-8"))
    if any(SETTINGS[key] != calibration["recommendation"][key] for key in ("min_margin", "min_similarity")):
        raise RuntimeError("请先固定仅由校准集选出的阈值。")
    router = Router()
    began = perf_counter()
    router.warm_semantics()
    cold_ms = (perf_counter() - began) * 1000
    report = {"settings": SETTINGS, "embedding_init_ms": cold_ms, "methods": {}}
    for method in ("keyword", "semantic"):
        rows = predict(router, cases, method)
        negative = predict(router, ambiguous, method)
        write_rows(f"test-{method}-predictions", rows + negative)
        report["methods"][method] = {
            **summary(rows), "ambiguous_total": len(negative),
            "ambiguous_fallbacks": sum(row["task"] is None for row in negative),
        }
    save_report("routing-benchmark", report)


def main():
    parser = argparse.ArgumentParser(description="独立评测路由准确率、回退和时延")
    parser.add_argument("stage", choices=("prepare", "calibrate", "test"))
    args = parser.parse_args()
    {"prepare": prepare, "calibrate": calibrate, "test": test}[args.stage]()


if __name__ == "__main__":
    main()
