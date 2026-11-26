import argparse
import hashlib
import json
import re
import unicodedata
from dataclasses import asdict
from decimal import Decimal
from statistics import mean
from time import perf_counter

from scripts.collect_phase4 import DESTINATION, RESULTS, TASKS, save_json
from scripts.qlora_smoke import DeviceMemory
from src.adapter_registry import adapter_registry
from src.inference import ImageQA
from src.open_vqa import chart_decimal, task_score
from src.real_world import open_image
from src.routing import Router
from src.scienceqa import parse_letter, read_rows
from src.settings import CONFIG, RESULTS_DIR, ROOT


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights(registry):
    return {
        task: {name: sha(path / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
        for task, path in registry.items()
    }


def cleaned(reply):
    reply = unicodedata.normalize("NFKC", reply).strip().strip("*`")
    reply = re.sub(r"^(?:answer\s*[:：]|the (?:correct )?answer is\s*:?)\s*", "", reply, flags=re.I)
    return reply.strip(" \t\n*'`“”\"")


def literal(reply):
    return " ".join(re.sub(r"[^\w\s]+", " ", cleaned(reply).casefold()).split())


def external_score(case, reply):
    if not case["verified"] or not case["quantitative"]:
        return None
    text = cleaned(reply)
    if case["rubric"] == "option":
        predicted = parse_letter(text, len(case["options"]))
        if predicted is None:
            predicted = next((
                chr(ord("A") + i) for i, opt in enumerate(case["options"])
                if literal(text) == literal(opt)
            ), None)
        return predicted in case["answers"]
    if case["rubric"] == "exact_number":
        actual = chart_decimal(text)
        return actual is not None and any(actual == Decimal(answer) for answer in case["answers"])
    return bool(literal(text)) and any(literal(text) == literal(ref) for ref in case["answers"])


def summarize(predictions):
    result = {}
    for label in ("all", *TASKS):
        cases = [row for row in predictions if label == "all" or row["task"] == label]
        quantitative = [row for row in cases if row["quantitative"] and row["verified"]]
        total = len(quantitative)
        result[label] = {
            "images": len({row["image"] for row in cases}), "cases": len(cases),
            "verified_quantitative": total,
            "routing_correct": sum(row["route"]["task"] == row["task"] for row in quantitative),
            "fallbacks": sum(row["auto"]["adapter"] is None for row in quantitative),
            "wrong_adapter": sum(row["auto"]["adapter"] not in (None, row["task"]) for row in quantitative),
            "scores": {
                mode: {
                    "correct": sum(bool(row[mode]["correct"]) for row in quantitative),
                    "accuracy": (sum(bool(row[mode]["correct"]) for row in quantitative) / total
                                 if total else None),
                    "mean_inference_s": mean(row[mode]["seconds"] for row in cases),
                    "mean_total_s": mean(row[mode]["total_seconds"] for row in cases),
                }
                for mode in ("auto", "base", "task_adapter")
            },
            "mean_route_ms": mean(row["route"]["seconds"] for row in cases) * 1000,
        }
    return result


def external():
    path = DESTINATION / "manifest.json"
    manifest_sha = sha(path)
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    registry = adapter_registry()
    start_weights = weights(registry)
    if set(registry) != set(TASKS):
        raise RuntimeError("外部评测需要三个已注册 Adapter。")
    engine = ImageQA()
    router = Router()
    began = perf_counter()
    router.warm_semantics()
    initialization = perf_counter() - began
    results = []
    with DeviceMemory() as monitor, (RESULTS / "predictions.jsonl").open("w", encoding="utf-8") as log:
        engine.load()
        for adapter in registry.values():
            engine.activate_adapter(adapter)
        for index, case in enumerate(cases, start=1):
            image = open_image(ROOT / case["image"])
            if sha(ROOT / case["image"]) != case["sha256"]:
                raise RuntimeError(f"{case['id']} 图像在冻结后发生变化。")
            started = perf_counter()
            route = router.route(image, case["question"], "semantic")
            if route.error:
                raise RuntimeError(route.error)
            chosen_task = route.task if route.task in registry else None

            def inference(task, start):
                result = engine.answer(image, case["question"], adapter_path=registry.get(task))
                if result["adapter_active"] != (task is not None):
                    raise RuntimeError(f"{case['id']} Adapter 激活状态与请求不一致。")
                return {
                    **result, "adapter": task, "total_seconds": perf_counter() - start,
                    "correct": external_score(case, result["answer"]),
                }

            auto = inference(chosen_task, started)
            base = inference(None, perf_counter())
            reference = (
                {**auto, "total_seconds": auto["total_seconds"] - route.seconds, "reused_auto_inference": True}
                if chosen_task == case["task"] else
                {**inference(case["task"], perf_counter()), "reused_auto_inference": False}
            )
            row = {
                **{key: case[key] for key in ("id", "task", "image", "question", "answers",
                                             "verified", "quantitative", "rubric")},
                "route": asdict(route), "fallback": chosen_task is None,
                "auto": auto, "base": base, "task_adapter": reference,
            }
            results.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(f"{index}/{len(cases)} {case['id']} via {chosen_task or 'base'} "
                  f"auto={auto['correct']} base={base['correct']} task={reference['correct']}", flush=True)
    if start_weights != weights(registry) or manifest_sha != sha(path):
        raise RuntimeError("冻结清单或 Adapter 在评测期间改变。")
    save_json(RESULTS / "external-summary.json", {
        "manifest_sha256": manifest_sha, "unchanged_adapter_sha256": start_weights,
        "router_configuration": CONFIG["routing"], "embedding_init_seconds": initialization,
        "gpu_device_peak_mib": max(monitor.samples, default=None),
        "torch_peak_allocated_mib": max(row[mode]["peak_allocated_mib"]
                                        for row in results for mode in ("auto", "base", "task_adapter")),
        "statistics": summarize(results),
    })
    examples = []
    for task in TASKS:
        row = next((row for row in results if row["task"] == task and row["auto"]["adapter"] == task
                    and row["auto"]["correct"]), None)
        if row is None:
            row = next(row for row in results if row["task"] == task)
        prompt = row["question"].splitlines()[0].removesuffix(" Give a short answer.")
        examples.append({
            "id": row["id"], "image": row["image"], "question": row["question"],
            "task": task, "label": f"{task.upper()} · {prompt}",
        })
    save_json(RESULTS / "examples.json", examples)


def fixed_cases():
    demo = read_rows(RESULTS_DIR / "phase3-demo-cases.jsonl")
    chosen = {}
    for task in TASKS:
        directory = ROOT / (CONFIG["scienceqa_training"] if task == "scienceqa"
                            else CONFIG["open_vqa_training"][task])["directory"]
        labels = {row["case_id"]: row for row in read_rows(directory / "validation-ready.jsonl")}
        chosen[task] = [
            (case["image"], labels[case["case_id"].split(":", 1)[1]])
            for case in demo if case["expected_task"] == task
        ][:2]
    return chosen


def incremental():
    all_paths = adapter_registry()
    sums_before = weights(all_paths)
    cases = fixed_cases()
    engine = ImageQA()
    previous = {}
    stages, comparisons = [], []
    with DeviceMemory() as monitor:
        for index, added in enumerate(TASKS, start=1):
            active = TASKS[:index]
            start = perf_counter()
            registry_file = RESULTS / f"registry-stage-{index}.json"
            save_json(registry_file, {"enabled_tasks": list(active)})
            registry = adapter_registry(json.loads(registry_file.read_text(encoding="utf-8"))["enabled_tasks"])
            if tuple(registry) != active:
                raise RuntimeError(f"注册阶段 {index} 缺少 Adapter。")
            registration_seconds = perf_counter() - start
            offset = len(monitor.samples)
            engine.load()
            start = perf_counter()
            engine.activate_adapter(registry[added])
            import torch

            torch.cuda.synchronize()
            adapter_load_seconds = perf_counter() - start
            predictions = {}
            for task in active:
                group = []
                for image, row in cases[task]:
                    result = engine.answer(open_image(ROOT / image), row["prompt"], adapter_path=registry[task])
                    if task == "scienceqa":
                        score = float(parse_letter(result["answer"], len(row["original"]["choices"]))
                                      == row["answer_letter"])
                    else:
                        score = task_score(task, result["answer"], row["answers"])
                    group.append({"case_id": row["case_id"], "image": image, "prompt": row["prompt"],
                                  "answer": result["answer"], "score": score,
                                  "seconds": result["seconds"], "peak_allocated_mib": result["peak_allocated_mib"]})
                predictions[task] = group
                if task in previous:
                    old = previous[task]
                    if [row["case_id"] for row in old] != [row["case_id"] for row in group]:
                        raise RuntimeError("旧任务固定样本对齐失败。")
                    comparisons.append({
                        "from_stage": index - 1, "to_stage": index, "task": task, "n": len(group),
                        "identical_outputs": sum(a["answer"] == b["answer"] for a, b in zip(old, group)),
                        "before_score": mean(row["score"] for row in old),
                        "after_score": mean(row["score"] for row in group),
                    })
            stages.append({
                "stage": index, "registered": list(active), "registered_count": len(registry),
                "config_change": f"enabled_tasks 加入 {added}",
                "registration_seconds": registration_seconds, "new_adapter_gpu_load_seconds": adapter_load_seconds,
                "adapter_weights_bytes": sum((path / "adapter_model.safetensors").stat().st_size
                                             for path in registry.values()),
                "adapter_directory_bytes": sum(file.stat().st_size for path in registry.values()
                                               for file in path.rglob("*") if file.is_file()),
                "device_peak_mib": max(monitor.samples[offset:], default=None),
                "stage_weight_sha256": weights(registry), "predictions": predictions,
            })
            previous = predictions
            print(f"stage {index}: {', '.join(active)} active", flush=True)
    sums_after = weights(all_paths)
    output = {"unchanged_weights": sums_before == sums_after,
              "weight_sha256_before": sums_before, "weight_sha256_after": sums_after,
              "stages": stages, "old_task_comparison": comparisons}
    save_json(RESULTS / "incremental.json", output)
    if not output["unchanged_weights"] or not all(
        row["identical_outputs"] == row["n"] for row in comparisons
    ):
        raise RuntimeError("旧任务输出或 Adapter 文件发生变化，请检查增量记录。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4 外部图片评测和模块化增量验证")
    parser.add_argument("stage", choices=("external", "incremental"))
    args = parser.parse_args()
    {"external": external, "incremental": incremental}[args.stage]()
