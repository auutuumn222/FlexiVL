import argparse
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from src.dataset_sources import HF, TEXTVQA, RangeFile, fetch, hf_parquet, image_path, ms_files, ms_url
from src.dataset_sources import parquet_rows, read_small, session
from src.settings import CONFIG, DATA_DIR, RESULTS_DIR

TASKS = CONFIG["datasets"]
IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif"}


def save_sample(directory, source, split, row_index, row, image_bytes, source_file):
    question = row.get("question", row.get("query"))
    answer = row.get("answers", row.get("answer", row.get("label")))
    if isinstance(answer, int):
        choices = row.get("choices") or []
        answer = choices[answer] if 0 <= answer < len(choices) else None
    answers = [answer] if isinstance(answer, str) else answer
    if not isinstance(question, str) or not question.strip() or not isinstance(answers, list):
        return None
    answers = [value for value in answers if isinstance(value, str) and value.strip()]
    if not answers or not image_bytes:
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            suffix = IMAGE_FORMATS.get(image.format)
            image.verify()
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
            size = list(image.size)
    except (OSError, ValueError, SyntaxError):
        return None
    if suffix is None:
        return None
    image_file = Path(split) / "images" / f"{row_index:07d}{suffix}"
    target = directory / image_file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(image_bytes)
    original = dict(row)
    if isinstance(original["image"], dict):
        original["image"] = original["image"].get("path")
    return {
        "split": split, "source": source, "source_file": source_file, "source_row": row_index,
        "image": image_file.as_posix(), "image_bytes": len(image_bytes), "image_size": size,
        "question": question, "answers": answers, "original": original,
    }


def from_parquet(client, directory, source, split, url, size, count):
    rows = parquet_rows(client, url, size)
    samples = []
    try:
        for row_index, row in enumerate(rows):
            image = row.get("image")
            if isinstance(image, dict) and image.get("bytes"):
                item = save_sample(directory, source, split, row_index, row, image["bytes"], url)
                if item:
                    samples.append(item)
            if len(samples) >= count:
                break
    finally:
        rows.close()
    return samples


def from_textvqa(client, directory, repo, files, split, count):
    label = "train" if split == "train" else "val"
    path = f"textvqa_json/textvqa_{label}.jsonl"
    url = ms_url(repo, path)
    data = read_small(client, url, 8 * 2**20)
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    print(f"{url} | {len(data):,} bytes | {list(rows[0])}", flush=True)
    candidates = [(i, row, image_path(row["image"])) for i, row in enumerate(rows)]
    matching = [item for item in candidates if item[2] in files]
    if len(matching) < count:
        if split == "train":
            for page in range(2, 33):
                listing = ms_files(client, repo, page=page)
                files.update(listing)
                matching = [item for item in candidates if item[2] in files]
                if len(matching) >= count or not listing:
                    break
        else:
            matching.extend(item for item in candidates if item[2] not in files)

    def download(item):
        index, row, path = item
        local = directory / split / "images" / f"{index:07d}.jpg"
        if local.is_file():
            return index, row, local.read_bytes()
        try:
            with session() as image_client:
                return index, row, read_small(image_client, ms_url(repo, path), 8 * 2**20)
        except PermissionError:
            raise
        except OSError:
            return index, row, None

    samples = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch in batched(matching, 8):
            for index, row, content in pool.map(download, batch):
                item = save_sample(directory, "ModelScope/" + repo, split, index, row, content, url)
                if item:
                    samples.append(item)
                if len(samples) >= count:
                    return samples
    return samples


def from_textvqa_original(client, directory, repo, split, count):
    label = "val" if split == "validation" else split
    annotations = f"{TEXTVQA}/data/TextVQA_0.5.1_{label}.json"
    images = f"{TEXTVQA}/images/train_val_images.zip"
    with fetch(client, images, stream=True, headers={"Range": "bytes=0-0"}) as response:
        interval = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not interval.startswith("bytes 0-0/"):
            raise OSError("Meta 图片 ZIP 禁用范围读取，跳过完整归档")
        size = int(interval.rsplit("/", 1)[1])
    print(f"{images} | {size:,} bytes | HTTP Range", flush=True)
    with fetch(client, annotations, stream=True, headers={"Range": "bytes=0-0"}) as response:
        interval = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not interval.startswith("bytes 0-0/"):
            raise OSError("Meta 标注文件禁用范围读取")
        annotation_size = int(interval.rsplit("/", 1)[1])
    if annotation_size > 40 * 2**20:
        raise OSError(f"原始标注 {annotation_size:,} 字节，超过采样上限")
    with RangeFile(client, annotations, annotation_size) as remote:
        rows = json.loads(remote.read())["data"]
    samples = []
    source = "Hugging Face/" + repo + " (Meta 原始文件)"
    with io.BufferedReader(RangeFile(client, images, size)) as remote, ZipFile(remote) as archive:
        files = {Path(name).name: name for name in archive.namelist() if name.endswith(".jpg")}
        for i, row in enumerate(rows):
            name = files.get(f"{row['image_id']}.jpg")
            if not name:
                continue
            row = {**row, "image": name}
            item = save_sample(directory, source, split, i, row, archive.read(name), annotations)
            if item:
                samples.append(item)
            if len(samples) >= count:
                break
    return samples


def save_split(directory, split, rows):
    path = directory / f"{split}.jsonl"
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)
    return {"count": len(rows), "image_bytes": sum(row["image_bytes"] for row in rows),
            "manifest_bytes": path.stat().st_size, "sources": sorted({row["source"] for row in rows}),
            "source_files": sorted({row["source_file"] for row in rows if "source_file" in row})}


def existing_rows(directory, split, count):
    for name in (split, "val") if split == "validation" else (split,):
        manifest = directory / f"{name}.jsonl"
        if not manifest.is_file():
            continue
        with manifest.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if len(rows) == count and all(
            (directory / row["image"]).is_file()
            and (directory / row["image"]).stat().st_size == row["image_bytes"]
            for row in rows
        ):
            return name, rows
    return split, []


def prepare(task, count):
    repo = TASKS[task]["modelscope"]
    hf_repo = TASKS[task]["huggingface"]
    directory = DATA_DIR / task
    directory.mkdir(parents=True, exist_ok=True)
    report = {"splits": {}, "attempts": []}
    targets = {"train": count * 3 // 4, "validation": count - count * 3 // 4}
    with session() as client:
        try:
            files = ms_files(client, repo)
            report["modelscope_listed_files_bytes"] = {
                path: size for path, size in files.items() if not path.startswith("train_images/")
            }
        except Exception as exc:
            files = {}
            report["attempts"].append(f"ModelScope {repo} 目录：{exc}")
        if task == "chartqa" and not any("train-" in path for path in files):
            # Keep the public test split if the alternate host is inaccessible.
            targets["test"] = 12
        for split, target in targets.items():
            if split == "test" and not report["splits"]:
                target = count
            if task == "textvqa" and split == "validation" and "train" not in report["splits"]:
                target = count
            original_split, rows = existing_rows(directory, split, target)
            if rows:
                report["splits"][original_split] = save_split(directory, original_split, rows)
                print(f"{task} | {original_split} | {len(rows)} cached samples", flush=True)
                continue
            try:
                if task == "textvqa":
                    rows = from_textvqa(client, directory, repo, files, split, target)
                else:
                    path = next((p for p in files if p.startswith(f"data/{split}-")), None)
                    if path is None:
                        raise RuntimeError("仓库缺少原始 split")
                    rows = from_parquet(client, directory, "ModelScope/" + repo, split,
                                        ms_url(repo, path), files[path], target)
                if len(rows) < target:
                    raise RuntimeError(f"只找到 {len(rows)} 条可用样本，目标 {target}")
            except Exception as exc:
                report["attempts"].append(f"ModelScope {repo} {split}：{exc}")
                try:
                    original_split = split
                    if task == "textvqa":
                        fallback = from_textvqa_original(client, directory, hf_repo, split, target)
                    else:
                        url, size, original_split = hf_parquet(client, hf_repo, split)
                        fallback = from_parquet(client, directory, "Hugging Face/" + hf_repo,
                                                original_split, url, size, target)
                    if len(fallback) >= len(rows):
                        split, rows = original_split, fallback
                except Exception as fallback_error:
                    report["attempts"].append(f"{HF}/datasets/{hf_repo} {split}：{fallback_error}")
                    mirror = TASKS[task].get("parquet_mirror")
                    if mirror:
                        try:
                            url, size, original_split = hf_parquet(client, mirror, split)
                            fallback = from_parquet(client, directory, "Hugging Face/" + mirror,
                                                    original_split, url, size, target)
                            if len(fallback) >= len(rows):
                                split, rows = original_split, fallback
                        except Exception as mirror_error:
                            report["attempts"].append(f"{HF}/datasets/{mirror} {split}：{mirror_error}")
            if rows:
                report["splits"][split] = save_split(directory, split, rows)
            print(f"{task} | {split} | {len(rows)} usable samples", flush=True)
    report["count"] = sum(split["count"] for split in report["splits"].values())
    return report


def main():
    parser = argparse.ArgumentParser(description="采集真实公开图文样本，按原始 split 保存")
    parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
    parser.add_argument("--count", type=int, choices=range(50, 89), default=64, metavar="50..88")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = TASKS if args.task == "all" else [args.task]
    succeeded = True
    for task in tasks:
        report = prepare(task, args.count)
        (RESULTS_DIR / f"{task}-samples.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for reason in report["attempts"]:
            print(reason, file=sys.stderr)
        succeeded &= report["count"] >= 50 and {"train", "validation"}.issubset(
            {"validation" if split == "val" else split for split in report["splits"]}
        )
    return 0 if succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
