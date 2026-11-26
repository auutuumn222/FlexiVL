import argparse
import csv
import hashlib
import html
import io
import json
import re
import shutil
import string
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from time import sleep
from urllib.parse import urlencode

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageOps

from src.real_world import open_image
from src.settings import DATA_DIR, RESULTS_DIR, ROOT

DESTINATION = DATA_DIR / "real_world"
RESULTS = RESULTS_DIR / "phase4"
CACHE = ROOT / ".cache/phase4-assets"
TASKS = ("scienceqa", "chartqa", "textvqa")
UA = "FlexiVL/1.0 (small educational evaluation; Wikimedia attribution)"
COUNTRY_NAMES = {"USA": ["United States", "USA", "US", "美国"],
                 "CHN": ["China", "中国"], "IND": ["India", "印度"], "HTI": ["Haiti", "海地"]}


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get(url, limit=20 * 2**20, **kwargs):
    for attempt in range(2):
        with requests.get(url, headers={"User-Agent": UA}, timeout=(10, 30), stream=True, **kwargs) as response:
            if response.status_code == 429 and attempt == 0:
                try:
                    wait = float(response.headers.get("Retry-After", "2"))
                except ValueError:
                    wait = 61
                if 0 <= wait <= 15:
                    sleep(wait + 1)
                    continue
            response.raise_for_status()
            buffer = bytearray()
            for chunk in response.iter_content(65536):
                buffer.extend(chunk)
                if len(buffer) > limit:
                    raise ValueError(f"公开资源超过下载上限：{url}")
            return bytes(buffer)
    raise RuntimeError(f"无法下载：{url}")


def plain(field):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", str(field or ""))).split())


def save_image(case_id, content):
    with Image.open(io.BytesIO(content)) as image:
        size = list(image.size)
        extension = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[image.format]
        image.verify()
    with Image.open(io.BytesIO(content)) as image:
        image.load()
    path = CACHE / (case_id + extension)
    path.write_bytes(content)
    return {"cached_path": path.relative_to(ROOT).as_posix(), "image_size": size,
            "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


def commons_index(specs, width):
    names = ["File:" + spec[1] for spec in specs]
    data = json.loads(get("https://commons.wikimedia.org/w/api.php", params={
        "action": "query", "titles": "|".join(names), "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime", "iiurlwidth": width,
        "redirects": "1", "format": "json",
    }))
    query = data["query"]
    aliases = {item["from"]: item["to"] for key in ("normalized", "redirects")
               for item in query.get(key, [])}
    by_title = {page["title"]: page for page in query["pages"].values()}
    return {name: by_title[aliases.get(name, name)] for name in names if aliases.get(name, name) in by_title}


def collect_commons(task, spec, index, use_thumbnails):
    case_id, name, question, *answer = spec
    page = index["File:" + name]
    info = page["imageinfo"][0]
    details = {key: plain(field.get("value")) for key, field in info["extmetadata"].items()}
    license_name = details.get("LicenseShortName", "")
    if not re.match(r"^(?:Public domain|CC0|FAL|CC BY(?:-SA)? [1-4](?:\.\d)?)$", license_name, re.I):
        raise ValueError(f"许可证缺失或超出允许范围：{license_name}")
    restrictions = details.get("Restrictions", "")
    if restrictions and restrictions.lower() not in ("none",):
        raise ValueError(f"源文件标有其他使用限制：{restrictions}")
    original_url = info["url"]
    download_url = info.get("thumburl") if (
        use_thumbnails or info.get("mime") == "image/svg+xml"
    ) else original_url
    if not download_url:
        raise ValueError("公开图像预览不可用。")
    record = {
        **save_image(case_id, get(download_url)), "id": case_id, "task": task, "question": question,
        "original_image_url": original_url, "download_url": download_url,
        "source_page_url": info["descriptionurl"], "source": "Wikimedia Commons",
        "source_title": page["title"], "credit": details.get("Artist", ""),
        "license": license_name, "license_url": details.get("LicenseUrl", "") or info["descriptionurl"],
        "source_description": details.get("ImageDescription", "")[:2200],
        "transform": "Wikimedia 官方栅格预览" if download_url != original_url else "源文件",
    }
    if task == "scienceqa":
        options, label, evidence = answer
        record.update(
            options=options, answers=[label], rubric="option",
            question=question + "\n\nOptions:\n" + "\n".join(
                f"{letter}. {option}" for letter, option in zip(string.ascii_uppercase, options)
            ) + "\nAnswer with the option letter only.",
            answer_evidence=evidence,
        )
    else:
        record.update(answers=answer, rubric="literal",
                      answer_evidence="源图中文字的视觉转录，来源页核对拍摄主题及许可。",
                      question=question + " Answer with the visible text only.")
    return record


def collect_chart(spec):
    ident, slug, codes, years, mode, question = spec
    page = f"https://ourworldindata.org/grapher/{slug}"
    params = {"tab": "chart", "country": "~".join(codes),
              "time": str(years[0]) if len(years) == 1 else f"{years[0]}..{years[-1]}"}
    query = urlencode(params, safe="~.")
    download = f"{page}.png?{query}"
    csv_url = f"{page}.csv?{query}"
    meta = json.loads(get(page + ".metadata.json", limit=2 * 2**20))
    reader = csv.DictReader(io.StringIO(get(csv_url, limit=5 * 2**20).decode("utf-8-sig")))
    value_fields = [name for name in reader.fieldnames if name not in ("Entity", "Code", "Year")]
    if len(value_fields) != 1:
        raise ValueError("图表包含多个指标，跳过。")
    column = value_fields[0]
    selected = [row for row in reader if row["Code"] in codes and int(row["Year"]) in years and row[column]]
    if len(selected) != len(codes) * len(years):
        raise ValueError("原始 CSV 缺少所需年份或国家。")
    ranked = sorted(selected, key=lambda row: Decimal(row[column]), reverse=not mode.startswith("min"))
    if len(ranked) < 2 or Decimal(ranked[0][column]) == Decimal(ranked[1][column]):
        raise ValueError("原始数据并列，题目没有唯一答案。")
    if mode.endswith("year"):
        answers, rubric = [ranked[0]["Year"]], "exact_number"
    elif mode == "value_china_tenth":
        value = next(Decimal(row[column]) for row in selected if row["Code"] == "CHN")
        answers, rubric = [format(value.quantize(Decimal("0.1")), "f")], "exact_number"
    else:
        answers, rubric = COUNTRY_NAMES[ranked[0]["Code"]], "literal"
    chart_meta = meta.get("chart", {})
    return {
        **save_image(ident, get(download)), "id": ident, "task": "chartqa",
        "question": question + " Give a short answer.", "answers": answers, "rubric": rubric,
        "original_image_url": download, "download_url": download, "source_page_url": f"{page}?{query}",
        "source": "Our World in Data", "source_title": chart_meta.get("title", slug),
        "license": "CC BY 4.0（OWID 制作的图表）",
        "license_url": "https://ourworldindata.org/faqs#how-is-your-work-copyrighted",
        "credit": chart_meta.get("citation", chart_meta.get("title", slug)),
        "data_url": csv_url, "metadata_url": page + ".metadata.json",
        "answer_evidence": {"indicator": column, "rows": selected, "selection": mode,
                            "source_metadata": meta.get("columns", {})},
        "transform": "OWID 发布的图表 PNG，按指定国家及年份导出",
    }


def preview(records, task):
    grid = Image.new("RGB", (4 * 280, ((len(records) + 3) // 4) * 225), "white")
    draw = ImageDraw.Draw(grid)
    for index, record in enumerate(records):
        x, y = index % 4 * 280, index // 4 * 225
        draw.text((x + 6, y + 6), record["id"], fill="black")
        image = ImageOps.contain(open_image(ROOT / record["cached_path"]), (270, 195))
        grid.paste(image, (x + 6, y + 21))
    grid.save(CACHE / f"{task}-preview.png")


def collect(update, use_thumbnails):
    CACHE.mkdir(parents=True, exist_ok=True)
    specs = json.loads((ROOT / "configs/phase4_sources.json").read_text(encoding="utf-8"))
    if update:
        records = [r for r in json.loads((CACHE / "candidates.json").read_text(encoding="utf-8"))
                   if r["id"] not in update]
        previous = json.loads((RESULTS / "source-audit.json").read_text(encoding="utf-8"))
        rejected = previous["rejected"]
        specs = {task: [spec for spec in rows if spec[0] in update] for task, rows in specs.items()}
    else:
        records, rejected = [], []

    def run(task, spec, registry=None):
        try:
            item = collect_chart(spec) if task == "chartqa" else collect_commons(
                task, spec, registry, use_thumbnails,
            )
            print(f"{spec[0]} {item['license']} {item['image_size']}", flush=True)
            return item, None
        except (requests.RequestException, ValueError, KeyError, IndexError, OSError, TypeError) as exc:
            print(f"{spec[0]} rejected {type(exc).__name__}: {exc}", flush=True)
            return None, {"id": spec[0], "source": spec[1], "reason": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=4) as pool:
        charts = [pool.submit(run, "chartqa", spec) for spec in specs["chartqa"]]
        commons = specs["scienceqa"] + specs["textvqa"]
        registry = commons_index(commons, 500 if use_thumbnails else 960) if commons else {}
        for task in ("scienceqa", "textvqa"):
            for spec in specs[task]:
                record, problem = run(task, spec, registry)
                (rejected if problem else records).append(problem or record)
                sleep(0.6)
        for job in charts:
            record, problem = job.result()
            (rejected if problem else records).append(problem or record)
    records.sort(key=lambda row: row["id"])
    save_json(CACHE / "candidates.json", records)
    save_json(RESULTS / "source-audit.json", {"retrieved": len(records), "rejected": rejected})
    for task in TASKS:
        images = [row for row in records if row["task"] == task]
        if images:
            preview(images, task)


def signature(path):
    image = open_image(path)
    mean = np.asarray(image.resize((1, 1)), dtype=np.int32)[0, 0]
    d = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    a = np.asarray(image.convert("L").resize((8, 8), Image.Resampling.LANCZOS))
    d_hash = int.from_bytes(np.packbits((d[:, 1:] > d[:, :-1]).ravel()).tobytes(), "big")
    a_hash = int.from_bytes(np.packbits((a > a.mean()).ravel()).tobytes(), "big")
    return a_hash, d_hash, mean


def finalize(ids):
    records = {row["id"]: row for row in json.loads((CACHE / "candidates.json").read_text(encoding="utf-8"))}
    selected = [records[ident] for ident in ids]
    if len(set(ids)) != len(ids) or any(sum(r["task"] == task for r in selected) != 10 for task in TASKS):
        raise ValueError("需要选定各 10 张已审核图片。")
    exact = set()
    references = []
    for row in selected:
        path = ROOT / row["cached_path"]
        if row["sha256"] in exact:
            raise ValueError("外部测试集中出现相同文件。")
        exact.add(row["sha256"])
        references.append((row, signature(path)))
    scanned = 0
    flagged = []
    for task in TASKS:
        for path in (DATA_DIR / task).rglob("*"):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp") or not path.is_file():
                continue
            try:
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                sa, sd, color = signature(path)
            except (OSError, ValueError):
                continue
            scanned += 1
            for row, (ra, rd, rgb) in references:
                score = (sa ^ ra).bit_count() + (sd ^ rd).bit_count()
                if digest == row["sha256"] or (score <= 4 and max(abs(color - rgb)) <= 18):
                    flagged.append({"case_id": row["id"], "local_file": path.relative_to(ROOT).as_posix(),
                                    "exact_sha256_match": digest == row["sha256"], "visual_distance": score})
    save_json(RESULTS / "dedup-audit.json", {"local_assets_scanned": scanned, "flagged": flagged})
    if flagged:
        raise RuntimeError("可能与现有数据重合，请检查 dedup-audit.json 后换图。")
    for row in selected:
        cache_file = ROOT / row.pop("cached_path")
        target = DESTINATION / row["task"] / cache_file.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache_file, target)
        row.update(image=target.relative_to(ROOT).as_posix(), verified=True, quantitative=True,
                   possible_duplicate=False, review="来源、授权和实际图像在冻结前核对")
    manifest = {"schema": 1, "input_preprocessing": "按 EXIF 正向显示，透明部分铺白后转 RGB",
                "cases": selected, "dedup": {"scanned": scanned, "flagged": 0}}
    save_json(DESTINATION / "manifest.json", manifest)
    save_json(RESULTS / "manifest.json", manifest)
    print(f"Frozen {len(selected)} reviewed images; {scanned} local references scanned.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="收集并冻结 Phase 4 外部公开图片")
    parser.add_argument("--finalize", nargs="+")
    parser.add_argument("--update", nargs="+")
    parser.add_argument("--thumbnails", action="store_true")
    args = parser.parse_args()
    if args.finalize:
        finalize(args.finalize)
    else:
        collect(args.update, args.thumbnails)


if __name__ == "__main__":
    main()
