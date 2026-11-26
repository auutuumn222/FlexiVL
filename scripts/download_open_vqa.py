import argparse
import json

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.prepare_samples import save_sample, save_split
from src.dataset_sources import RangeFile, hf_parquet, session
from src.settings import CONFIG, RESULTS_DIR, ROOT

FIELDS = {
    "chartqa": ["image", "query", "label", "human_or_machine"],
    "textvqa": ["image", "image_id", "question_id", "question", "answers", "set_name"],
}


def download(task, split, directory, count, shard=0):
    dataset = CONFIG["datasets"][task]
    repo = dataset.get("parquet_mirror", dataset["huggingface"])
    rows = []
    with session() as client:
        url, size, upstream_split = hf_parquet(client, repo, split, shard=shard)
        if upstream_split not in (("train",) if split == "train" else ("val", "validation")):
            raise RuntimeError(f"原始划分不符：{upstream_split}")
        manifest = directory / f"{upstream_split}.jsonl"
        if manifest.is_file():
            previous = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
            if len(previous) >= count and all(
                row["source_file"] == url and (directory / row["image"]).is_file()
                and (directory / row["image"]).stat().st_size == row["image_bytes"]
                for row in previous
            ):
                return previous, upstream_split, {"source": url, "cached": True, "http_range_bytes": 0}
        with RangeFile(client, url, size, budget=min(244 * 2**20, size - 1)) as remote:
            reader = pq.ParquetFile(remote)
            print(f"{task} {upstream_split}: {size:,} bytes | {reader.schema_arrow.names}", flush=True)
            row_index = -1
            batches = reader.iter_batches(batch_size=32, columns=FIELDS[task], use_threads=False)
            problem = None
            try:
                for batch in batches:
                    for row in batch.to_pylist():
                        row_index += 1
                        references = row["answers"] if task == "textvqa" else row["label"]
                        if not isinstance(references, list) or not all(
                            isinstance(ref, str) and ref.strip() for ref in references
                        ) or len(references) < (10 if task == "textvqa" else 1):
                            continue
                        image = (row["image"] or {}).get("bytes")
                        if not image:
                            continue
                        record = save_sample(directory, f"Hugging Face/{repo}", upstream_split,
                                             row_index, row, image, url)
                        if record:
                            rows.append(record)
                            if len(rows) % 100 == 0:
                                print(f"{task} {upstream_split}: {len(rows)} images", flush=True)
                        if len(rows) >= count:
                            break
                    if len(rows) >= count:
                        break
            except (OSError, pa.ArrowException) as exc:
                if not rows:
                    raise
                problem = f"{type(exc).__name__}: {exc}"
            info = {
                "source": url, "file_bytes": size, "http_range_bytes": remote.transferred,
                "shard_rows": reader.metadata.num_rows, "requested_count": count, "download_error": problem,
            }
    if not rows:
        raise RuntimeError(f"{task}/{split} 缺少符合字段要求的带图样本。")
    return rows, upstream_split, info


def main():
    parser = argparse.ArgumentParser(description="按需下载 ChartQA 或 TextVQA 图文划分")
    parser.add_argument("task", choices=FIELDS)
    parser.add_argument("split", choices=("train", "validation"))
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.count <= (1000 if args.split == "train" else 200):
        parser.error("每项训练最多 1000 条，验证最多 200 条。")
    directory = ROOT / CONFIG["open_vqa_training"][args.task]["directory"]
    if args.shard:
        if args.split != "train" or args.shard < 0:
            parser.error("额外分片仅用于 train。")
        directory = directory / f"shard-{args.shard}"
    directory.mkdir(parents=True, exist_ok=True)
    rows, original, info = download(args.task, args.split, directory, args.count, args.shard)
    info.update(save_split(directory, original, rows), original_split=original)
    tag = f"-shard-{args.shard}" if args.shard else ""
    (RESULTS_DIR / f"phase23-{args.task}-data-{args.split}{tag}.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
