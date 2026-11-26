import argparse
import json
import string

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.prepare_samples import save_sample, save_split
from src.dataset_sources import RangeFile, hf_parquet, session
from src.settings import CONFIG, RESULTS_DIR, ROOT

DIRECTORY = ROOT / CONFIG["scienceqa_training"]["directory"]
REPO = CONFIG["datasets"]["scienceqa"]["huggingface"]
FIELDS = ["image", "question", "hint", "choices", "answer", "subject", "topic", "grade"]


def download(split, count):
    manifest = DIRECTORY / f"{split}.jsonl"
    if manifest.exists():
        existing = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        if len(existing) >= count and all(
            (DIRECTORY / row["image"]).is_file()
            and (DIRECTORY / row["image"]).stat().st_size == row["image_bytes"]
            for row in existing
        ):
            return existing, {"cached": True, "http_range_bytes": 0}
    rows = []
    with session() as client:
        url, size, upstream_split = hf_parquet(client, REPO, split)
        if upstream_split != split:
            raise RuntimeError(f"分割不匹配：{upstream_split} != {split}")
        with RangeFile(client, url, size, budget=min(160 * 2**20, size - 1)) as remote:
            parquet = pq.ParquetFile(remote)
            print(f"{split}: {size:,} bytes, {parquet.metadata.num_rows} rows, "
                  f"{parquet.schema_arrow.names}", flush=True)
            index = -1
            batches = parquet.iter_batches(batch_size=32, columns=FIELDS, use_threads=False)
            try:
                for batch in batches:
                    for row in batch.to_pylist():
                        index += 1
                        options, answer = row["choices"], row["answer"]
                        if (type(answer) is not int or not 2 <= len(options or ()) <= 26
                                or not 0 <= answer < len(options)
                                or not all(isinstance(x, str) and x.strip() for x in options)):
                            continue
                        content = (row["image"] or {}).get("bytes")
                        if not content:
                            continue
                        record = save_sample(DIRECTORY, "Hugging Face/" + REPO,
                                             split, index, row, content, url)
                        if record:
                            record["answer_letter"] = string.ascii_uppercase[answer]
                            rows.append(record)
                            if len(rows) % 100 == 0:
                                print(f"{split}: {len(rows)} valid images", flush=True)
                        if len(rows) == count:
                            break
                    if len(rows) == count:
                        break
            except (OSError, pa.ArrowException) as exc:
                print(f"{split}: stopped at {len(rows)} rows: {exc}", flush=True)
            info = {"source": url, "file_bytes": size, "http_range_bytes": remote.transferred,
                    "upstream_rows": parquet.metadata.num_rows}
    if not rows:
        raise RuntimeError(f"{split} 没有可用图文样本。")
    return rows, info


def main():
    parser = argparse.ArgumentParser(description="按需下载带图 ScienceQA 原始划分")
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.count <= (1000 if args.split == "train" else 200):
        parser.error("train 最多 1000 条，validation 最多 200 条。")
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    rows, info = download(args.split, args.count)
    info.update(save_split(DIRECTORY, args.split, rows))
    (RESULTS_DIR / f"phase22-data-{args.split}.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
