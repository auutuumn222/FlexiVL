import argparse
import shutil
import sys

from src.dataset_sources import TEXTVQA, fetch, session
from src.settings import CONFIG, DATA_DIR

def download_textvqa(directory):
    files = [
        f"data/TextVQA_0.5.1_{split}.json" for split in ("train", "val", "test")
    ] + ["images/train_val_images.zip", "images/test_images.zip"]
    with session() as client:
        for name in files:
            dest = directory / name
            if dest.is_file():
                print(f"已存在，跳过 {dest}", flush=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_suffix(dest.suffix + ".part")
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with fetch(client, f"{TEXTVQA}/{name}", stream=True, headers=headers) as response:
                if offset and response.status_code != 206:
                    raise OSError(f"{name} 不支持续传，已保留 {partial}")
                length = int(response.headers.get("Content-Length", "0"))
                if length > shutil.disk_usage(dest.parent).free:
                    raise OSError(f"{name} 仍需 {length:,} 字节，本地可用空间不足")
                print(f"{name}：本次预计下载 {length:,} 字节", flush=True)
                with partial.open("ab") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
                if length and partial.stat().st_size != offset + length:
                    raise OSError(f"{name} 下载不完整，已保留 {partial}")
            partial.replace(dest)


def main():
    tasks = CONFIG["datasets"]
    parser = argparse.ArgumentParser(description="下载训练阶段使用的公开完整数据文件")
    parser.add_argument("task", choices=tasks)
    parser.add_argument("--download", action="store_true", help="执行完整下载，包括可能很大的归档")
    args = parser.parse_args()
    directory = DATA_DIR / args.task / "full"
    if not args.download:
        print(f"完整数据集将写入 {directory}。加 --download 开始。")
        return 0
    try:
        if args.task == "scienceqa":
            from modelscope import dataset_snapshot_download

            dataset_snapshot_download(tasks[args.task]["modelscope"], revision="master",
                                      local_dir=str(directory), max_workers=2)
        elif args.task == "chartqa":
            from huggingface_hub import snapshot_download

            snapshot_download(tasks[args.task]["huggingface"], repo_type="dataset",
                              local_dir=directory, max_workers=2)
        else:
            download_textvqa(directory)
        print(f"完整下载结束：{directory}")
        return 0
    except Exception as exc:
        print(f"下载失败，已保留本地内容：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
