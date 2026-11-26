import argparse
import hashlib
import json
import os
import sys

from src.settings import CONFIG, MODEL_DIR, MODEL_ID, ROOT, model_issues


def verify_weights():
    with (MODEL_DIR / "model.safetensors").open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != CONFIG["model"]["weight_sha256"]:
        raise RuntimeError(f"原始权重 SHA-256 不匹配，保留文件供检查：{actual}")
    return actual


def main():
    parser = argparse.ArgumentParser(description=f"下载并校验 {MODEL_ID} 官方原始权重")
    parser.add_argument("--source", choices=("modelscope", "huggingface"), default="modelscope")
    args = parser.parse_args()
    try:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if not model_issues():
            print(f"本地模型完整，跳过下载。SHA-256: {verify_weights()}")
            print(MODEL_DIR)
            return 0
        if args.source == "modelscope":
            os.environ.setdefault("MODELSCOPE_DOWNLOAD_PARALLELS", "16")
            os.environ.setdefault("MODELSCOPE_CACHE", str(ROOT / ".cache/modelscope"))
            from modelscope import snapshot_download

            snapshot_download(
                MODEL_ID, revision=CONFIG["model"]["revision"],
                local_dir=str(MODEL_DIR), max_workers=2,
            )
        else:
            from huggingface_hub import snapshot_download

            snapshot_download(MODEL_ID, local_dir=MODEL_DIR, max_workers=2)
        issues = model_issues()
        if issues:
            raise RuntimeError("本地模型校验失败：" + "、".join(issues))
        digest = verify_weights()
        report = {"model": MODEL_ID, "source": args.source, "sha256": digest,
                  "weight_bytes": CONFIG["model"]["weight_bytes"]}
        (MODEL_DIR / "download.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(f"模型已下载并校验：{MODEL_DIR}")
        return 0
    except Exception as exc:
        print(f"下载或校验失败，保留本地文件：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
