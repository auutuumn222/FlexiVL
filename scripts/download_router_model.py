import json
import os

from src.settings import CONFIG, ROOT


def main():
    settings = CONFIG["routing"]
    directory = ROOT / settings["embedding_dir"]
    files = [settings["embedding_weight"], "config.json", "tokenizer.json",
             "tokenizer_config.json", "special_tokens_map.json"]
    weight = directory / settings["embedding_weight"]
    if not (all((directory / name).is_file() for name in files)
            and weight.stat().st_size == settings["embedding_weight_bytes"]):
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import snapshot_download

        snapshot_download(
            settings["embedding_repo"], revision=settings["embedding_revision"],
            local_dir=directory, allow_patterns=files + ["1_Pooling/config.json", "README.md"],
            max_workers=3,
        )
    if not all((directory / name).is_file() for name in files) or (
        weight.stat().st_size != settings["embedding_weight_bytes"]
    ):
        raise RuntimeError("路由 Embedding 文件不完整。")
    print(json.dumps({"repo": settings["embedding_repo"], "directory": str(directory),
                      "weight_bytes": weight.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()
