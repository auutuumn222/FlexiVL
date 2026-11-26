import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "configs/project.toml").open("rb") as stream:
    CONFIG = tomllib.load(stream)

MODEL_DIR = ROOT / CONFIG["paths"]["model"]
DATA_DIR = ROOT / CONFIG["paths"]["datasets"]
RESULTS_DIR = ROOT / CONFIG["paths"]["results"]
MODEL_ID = CONFIG["model"]["id"]
MODEL_FILES = (
    "config.json", "generation_config.json", "chat_template.json",
    "preprocessor_config.json", "video_preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
    "model.safetensors",
)


def model_issues():
    issues = [
        name for name in MODEL_FILES
        if not (MODEL_DIR / name).is_file() or (MODEL_DIR / name).stat().st_size == 0
    ]
    weights = MODEL_DIR / "model.safetensors"
    if weights.is_file() and weights.stat().st_size != CONFIG["model"]["weight_bytes"]:
        issues.append("model.safetensors 文件大小不匹配")
    for name in MODEL_FILES:
        if name.endswith(".json") and name not in issues:
            try:
                content = json.loads((MODEL_DIR / name).read_text(encoding="utf-8"))
                if name == "config.json" and content.get("model_type") != "qwen3_vl":
                    issues.append("config.json 模型类型不匹配")
            except (ValueError, OSError):
                issues.append(f"{name} 无法读取")
    return issues
