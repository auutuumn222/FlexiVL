import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image, ImageOps

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent
CASES = {
    "s01": ("植物细胞结构", False),
    "s02": ("水循环示意图", False),
    "s06": ("土星与行星环", False),
    "c01": ("全球预期寿命", False),
    "c02": ("全球儿童死亡率", False),
    "c07": ("温度异常读数", False),
    "t01": ("道路 STOP 标志", False),
    "t04": ("禁烟告示牌", False),
    "t17": ("公交站文字", False),
    "s04": ("日全食回退案例", True),
}


def export():
    manifest = json.loads((ROOT / "datasets/real_world/manifest.json").read_text(encoding="utf-8"))
    manifest_by_id = {row["id"]: row for row in manifest["cases"]}
    rows = (ROOT / "results/phase4/predictions.jsonl").read_text(encoding="utf-8").splitlines()
    predictions = {row["id"]: row for row in map(json.loads, rows)}
    images = SITE / "public/images/cases"
    images.mkdir(parents=True, exist_ok=True)
    exported = []
    for ident, (title, fallback_example) in CASES.items():
        entry, record = manifest_by_id[ident], predictions[ident]
        keys = ("task", "image", "question", "answers")
        if not entry["verified"] or any(entry[key] != record[key] for key in keys):
            raise ValueError(f"Case {ident} does not match the verified manifest.")
        source = ROOT / entry["image"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Image hash mismatch for {ident}.")
        destination = images / source.name
        transform = entry["transform"]
        if source.suffix.lower() in (".jpg", ".jpeg") and entry["bytes"] > 400_000:
            with Image.open(source) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                image.save(destination, quality=90, optimize=True)
            transform += "；网站预览保留构图并按比例压缩"
        else:
            shutil.copyfile(source, destination)
        route = record["route"]
        exported.append({
            "id": ident, "title": title, "task": entry["task"], "fallback_example": fallback_example,
            "image": f"images/cases/{source.name}", "question": entry["question"], "answers": entry["answers"],
            "options": entry.get("options"),
            "source": {
                "name": entry["source"], "title": entry["source_title"], "url": entry["source_page_url"],
                "credit": "LadyofHats" if ident == "s01" else entry["credit"],
                "license": entry["license"], "license_url": entry["license_url"],
                "transform": transform,
            },
            "route": {key: route[key] for key in ("task", "reason", "seconds", "scores", "similarities", "margin")},
            "fallback": record["fallback"],
            "predictions": {
                mode: {key: record[mode][key] for key in ("answer", "correct", "adapter", "seconds",
                                                         "peak_allocated_mib", "peak_reserved_mib")}
                for mode in ("base", "auto", "task_adapter")
            },
        })
    output = SITE / "src/data/cases.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(exported, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(ROOT / "docs/assets/flexivl-gradio.png", SITE / "public/images/flexivl-gradio.png")
    print(f"Exported {len(exported)} verified cases and the original Gradio screenshot.")


if __name__ == "__main__":
    export()
