from src.inference import has_adapter_files
from src.settings import CONFIG, ROOT

KNOWN_PATHS = {
    "scienceqa": ROOT / CONFIG["scienceqa_training"]["adapter"],
    **{task: ROOT / CONFIG["open_vqa_training"][task]["adapter"]
       for task in ("chartqa", "textvqa")},
}


def adapter_registry(enabled_tasks=None):
    if enabled_tasks is None:
        enabled_tasks = CONFIG["adapter_registry"]["enabled_tasks"]
    return {task: KNOWN_PATHS[task] for task in enabled_tasks if has_adapter_files(KNOWN_PATHS[task])}
