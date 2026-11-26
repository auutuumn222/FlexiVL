import json
import logging
from time import perf_counter

import gradio as gr

from src.adapter_registry import adapter_registry
from src.inference import ImageQA, InferenceError
from src.real_world import open_image
from src.routing import LABELS, Router
from src.settings import CONFIG, RESULTS_DIR, ROOT

engine = ImageQA()
router = Router()
AUTO = "自动识别"
MANUAL = "手动选择"
BASE_MODE = "基础模型"
METHODS = {"关键词": "keyword", "语义匹配": "semantic"}
TASK_MODES = {"scienceqa": "ScienceQA LoRA", "chartqa": "ChartQA LoRA", "textvqa": "TextVQA LoRA"}
ADAPTERS = {TASK_MODES[task]: path for task, path in adapter_registry().items()}
MODE_CHOICES = [BASE_MODE, *ADAPTERS]
EXAMPLE_FILE = RESULTS_DIR / "phase4/examples.json"
EXAMPLES = {
    example["id"]: example for example in json.loads(EXAMPLE_FILE.read_text(encoding="utf-8"))
    if (ROOT / example["image"]).is_file()
} if EXAMPLE_FILE.is_file() else {}


def load_example(example_id):
    if example_id is None:
        return gr.skip(), gr.skip()
    example = EXAMPLES.get(example_id)
    if example is None:
        raise gr.Error("该示例不可用。")
    return open_image(ROOT / example["image"]), example["question"]


def submit(image, question, selection=AUTO, mode=BASE_MODE, route_method="语义匹配"):
    started = perf_counter()
    try:
        if image is None or not question or not question.strip():
            raise InferenceError("请上传图片并输入问题。")
        char_limit = CONFIG["inference"]["max_question_tokens"] * 16
        if len(question) > char_limit:
            raise InferenceError("问题太长，请缩短后重试。")
        decision = None
        if selection == AUTO:
            if route_method not in METHODS:
                raise InferenceError("请选择关键词或语义路由。")
            decision = router.route(image, question, METHODS[route_method])
            if decision.error:
                logging.warning("%s", decision.error)
            mode = TASK_MODES.get(decision.task, BASE_MODE)
            task = LABELS[decision.task or "other"]
            reason = decision.reason
            if mode not in MODE_CHOICES:
                mode = BASE_MODE
                reason += " 对应 Adapter 不可用，使用基础模型。"
        else:
            if selection not in (MANUAL, *(LABELS[task] for task in TASK_MODES)):
                raise InferenceError("请选择自动识别或手动选择。")
            task = next((LABELS[key] for key, name in TASK_MODES.items() if name == mode), "通用问答")
            reason = "手动指定"
        if mode not in MODE_CHOICES:
            raise InferenceError("请选择可用的推理模式。")
        result = engine.answer(image, question, adapter_path=ADAPTERS.get(mode))
    except (InferenceError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        logging.exception("Qwen3-VL inference failed")
        raise gr.Error(f"推理失败（{type(exc).__name__}）\n{exc}") from exc

    elapsed = perf_counter() - started
    actual = mode if result["adapter_active"] else BASE_MODE
    metrics = [
        f"识别任务 {task}",
        f"实际使用的 Adapter {actual}",
        f"路由依据 {reason}",
        f"路由耗时 {(decision.seconds if decision else 0) * 1000:.2f} ms",
        f"模型推理耗时 {result['seconds']:.2f} 秒",
        f"总耗时 {elapsed:.2f} 秒",
        f"PyTorch 峰值显存 {result['peak_allocated_mib']:.0f} MiB（已分配）"
        f" / {result['peak_reserved_mib']:.0f} MiB（已保留）",
        f"视觉 {result['visual_tokens']} Token，生成 {result['generated_tokens']} Token",
    ]
    if result["model_load_seconds"] is not None:
        metrics.append(f"首次加载 {result['model_load_seconds']:.2f} 秒")
    if result["oom_retry"]:
        metrics.append("已降低视觉和输出 Token 上限重试")
    return result["answer"], "\n\n".join(metrics)


with gr.Blocks(title="FlexiVL · 智能图文学习助手", analytics_enabled=False) as demo:
    gr.Markdown("# FlexiVL · 智能图文学习助手")
    if len(MODE_CHOICES) == 1:
        gr.Markdown("当前可使用 Qwen3-VL-2B-Instruct 基础模型。")
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", sources=["upload"], label="上传图片", height=320)
            if EXAMPLES:
                example = gr.Dropdown(
                    [(case["label"], ident) for ident, case in EXAMPLES.items()],
                    label="示例图片", value=None,
                )
            selection = gr.Radio([AUTO, MANUAL], value=AUTO, label="任务选择")
            route_method = gr.Radio(list(METHODS), value="语义匹配", label="路由方式")
            mode = gr.Radio(MODE_CHOICES, value=BASE_MODE, label="模型模式", visible=False)
            question = gr.Textbox(label="问题", lines=2, placeholder="输入你想问的图片问题")
            button = gr.Button("开始推理", variant="primary")
        with gr.Column():
            answer = gr.Textbox(label="模型回答", lines=8, interactive=False)
            metrics = gr.Markdown()
    if EXAMPLES:
        example.change(load_example, example, [image, question], api_name="load_example")
    selection.change(
        lambda selected: (gr.update(visible=selected == AUTO), gr.update(visible=selected == MANUAL)),
        selection, [route_method, mode], queue=False, api_name=False,
    )
    button.click(submit, [image, question, selection, mode, route_method], [answer, metrics], api_name="answer",
                 concurrency_limit=1)


if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", share=False, max_file_size="20mb")
