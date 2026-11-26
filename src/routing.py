import json
import re
import unicodedata
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from PIL import ImageOps

from src.settings import CONFIG, ROOT

SETTINGS = CONFIG["routing"]
TASKS = ("scienceqa", "chartqa", "textvqa")
LABELS = {"scienceqa": "科学题目问答", "chartqa": "图表理解", "textvqa": "图片文字问答",
          "other": "通用或模糊问题"}

CHOICE = re.compile(r"(?<!\w)(?:\(([a-e])\)|([a-e])[.)、:])\s*\S", re.IGNORECASE)
AMBIGUOUS = re.compile(
    r"(?:(?:please\s+)?describe (?:this |the )?(?:image|picture|photo)|"
    r"what (?:is this|do you see|does this mean)|tell me (?:more|about this)|"
    r"这是什么(?:东西|意思)?|这(?:张图|幅图)是什么意思|图(?:片)?里有什么|"
    r"这(?:张图|幅图)里有什么|你看到了什么|(?:请)?描述(?:一下)?(?:这张|这幅)?(?:图|图片|图像)|"
    r"帮我看(?:看|一下)(?:图片|这张图)?)",
    re.IGNORECASE,
)
CUES = {
    "scienceqa": (
        (2, "科学或地图概念", r"\b(?:atom|molecules?|organisms?|plants?|animals?|electric(?:ity)?|"
         r"circuits?|magnet\w*|friction|gravity|habitats?|species|force|ecosystem|food chain|"
         r"experiment|materials?|chemical|energy|temperature|diagram|north(?:ern|west|east)?|"
         r"south(?:ern|west|east)?|westward|eastward|maps?)\b|"
         r"实验|生物|动物|物理|化学|粒子|磁力|摩擦|重力|电路|示意图|食物链|地图|方位"),
        (2, "选择题问法", r"\b(?:which of (?:these|the following)|choose (?:one|the correct)|"
         r"multiple[- ]choice|select the correct)\b|选择题|哪个选项|选择正确|应选哪项|下列|哪一项"),
    ),
    "chartqa": (
        (4, "图表术语", r"\b(?:charts?|graphs?|histograms?|stacked columns?|scatter ?plots?|"
         r"bar plots?|pie diagrams?|x[- ]axis|y[- ]axis|legends?|data series|data points?|"
         r"(?:colored|blue|red|green|orange|yellow|purple|brown|pink|grey|gray) (?:line|bar|segment)s?)\b|"
         r"图表|柱状图|柱形图|折线图|饼图|统计图|直方图|散点图|坐标轴|图例|数据系列|数据点"),
        (2, "统计量或趋势问法", r"\b(?:bars?|trend|percentages?|percentage points?|"
         r"values?|totals?|highest|lowest|peak|difference|increase|decrease|plotted|intersect)\b|"
         r"\d\s*%|百分比|占比|百分点|增幅|趋势|平均值|最大值|最小值|数值|统计"),
    ),
    "textvqa": (
        (4, "文字识别意图", r"\b(?:ocr|transcribe|spell(?:ed|ing)?|written|printed|lettering|"
         r"text on|read (?:the|out)|what (?:word|words|letter|letters|text)|"
         r"(?:first|last|largest|smallest) words?|what (?:is|are) the words?|"
         r"(?:does|do) (?:it|they) (?:say|read)|what (?:does|do) .*?\b(?:say|read)|"
         r"brand|logo|license plate|licence plate|"
         r"barcode|website|book cover|serial number|registration number)\b|"
         r"读出|写着|标着|文字|字样|转写|抄下来|拼写|识别.*字|品牌|商标|车牌|网址|条码|门牌|"
         r"印的|印着|印在|标签|招牌|路牌|封面"),
        (3, "图片上可见的标注", r"\b(?:on the (?:sign|label|poster|package|billboard|bottle)|"
         r"number (?:on|of) (?:this|the) (?:plane|aircraft|vehicle|jersey)|"
         r"(?:name|number|date|title) (?:is )?(?:shown|displayed|visible)|"
         r"what (?:is|are) the .*?on the (?:sign|label|cover)|name of (?:this|the) (?:book|comic|magazine)|"
         r"price tags?|time (?:is )?on (?:a |the )?clock|"
         r"(?:number|name|words?|text) (?:\w+ )?on (?:a |the )?(?:\w+ )?jersey)\b|"
         r"标注|标识|编号|保质期|生产日期"),
    ),
}
CUES = {task: [(weight, label, re.compile(pattern, re.IGNORECASE)) for weight, label, pattern in cues]
        for task, cues in CUES.items()}


def normalized(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def image_cue(image):
    thumb = ImageOps.exif_transpose(image).convert("RGB")
    thumb.thumbnail((96, 96))
    values = np.asarray(thumb).reshape(-1, 3).astype(np.int32)
    light = float(np.mean((values.min(axis=1) >= 230) & (np.ptp(values, axis=1) <= 24)))
    buckets = values // 32
    count = np.bincount(buckets @ np.asarray([64, 8, 1]), minlength=512)
    dominant = float(np.partition(count, -8)[-8:].sum() / len(values))
    if 0.48 <= light < 0.98 and dominant >= 0.78:
        return "亮底且颜色集中", True
    return "视觉结构线索较弱", False


@dataclass(frozen=True)
class Route:
    method: str
    task: str | None
    reason: str
    seconds: float
    scores: dict
    margin: float | None = None
    similarities: dict | None = None
    error: str | None = None


class SemanticEncoder:
    def __init__(self, settings):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        directory = ROOT / settings["embedding_dir"]
        weight = directory / settings["embedding_weight"]
        if not weight.is_file() or weight.stat().st_size != settings["embedding_weight_bytes"]:
            raise FileNotFoundError("请先运行 python -m scripts.download_router_model。")
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = settings["cpu_threads"]
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weight), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.max_tokens = settings["embedding_max_tokens"]

    def encode(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True,
                               max_length=self.max_tokens, return_tensors="np")
        if "token_type_ids" not in batch:
            batch["token_type_ids"] = np.zeros_like(batch["input_ids"])
        hidden = self.session.run(None, {name: batch[name] for name in self.input_names})[0]
        mask = batch["attention_mask"][..., None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)


class Router:
    def __init__(self, settings=None):
        self.settings = dict(SETTINGS if settings is None else settings)
        self.encoder = None

    def warm_semantics(self):
        if self.encoder is not None:
            return
        settings = self.settings
        examples = json.loads((ROOT / settings["examples"]).read_text(encoding="utf-8"))
        encoder = SemanticEncoder(settings)
        bank = {}
        for task in (*TASKS, "other"):
            if len(examples[task]) < settings["neighbors"]:
                raise ValueError(f"{task} 路由示例不足。")
            bank[task] = encoder.encode(examples[task])
        self.examples, self.bank, self.encoder = examples, bank, encoder

    def route(self, image, question, method):
        if method not in ("keyword", "semantic"):
            raise ValueError("请选择关键词或语义路由。")
        started = perf_counter()
        text = normalized(question)
        if not image or not text or AMBIGUOUS.fullmatch(text.rstrip("!?。！？. ")):
            return Route(method, None, "问题缺少明确任务意图，使用基础模型。", perf_counter() - started, {})
        cue, chart_like = image_cue(image)
        choices = len({first or second for first, second in CHOICE.findall(text)}) >= 2
        settings = self.settings
        if method == "keyword":
            matches = {task: [(weight, label) for weight, label, rx in cues if rx.search(text)]
                       for task, cues in CUES.items()}
            if choices:
                matches["scienceqa"].append((3, "多项选项结构"))
            if chart_like and matches["chartqa"]:
                matches["chartqa"].append((1, cue))
            scores = {task: sum(weight for weight, _ in matches[task]) for task in TASKS}
            top, runner_up, *_ = sorted(scores, key=scores.get, reverse=True)
            gap = scores[top] - scores[runner_up]
            passed = scores[top] >= settings["keyword_min_score"] and gap >= settings["keyword_min_margin"]
            labels = "、".join(label for _, label in matches[top]) or "无明确关键词"
            reason = f"{labels}，规则分 {scores[top]}，领先 {gap}"
            if not passed:
                reason += "，证据不足或意图冲突，使用基础模型。"
            return Route(method, top if passed else None, reason, perf_counter() - started, scores, gap)
        try:
            self.warm_semantics()
            query = re.split(r"\boptions?\s*:|选项\s*[:：]", text, maxsplit=1)[0] if choices else text
            vector = self.encoder.encode([query])[0]
            neighbors = settings["neighbors"]
            raw, nearest = {}, {}
            for task, anchors in self.bank.items():
                similarities = anchors @ vector
                raw[task] = float(np.partition(similarities, -neighbors)[-neighbors:].mean())
                nearest[task] = self.examples[task][int(np.argmax(similarities))]
        except Exception as exc:
            return Route(method, None, "语义路由暂不可用，使用基础模型。", perf_counter() - started, {},
                         error=f"{type(exc).__name__}: {exc}")
        scores = raw.copy()
        if chart_like:
            scores["chartqa"] += settings["visual_bonus"]
        if choices:
            scores["scienceqa"] += settings["choices_bonus"]
        top, runner_up, *_ = sorted(scores, key=scores.get, reverse=True)
        gap = scores[top] - scores[runner_up]
        passed = (top in TASKS and raw[top] >= settings["min_similarity"]
                  and gap >= settings["min_margin"])
        reason = f"近似示例「{nearest[top]}」，余弦均值 {raw[top]:.3f}，排序差 {gap:.3f}，{cue}"
        if choices:
            reason += "，含多项选项结构"
        if not passed:
            reason += "，相似度不足、候选接近或更像通用提问，使用基础模型。"
        return Route(method, top if passed else None, reason, perf_counter() - started,
                     scores, gap, raw)
