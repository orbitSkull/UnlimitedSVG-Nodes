import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from PIL import Image
from resvg_py import svg_to_bytes
from transformers import AutoTokenizer

from experiment import ROOT, chunk_vision_attention, infer_svg_text, load_model, to_rgb


DEFAULT_CHECKPOINT = ROOT / "model-fp8" / "model.safetensors"
SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
SVG_DOCUMENT = re.compile(r"<svg\b.*</svg\s*>", re.DOTALL)
BLOCKED_ELEMENTS = {
    "animate", "animatemotion", "animatetransform", "discard",
    "foreignobject", "handler", "listener", "script", "set", "style",
}
CSS_URL = re.compile(r"url\s*\(\s*['\"]?([^)'\"]*)", re.IGNORECASE)


@dataclass(frozen=True)
class Conversion:
    svg: str
    tokens: int
    seconds: float


def extract_svg(raw: str) -> str:
    match = SVG_DOCUMENT.search(raw)
    if not match:
        raise ValueError("SVG가 완성되지 않았습니다. 출력 토큰 한도를 높여 다시 시도하세요.")
    svg = match[0]
    try:
        root = ElementTree.fromstring(svg)
    except (ElementTree.ParseError, DefusedXmlException) as exc:
        raise ValueError("모델이 올바른 SVG를 생성하지 못했습니다.") from exc

    if root.tag not in {"svg", SVG_NAMESPACE + "svg"}:
        raise ValueError("SVG 루트 요소를 확인할 수 없습니다.")

    for element in root.iter():
        local_name = element.tag.rsplit("}", 1)[-1].lower()
        if (
            ("}" in element.tag and not element.tag.startswith(SVG_NAMESPACE))
            or local_name in BLOCKED_ELEMENTS
        ):
            raise ValueError("결과에 지원하지 않는 SVG 요소가 포함되어 있습니다.")
        for name, value in element.attrib.items():
            attr = name.rsplit("}", 1)[-1].lower()
            if (
                attr.startswith("on")
                or name == "{http://www.w3.org/XML/1998/namespace}base"
                or (attr in {"href", "src"} and not value.strip().startswith("#"))
                or any(not url.strip().startswith("#") for url in CSS_URL.findall(value))
                or (attr == "style" and "\\" in value)
            ):
                raise ValueError("SVG에 외부 참조 또는 실행 가능한 속성이 포함되어 있습니다.")
    return svg


def render_preview(svg: str) -> Image.Image:
    data = svg_to_bytes(svg_string=svg, width=1024, height=1024)
    with Image.open(BytesIO(data)) as preview:
        return preview.copy()


class SvgConverter:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT):
        self.checkpoint = checkpoint.resolve(strict=True)
        self._lock = Lock()
        self._model = None

    def convert(self, image: Image.Image, max_new_tokens: int = 4096) -> Conversion:
        if not isinstance(image, Image.Image):
            raise ValueError("PNG, JPG 또는 WebP 같은 래스터 이미지를 올려 주세요.")
        if not isinstance(max_new_tokens, int) or not 128 <= max_new_tokens <= 30000:
            raise ValueError("출력 토큰 한도는 128~30,000 사이의 정수여야 합니다.")

        with self._lock:
            if self._model is None:
                tokenizer = AutoTokenizer.from_pretrained(
                    self.checkpoint.parent, trust_remote_code=True
                )
                model, _ = load_model("fp8", self.checkpoint)
                chunk_vision_attention(model, 512)
                self._tokenizer, self._model = tokenizer, model
            raw, tokens, seconds = infer_svg_text(
                self._model, self._tokenizer, to_rgb(image), max_new_tokens
            )
        return Conversion(extract_svg(raw), tokens, seconds)
