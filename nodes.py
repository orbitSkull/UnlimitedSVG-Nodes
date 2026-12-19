"""Unlimited SVG nodes for ComfyUI.

Conventions followed:
  * NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS exported from __init__
  * ComfyUI types: IMAGE (BHWC float 0-1), MASK (BHW float 0-1), STRING
  * folder_paths for input/output directories
  * OUTPUT_NODE=True on the save node so ComfyUI treats it as a terminal node
  * Each node defines INPUT_TYPES(), RETURN_TYPES()/RETURN_NAMES(), FUNCTION, CATEGORY

Model loading uses the bundled model_code/ package (config + architecture code
mirrored from Essid/Unlimited-SVG-FP8) for transformers AutoConfig/AutoModel,
and loads only the weights (.safetensors) from the user-supplied model folder.
This keeps the node pack self-contained; the user only downloads the 4.25 GB
checkpoint separately.
"""

import io
import os
import re
import sys
from pathlib import Path
from threading import RLock

import numpy as np
import torch
from PIL import Image, ImageOps

import folder_paths

# ---------------------------------------------------------------------------
# Optional dependencies (preview rendering)
# ---------------------------------------------------------------------------
try:
    from resvg_py import svg_to_bytes  # type: ignore
    HAS_RESVG = True
except Exception:  # pragma: no cover - optional
    HAS_RESVG = False

# ---------------------------------------------------------------------------
# Bundled model code path (ships with this pack)
# ---------------------------------------------------------------------------
PACK_DIR = Path(__file__).resolve().parent
MODEL_CODE_DIR = PACK_DIR / "model_code"


def _ensure_bundled_code_on_path() -> None:
    sp = str(MODEL_CODE_DIR.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


# ---------------------------------------------------------------------------
# ComfyUI <-> PIL helpers
# ---------------------------------------------------------------------------
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    if image.dim() == 4:
        image = image[0]
    arr = (image.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = arr[..., None]
    return Image.fromarray(arr)


def mask_to_pil(mask: torch.Tensor) -> Image.Image:
    if mask.dim() == 3:
        mask = mask[0]
    arr = (mask.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.array(image).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    return torch.from_numpy(arr)[None]


def pil_to_rgb_tensor(image: Image.Image) -> torch.Tensor:
    return pil_to_tensor(image.convert("RGB"))


def fallback_preview_image(message: str, size: int = 1024) -> Image.Image:
    from PIL import ImageDraw as IDraw

    img = Image.new("RGB", (size, size), "#222222")
    draw = IDraw.Draw(img)
    try:
        bbox = draw.textbbox((0, 0), message)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(((size - tw) / 2, (size - th) / 2), message, fill="#ffffff")
    except Exception:
        pass
    return img


def extract_svg(raw: str) -> str:
    m = SVG_RE.search(raw or "")
    if not m:
        raise ValueError(
            "No complete <svg> document was produced. Try raising the max output tokens."
        )
    return m.group(0)


def render_svg_preview(svg: str, size: int = 1024) -> Image.Image:
    if HAS_RESVG:
        data = svg_to_bytes(svg_string=svg, width=size, height=size)
        buf = io.BytesIO(data)
        img = Image.open(buf)
        img.load()
        return img.convert("RGB")
    return fallback_preview_image("resvg_py not installed - preview unavailable", size)


# ---------------------------------------------------------------------------
# Parameter choices exposed to the user (full control)
# ---------------------------------------------------------------------------
QUANTIZATION_MODES = ["fp8", "bf16", "nvfp4", "nvfp4-weight-only"]
DEVICES = ["auto", "cuda", "cpu"]

_EXPERT_WEIGHT = re.compile(
    r"model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight"
)


class UnlimitedSVGModel:
    """Runtime wrapper around a loaded Unlimited-SVG model + tokenizer."""

    def __init__(self, model, tokenizer, mode, checkpoint_path, device, experiment):
        self.model = model
        self.tokenizer = tokenizer
        self.mode = mode
        self.checkpoint_path = str(checkpoint_path)
        self.device = device
        self.experiment = experiment
        self.lock = RLock()

    def to_rgb(self, image: Image.Image) -> Image.Image:
        return self.experiment.to_rgb(image)


def _resolve_device(preferred: str) -> torch.device:
    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


def _find_checkpoint(folder: Path) -> Path:
    ckpt = folder / "model.safetensors"
    if ckpt.is_file():
        return ckpt
    safes = list(folder.glob("*.safetensors"))
    if safes:
        return safes[0]
    raise FileNotFoundError(f"No .safetensors checkpoint found in {folder}")


def load_unlimited_svg(
    model_folder: str,
    quantization: str,
    device_pref: str,
) -> UnlimitedSVGModel:
    quantization = (quantization or "fp8").lower().strip()
    if quantization not in QUANTIZATION_MODES:
        raise ValueError(f"Unknown quantization mode: {quantization}")

    _ensure_bundled_code_on_path()

    folder = Path(model_folder).expanduser()
    if folder.is_file() and folder.suffix == ".safetensors":
        folder = folder.parent
    if not folder.is_dir():
        raise FileNotFoundError(f"Model folder not found: {model_folder}")

    checkpoint = _find_checkpoint(folder)

    from accelerate import init_empty_weights  # noqa: PLC0415
    from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: PLC0415

    config = AutoConfig.from_pretrained(str(MODEL_CODE_DIR), trust_remote_code=True)
    with init_empty_weights():
        model = AutoModel.from_config(
            config, trust_remote_code=True, attn_implementation="eager"
        )
    model.eval()

    device = _resolve_device(device_pref)
    if quantization == "fp8" and device.type != "cuda":
        raise RuntimeError("FP8 mode requires a CUDA device.")

    import experiment  # noqa: PLC0415 - bundled in model_code/

    if quantization == "fp8":
        try:
            model, _ = experiment.load_fp8_weights(model, checkpoint)
        except ModuleNotFoundError as exc:
            if (exc.name or "").split(".")[0] == "torchao":
                raise RuntimeError(
                    "torchao is required to load the FP8 checkpoint but is not "
                    "installed in this Python environment. Install it with "
                    "`python -m pip install torchao==0.16.0` (for ComfyUI "
                    "embedded builds: `python_embeded\\python.exe -m pip "
                    "install torchao==0.16.0`), or run "
                    "`python startup.py --install-deps` from the "
                    "UnlimitedSVG-Nodes folder using ComfyUI's python."
                ) from exc
            raise
    else:
        from safetensors import safe_open  # noqa: PLC0415
        from accelerate.utils import set_module_tensor_to_device  # noqa: PLC0415

        with safe_open(str(checkpoint), framework="pt", device="cpu") as weights:
            for name in weights.keys():
                value = weights.get_tensor(name)
                set_module_tensor_to_device(
                    model, name, device, value=value, dtype=torch.bfloat16
                )

        if quantization in ("nvfp4", "nvfp4-weight-only"):
            try:
                from torchao.quantization import quantize_  # noqa: PLC0415
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "torchao is required for NVFP4 quantization but is not "
                    "installed in this Python environment. Install it with "
                    "`python -m pip install torchao==0.16.0` (for ComfyUI "
                    "embedded builds: `python_embeded\\python.exe -m pip "
                    "install torchao==0.16.0`)."
                ) from exc

            recipe = experiment.quantization_config(quantization)
            for name in list(model.state_dict().keys()):
                if _EXPERT_WEIGHT.fullmatch(name):
                    layer = model.get_submodule(name.rsplit(".", 1)[0])
                    quantize_(layer, recipe)

    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_CODE_DIR), trust_remote_code=True)
    return UnlimitedSVGModel(model, tokenizer, quantization, checkpoint, device, experiment)


# Module-level cache so re-running a workflow doesn't reload the 4GB checkpoint.
_LOADED: UnlimitedSVGModel | None = None
_LOADED_KEY: str | None = None


def _get_cached_model(model_folder, quantization, device_pref):
    global _LOADED, _LOADED_KEY
    key = f"{model_folder}::{quantization}::{device_pref}"
    if _LOADED is not None and _LOADED_KEY == key:
        return _LOADED
    model = load_unlimited_svg(model_folder, quantization, device_pref)
    _LOADED = model
    _LOADED_KEY = key
    return model


# ---------------------------------------------------------------------------
# Conversion (full parameter exposure)
# ---------------------------------------------------------------------------
def apply_mask(image: Image.Image, mask: Image.Image) -> Image.Image:
    if mask is None:
        return image.convert("RGB")
    mask = mask.convert("L").resize(image.size, Image.Resampling.LANCZOS)
    bg = Image.new("RGB", image.size, "white")
    return Image.composite(image.convert("RGB"), bg, mask)


def convert_to_svg(
    wrapper: UnlimitedSVGModel,
    image_pil: Image.Image,
    max_tokens: int,
    vision_chunk: int,
    base_size: int,
    image_size: int,
    crop_mode: bool,
    top_p: float = 1.0,
    top_k: int = -1,
) -> tuple:
    exp = wrapper.experiment
    model = wrapper.model
    tokenizer = wrapper.tokenizer

    with wrapper.lock:
        if vision_chunk and vision_chunk > 0:
            exp.chunk_vision_attention(model, int(vision_chunk))

        from tempfile import TemporaryDirectory
        from pathlib import Path as _Path

        with TemporaryDirectory() as directory:
            # Prepare image at base_size and save to a temp file (model.infer reads image_file).
            prepared = _Path(directory) / "prepared.png"
            exp.ImageOps.pad(
                image_pil, (int(base_size), int(base_size)),
                method=Image.Resampling.BICUBIC, color=(127, 127, 127),
            ).save(prepared)

            # Token-count wrapper mirroring experiment.infer_svg_text.
            original_generate = model.generate
            generated_tokens = None

            def generate(*args, **kwargs):
                nonlocal generated_tokens
                kwargs.pop("temperature", None)
                kwargs.update(
                    max_new_tokens=int(max_tokens),
                    do_sample=False,
                    top_p=top_p,
                    top_k=top_k,
                    no_repeat_ngram_size=0,
                    repetition_penalty=1,
                )
                ids = original_generate(*args, **kwargs)
                generated_tokens = ids.shape[-1] - args[0].shape[-1]
                return ids

            model.generate = generate
            try:
                with torch.inference_mode():
                    raw = model.infer(
                        tokenizer,
                        prompt="SVG:",
                        image_file=str(prepared),
                        output_path=str(directory),
                        base_size=int(base_size),
                        image_size=int(image_size),
                        crop_mode=bool(crop_mode),
                        eval_mode=True,
                    )
                torch.cuda.synchronize()
            finally:
                model.generate = original_generate

    svg = extract_svg(raw)
    return svg, int(generated_tokens or 0), 0.0


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
class UnlimitedSVGModelLoader:
    """Load the Essid/Unlimited-SVG-FP8 model (FP8 / BF16 / NVFP4 quantizations).

    model_path must point at a folder containing model.safestensors (the weights).
    Architecture code/config is bundled in this pack under model_code/.
    """

    CATEGORY = "Unlimited SVG"
    FUNCTION = "load"
    RETURN_TYPES = ("UNLIMITED_SVG_MODEL",)
    RETURN_NAMES = ("model",)

    _MODEL_FOLDER_CACHE: tuple = ()
    _MODEL_FOLDER_CACHE_TS: float = 0.0

    @classmethod
    def _clip_models_dir(cls) -> Path:
        """Locate ComfyUI's models/clip folder."""
        models_dir = None
        try:
            models_dir = folder_paths.models_dir  # type: ignore[attr-defined]
        except Exception:
            models_dir = None
        if not models_dir:
            try:
                models_dir = str(Path(folder_paths.base_path) / "models")  # type: ignore[attr-defined]
            except Exception:
                models_dir = None
        if not models_dir:
            models_dir = str(PACK_DIR.parent.parent / "models")
        return Path(models_dir) / "clip"

    @classmethod
    def _discover_model_folders(cls, force: bool = False) -> tuple:
        """Recursively scan models/clip for folders containing .safetensors weights."""
        import time

        now = time.time()
        if (
            not force
            and cls._MODEL_FOLDER_CACHE
            and (now - cls._MODEL_FOLDER_CACHE_TS) < 5.0
        ):
            return cls._MODEL_FOLDER_CACHE

        clip_dir = cls._clip_models_dir()
        found = []
        if clip_dir.is_dir():
            try:
                for p in sorted(clip_dir.rglob("*")):
                    if p.is_dir() and any(p.glob("*.safetensors")):
                        found.append(str(p.resolve()))
            except Exception:
                found = []
        result = tuple(found)
        cls._MODEL_FOLDER_CACHE = result
        cls._MODEL_FOLDER_CACHE_TS = now
        return result

    @classmethod
    def INPUT_TYPES(cls):
        folders = cls._discover_model_folders()
        default = folders[0] if folders else ""
        return {
            "required": {
                "model_path": (
                    "STRING",
                    {
                        "default": default,
                        "values": list(folders),
                        "placeholder": "Folder containing model.safetensors",
                    },
                ),
                "quantization": (QUANTIZATION_MODES, {"default": "fp8"}),
                "device": (DEVICES, {"default": "auto"}),
            },
        }

    def load(self, model_path, quantization, device):
        model = _get_cached_model(model_path, quantization, device)
        return (model,)


class UnlimitedSVGImg2SVG:
    """Image -> SVG with live dynamic preview inside the node.

    Inputs:
      image        - source raster image (ComfyUI IMAGE)
      mask         - optional mask (ComfyUI MASK); composites image onto white
      model        - loaded UNLIMITED_SVG_MODEL from the loader node
      max_tokens   - max output tokens (128-30000)
      vision_chunk - vision attention chunk size (0 = disabled; 512 for small GPUs)
      base_size    - base canvas size the image is padded to (default 2048)
      image_size   - encoder image size (default 2048)
      crop_mode    - enable dynamic multi-crop preprocessing
    Outputs:
      svg     - SVG string (STRING)
      preview - rendered SVG preview (IMAGE), shown live in the node UI
    """

    CATEGORY = "Unlimited SVG"
    FUNCTION = "convert"
    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("svg", "preview")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("UNLIMITED_SVG_MODEL",),
                "max_tokens": ("INT", {"default": 4096, "min": 128, "max": 30000, "step": 128}),
                "vision_chunk": ("INT", {"default": 512, "min": 0, "max": 4096, "step": 64}),
                "base_size": ("INT", {"default": 2048, "min": 512, "max": 4096, "step": 512}),
                "image_size": ("INT", {"default": 2048, "min": 512, "max": 4096, "step": 512}),
                "crop_mode": ("BOOLEAN", {"default": False}),
                "top_p": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": -1, "min": -1, "max": 100, "step": 1}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    def convert(self, image, model, max_tokens, vision_chunk, base_size, image_size, crop_mode, top_p, top_k, mask=None):
        image_pil = tensor_to_pil(image)
        if mask is not None:
            image_pil = apply_mask(image_pil, mask_to_pil(mask))

        svg, tokens, seconds = convert_to_svg(
            model, image_pil, max_tokens, vision_chunk, base_size, image_size, crop_mode,
            top_p=top_p, top_k=top_k,
        )
        preview = render_svg_preview(svg)
        preview_tensor = pil_to_rgb_tensor(preview)

        info = f"tokens={tokens} seconds={seconds:.2f} mode={model.mode} base={base_size} img={image_size} crop={crop_mode}"
        return (svg + "\n\n<!-- " + info + " -->", preview_tensor)


class UnlimitedSVGSaveSVG:
    """Save the SVG string to the ComfyUI output folder under UnlimitedSVG/."""

    CATEGORY = "Unlimited SVG"
    FUNCTION = "save"
    OUTPUT_NODE = True
    RETURN_TYPES = ()
    RETURN_NAMES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "svg": ("STRING", {"multiline": True, "default": ""}),
                "filename": ("STRING", {"default": "converted.svg"}),
            },
        }

    def save(self, svg, filename):
        output_dir = Path(folder_paths.get_output_directory())
        save_dir = output_dir / "UnlimitedSVG"
        save_dir.mkdir(parents=True, exist_ok=True)

        name = os.path.basename(filename)
        if not name.lower().endswith(".svg"):
            name += ".svg"
        name = name.replace("/", "_").replace("\\", "_")
        target = save_dir / name
        target.write_text(svg, encoding="utf-8")

        return {
            "ui": {
                "text": [f"SVG saved to: {target}"],
                "svg": [svg],
                "filename": [name],
            },
        }


NODE_CLASS_MAPPINGS = {
    "UnlimitedSVGModelLoader": UnlimitedSVGModelLoader,
    "UnlimitedSVGImg2SVG": UnlimitedSVGImg2SVG,
    "UnlimitedSVGSaveSVG": UnlimitedSVGSaveSVG,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UnlimitedSVGModelLoader": "Load UnlimitedSVG Model",
    "UnlimitedSVGImg2SVG": "UnlimitedSVG Img2SVG",
    "UnlimitedSVGSaveSVG": "Save SVG",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "UnlimitedSVGModelLoader",
    "UnlimitedSVGImg2SVG",
    "UnlimitedSVGSaveSVG",
]
