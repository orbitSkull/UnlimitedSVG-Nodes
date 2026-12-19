import argparse
import json
import re
import shutil
import time
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType
from xml.etree import ElementTree

from PIL import Image, ImageDraw, ImageOps
import torch


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
EXPERT_WEIGHT = re.compile(
    r"model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight"
)


def quantization_config(mode):
    if mode == "fp8":
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerTensor
        from torchao.quantization.quantize_.common import KernelPreference

        return Float8DynamicActivationFloat8WeightConfig(
            granularity=PerTensor(),
            kernel_preference=KernelPreference.TORCH,
            set_inductor_config=False,
        )

    from torchao.prototype.mx_formats import (
        NVFP4DynamicActivationNVFP4WeightConfig,
        NVFP4WeightOnlyConfig,
    )

    if mode == "nvfp4":
        return NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel=False)
    return NVFP4WeightOnlyConfig()


def probe(mode):
    from torchao.quantization import quantize_

    torch.manual_seed(41)
    layer = torch.nn.Linear(1280, 896, bias=False, device="cuda", dtype=torch.bfloat16)
    inputs = torch.randn(17, 1280, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        reference = layer(inputs)
        quantize_(layer, quantization_config(mode))
        actual = layer(inputs)
        assert torch.isfinite(actual).all().item()
        cosine = torch.nn.functional.cosine_similarity(
            reference.flatten().float(), actual.flatten().float(), dim=0
        ).item()
    return {"weight_type": type(layer.weight).__name__, "cosine": cosine}


def load_model(mode, checkpoint=None):
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel

    if mode != "bf16" and checkpoint is None:
        from torchao.quantization import quantize_

        recipe = quantization_config(mode)

    model_dir = checkpoint.parent if checkpoint is not None else MODEL_DIR
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModel.from_config(
            config, trust_remote_code=True, attn_implementation="eager"
        )
    model.eval()
    if checkpoint is not None:
        return load_fp8_weights(model, checkpoint)

    quantized = 0
    checkpoint = next(MODEL_DIR.glob("model-*.safetensors"))
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        expected = set(model.state_dict()) - {"model.vision_model.embeddings.position_ids"}
        available = set(weights.keys())
        if expected != available:
            raise RuntimeError(
                f"Checkpoint differs: missing {sorted(expected - available)[:8]}, "
                f"unexpected {sorted(available - expected)[:8]}"
            )
        for name in weights.keys():
            value = weights.get_tensor(name)
            set_module_tensor_to_device(
                model, name, "cuda", value=value, dtype=torch.bfloat16
            )
            if mode != "bf16" and EXPERT_WEIGHT.fullmatch(name):
                layer = model.get_submodule(name.rsplit(".", 1)[0])
                quantize_(layer, recipe)
                quantized += 1
    if mode != "bf16" and quantized == 0:
        raise RuntimeError("No routed expert weights were quantized")
    return model.cuda(), quantized


FP8_FORMAT = "torchao-e4m3fn-per-tensor-routed-experts"


def load_fp8_weights(model, checkpoint):
    from safetensors import safe_open
    from torchao.prototype.safetensors.safetensors_support import unflatten_tensor_state_dict
    from torchao.quantization import Float8Tensor

    with safe_open(checkpoint, framework="pt", device="cpu") as saved:
        metadata = saved.metadata() or {}
        if metadata.get("quantization") != FP8_FORMAT:
            raise ValueError(f"Unsupported FP8 checkpoint format: {checkpoint}")
        packed_weights = {name: saved.get_tensor(name) for name in saved.keys()}
        state, leftovers = unflatten_tensor_state_dict(packed_weights, metadata)
        expected = {name for name in model.state_dict() if EXPERT_WEIGHT.fullmatch(name)}
        actual = {name for name, value in state.items() if isinstance(value, Float8Tensor)}
        if leftovers or not expected or actual != expected:
            raise ValueError("Unexpected FP8 expert weights in checkpoint")
        model.requires_grad_(False)
        model.load_state_dict(state, strict=True, assign=True)
        return model.cuda(), len(actual)


def export_fp8(destination):
    from safetensors.torch import save_file
    from torchao.prototype.safetensors.safetensors_support import flatten_tensor_state_dict

    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model, quantized = load_model("fp8")
    state = model.state_dict()
    tensors = {}
    metadata = {"format": "pt", "quantization": FP8_FORMAT}
    for name, value in state.items():
        parts, attributes = flatten_tensor_state_dict({name: value.cpu()})
        metadata[name] = attributes[name]
        tensors.update(parts)
    metadata["tensor_names"] = json.dumps(list(state))

    with TemporaryDirectory(prefix="fp8-export-", dir=destination.parent) as directory:
        staging = Path(directory)
        save_file(tensors, staging / "model.safetensors", metadata=metadata)
        for pattern in ("*.py", "*.json", "LICENSE"):
            for source in MODEL_DIR.glob(pattern):
                if source.name != "model.safetensors.index.json":
                    shutil.copy2(source, staging / source.name)
        staging.rename(destination)
    print(f"Exported {quantized} FP8 linears to {destination / 'model.safetensors'}")



def chunk_vision_attention(model, chunk_size):
    # Bound the SAM relative-position mask by slicing the query axis.
    blocks = model.model.sam_model.blocks
    encoder = import_module(type(blocks[0].attn).__module__)

    def forward(attention, x):
        batch, height, width, channels = x.shape
        heads = attention.num_heads
        positions = height * width
        q, k, v = (
            attention.qkv(x)
            .reshape(batch, positions, 3, heads, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        rel_h, rel_w = encoder.add_decomposed_rel_pos(
            q.reshape(batch * heads, positions, -1),
            attention.rel_pos_h,
            attention.rel_pos_w,
            (height, width),
            (height, width),
        )
        rel_h = rel_h.reshape(batch, heads, positions, height, 1)
        rel_w = rel_w.reshape(batch, heads, positions, 1, width)
        output = torch.empty_like(q)
        for start in range(0, positions, chunk_size):
            rows = slice(start, start + chunk_size)
            bias = (rel_h[:, :, rows] + rel_w[:, :, rows]).flatten(-2)
            output[:, :, rows] = torch.nn.functional.scaled_dot_product_attention(
                q[:, :, rows], k, v, attn_mask=bias
            )
            del bias
        output = output.transpose(1, 2).reshape(batch, height, width, channels)
        return attention.proj(output)

    for block in blocks:
        if block.window_size == 0 and block.attn.use_rel_pos:
            block.attn.forward = MethodType(forward, block.attn)



def to_rgb(image):
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGB", rgba.size, "white")
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background


def prepare_image(source, target):
    if source is None:
        image = Image.new("RGB", (640, 300), "white")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((40, 85, 250, 215), radius=18, fill="#dbeafe",
                               outline="#1d4ed8", width=5)
        draw.rounded_rectangle((390, 85, 600, 215), radius=18, fill="#dcfce7",
                               outline="#15803d", width=5)
        draw.line((250, 150, 390, 150), fill="#172554", width=6)
        draw.polygon([(385, 150), (360, 137), (360, 163)], fill="#172554")
        draw.text((145, 150), "INPUT", fill="#172554", anchor="mm", font_size=23)
        draw.text((495, 150), "OUTPUT", fill="#172554", anchor="mm", font_size=23)
    else:
        with Image.open(source) as original:
            image = to_rgb(original)
    image.save(target)


def infer_svg_text(model, tokenizer, image, max_new_tokens):
    original_generate = model.generate
    generated_tokens = None

    def generate(*args, **kwargs):
        nonlocal generated_tokens
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            no_repeat_ngram_size=0,
            repetition_penalty=1,
        )
        ids = original_generate(*args, **kwargs)
        generated_tokens = ids.shape[-1] - args[0].shape[-1]
        return ids

    with TemporaryDirectory() as directory:
        prepared = Path(directory) / "prepared.png"
        ImageOps.pad(
            image, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
        ).save(prepared)
        start = time.perf_counter()
        model.generate = generate
        try:
            with torch.inference_mode():
                raw = model.infer(
                    tokenizer, prompt="SVG:", image_file=str(prepared),
                    output_path=directory, base_size=2048, image_size=2048,
                    crop_mode=False, eval_mode=True,
                )
            torch.cuda.synchronize()
        finally:
            model.generate = original_generate
        return raw, generated_tokens, time.perf_counter() - start



def run(args):
    from transformers import AutoTokenizer

    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    fixture = output / "input.png"
    prepare_image(args.image, fixture)
    model_dir = args.fp8_checkpoint.parent if args.fp8_checkpoint else MODEL_DIR
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model, quantized = load_model(args.mode, args.fp8_checkpoint)
    name = f"{args.mode}-reloaded" if args.fp8_checkpoint else args.mode
    if args.vision_chunk:
        chunk_vision_attention(model, args.vision_chunk)
        name = f"{name}-vision{args.vision_chunk}"
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    load_memory = torch.cuda.memory_allocated()
    with Image.open(fixture) as image:
        raw, generated_tokens, inference_seconds = infer_svg_text(
            model, tokenizer, image, args.tokens
        )

    (output / f"{name}.txt").write_text(raw, encoding="utf-8")
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    svg = match.group() if match else ""
    try:
        elements = len(list(ElementTree.fromstring(svg).iter()))
    except ElementTree.ParseError:
        elements = 0
    if elements:
        (output / f"{name}.svg").write_text(svg, encoding="utf-8")
    metrics = {
        "mode": args.mode,
        "vision_chunk": args.vision_chunk,
        "quantized_expert_linears": quantized,
        "generated_tokens": generated_tokens,
        "svg_elements": elements,
        "load_seconds": round(load_seconds, 2),
        "inference_seconds": round(inference_seconds, 2),
        "loaded_mib": round(load_memory / 2**20, 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }
    print(json.dumps(metrics, indent=2))
    (output / f"{name}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if not elements:
        raise SystemExit("Incomplete or invalid SVG. See the raw result.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("bf16", "fp8", "nvfp4", "nvfp4-weight-only"))
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--tokens", type=int, default=768)
    parser.add_argument("--vision-chunk", type=int, default=0)
    checkpoint_options = parser.add_mutually_exclusive_group()
    checkpoint_options.add_argument("--export-fp8", type=Path)
    checkpoint_options.add_argument("--fp8-checkpoint", type=Path)
    args = parser.parse_args()
    if (args.export_fp8 or args.fp8_checkpoint) and args.mode != "fp8":
        parser.error("FP8 checkpoint options require fp8 mode")
    if args.vision_chunk < 0:
        parser.error("--vision-chunk must be nonnegative")
    if args.probe:
        print(json.dumps(probe(args.mode)))
    elif args.export_fp8:
        export_fp8(args.export_fp8.resolve())
    else:
        if args.fp8_checkpoint:
            args.fp8_checkpoint = args.fp8_checkpoint.resolve()
        run(args)


if __name__ == "__main__":
    main()
