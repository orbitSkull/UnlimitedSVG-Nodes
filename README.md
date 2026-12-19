# Unlimited SVG Nodes for ComfyUI

Custom ComfyUI node pack for [Essid/Unlimited-SVG-FP8](https://huggingface.co/Essid/Unlimited-SVG-FP8),
a community FP8 checkpoint of Baidu's Unlimited-SVG for converting raster images into editable SVG.

All model architecture code/config/tokenizer (the files that normally come with the HF repo)
are **bundled in this pack under `model_code/`**. You only download the model weights
(`model.safetensors`, ~4.25 GB) separately — no need to fetch the repo's Python files.

## Nodes

| Node | Inputs | Outputs | Description |
|------|--------|---------|-------------|
| Load UnlimitedSVG Model | model_path (dropdown), quantization, device | `UNLIMITED_SVG_MODEL` | Loads the checkpoint from a local folder. `model_path` is a dropdown that recursively scans `ComfyUI/models/clip/` for folders containing `model.safetensors`. Result is cached so re-running doesn't reload the 4 GB model. |
| UnlimitedSVG Img2SVG | image, mask (optional), model, max_tokens, vision_chunk, base_size, image_size, crop_mode | `svg` (STRING), `preview` (IMAGE) | Converts an image to SVG. The rendered preview appears inside the node UI after each run (live dynamic preview). Mask composites the image onto white before conversion. |
| Save SVG | svg, filename | (none) | Writes the SVG string to `<ComfyUI output>/UnlimitedSVG/<filename>`. |

## Full parameter control (Img2SVG)

| Parameter | Default | Range | What it does |
|-----------|---------|-------|--------------|
| max_tokens | 4096 | 128–30000 (step 128) | Max output tokens; raise for complex images |
| vision_chunk | 512 | 0–4096 (step 64) | Vision attention chunk; 0 = disabled, 512 suits small GPUs |
| base_size | 2048 | 512–4096 (step 512) | Canvas size the image is padded to before encoding |
| image_size | 2048 | 512–4096 (step 512) | Encoder image size |
| crop_mode | False | on/off | Enable dynamic multi-crop preprocessing |

## Setup

1. Place this folder inside your ComfyUI `custom_nodes/` directory.

   ```
   ComfyUI/custom_nodes/UnlimitedSVG-Nodes/
   ```

2. Install dependencies:

```powershell
pip install -r custom_nodes/UnlimitedSVG-Nodes/requirements.txt
```

3. Download only the model weights checkpoint into `ComfyUI/models/clip/` so the loader
   can list it in the dropdown:

```powershell
# Example: weights land at models/clip/Unlimited-SVG-FP8/model.safetensors
hf download Essid/Unlimited-SVG-FP8 --local-dir models/clip/Unlimited-SVG-FP8
```

   You only need `model.safetensors` from that folder; the rest of the repo's code is
   already bundled in `model_code/`. Place multiple checkpoints in different subfolders
   under `models/clip/` and switch between them from the dropdown.

4. In the **Load UnlimitedSVG Model** node, pick the model folder from the `model_path`
   dropdown, choose the quantization (`fp8` is the format shipped by the HF repo) and
   leave `device` on `auto`.

## Notes

* The HF repo only ships the FP8 `model.safetensors`; BF16/NVFP4 need a compatible
  checkpoint and are exposed via the selector for completeness.
* FP8 requires a CUDA device.
* The first conversion loads the model (takes ~30 s on an 8 GB GPU). Subsequent runs reuse
  the cached model.
* The preview is generated with `resvg_py`. If `resvg_py` is missing, a placeholder image is
  shown and the SVG string output still works.
