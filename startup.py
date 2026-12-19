"""Startup management script for the Unlimited SVG ComfyUI node pack.

Usage (from ComfyUI root):
    python custom_nodes/UnlimitedSVG-Nodes/startup.py [--install-deps] [--download-model] [--check]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent
REQUIREMENTS = PACK_DIR / "requirements.txt"
README = PACK_DIR / "README.md"

MODEL_REPO = "Essid/Unlimited-SVG-FP8"
MODEL_FILENAME = "model.safetensors"


def log(msg: str) -> None:
    print(f"[unlimited-svg] {msg}")


def check_python() -> bool:
    major, minor = sys.version_info[:2]
    ok = (major, minor) >= (3, 10)
    log(f"Python {major}.{minor} - {'OK' if ok else 'upgrade to 3.10+'}")
    return ok


def install_deps() -> bool:
    if not REQUIREMENTS.is_file():
        log("requirements.txt not found")
        return False
    log("Installing requirements ...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)],
            check=True,
        )
        log("Dependencies installed")
        return True
    except subprocess.CalledProcessError as exc:
        log(f"pip install failed: {exc}")
        return False


def check_deps() -> list:
    missing = []
    for module in ("torch", "transformers", "accelerate", "safetensors", "torchao", "resvg_py"):
        try:
            __import__(module)
        except Exception:
            missing.append(module)
    return missing


def find_comfyui_models_dir() -> Path | None:
    """Best-guess ComfyUI models directory relative to this pack."""
    # custom_nodes/UnlimitedSVG-Nodes -> ComfyUI root -> models
    comfyui_root = PACK_DIR.parent.parent
    models_dir = comfyui_root / "models"
    if models_dir.is_dir():
        return models_dir
    return None


def suggest_model_path() -> Path:
    models_dir = find_comfyui_models_dir()
    if models_dir is None:
        return PACK_DIR.parent / "models" / MODEL_REPO
    return models_dir / MODEL_REPO


def download_model(target: Path) -> bool:
    try:
        import huggingface_hub  # noqa: PLC0415
    except Exception:
        log("huggingface-hub not installed; run: pip install huggingface-hub")
        return False

    target.mkdir(parents=True, exist_ok=True)
    log(f"Downloading {MODEL_REPO} -> {target}")
    try:
        huggingface_hub.snapshot_download(
            repo_id=MODEL_REPO,
            local_dir=str(target),
            local_dir_use_symlinks=False,
        )
        log("Model downloaded")
        return True
    except Exception as exc:
        log(f"Download failed: {exc}")
        return False


def check_model(target: Path) -> bool:
    ckpt = target / MODEL_FILENAME
    if ckpt.is_file():
        size_mb = ckpt.stat().st_size / (1024 * 1024)
        log(f"Model checkpoint OK: {ckpt} ({size_mb:.1f} MB)")
        return True
    log(f"Model checkpoint missing: {ckpt}")
    return False


def check_nodes() -> bool:
    try:
        sys.path.insert(0, str(PACK_DIR))
        from nodes import NODE_CLASS_MAPPINGS  # noqa: PLC0415
        log(f"Nodes registered: {', '.join(NODE_CLASS_MAPPINGS)}")
        return True
    except Exception as exc:
        log(f"Node import failed: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage Unlimited SVG node pack startup")
    parser.add_argument("--install-deps", action="store_true", help="pip install requirements")
    parser.add_argument("--download-model", action="store_true", help="download model checkpoint")
    parser.add_argument("--check", action="store_true", help="verify environment and model")
    parser.add_argument("--model-dir", type=Path, default=None, help="target model folder")
    args = parser.parse_args()

    log(f"Pack dir: {PACK_DIR}")
    ok = True
    ok &= check_python()

    missing = check_deps()
    if missing:
        log(f"Missing modules: {', '.join(missing)} -- run with --install-deps")
        ok = False
    else:
        log("Core dependencies present")

    if args.install_deps:
        ok &= install_deps()

    target = args.model_dir or suggest_model_path()
    log(f"Model folder: {target}")

    if args.download_model:
        ok &= download_model(target)

    if args.check or not any([args.install_deps, args.download_model]):
        ok &= check_model(target)
        ok &= check_nodes()

    log("Startup check " + ("PASSED" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
