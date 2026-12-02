"""Shared model / prompt / data helpers."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
MODEL_ID = "LiquidAI/LFM3-VL-2B"
MODEL_DIR = ROOT / "models" / "LFM3-VL-2B"

DEFAULT_IMAGE_SIZE = 256
PATCH_SIZE = 16
MERGE_SIZE = 2
# 256x256 -> 16x16 patches -> 8x8 = 64 visual tokens after the 2x2 merge
# 512x512 -> 32x32 patches -> 16x16 = 256 visual tokens

# Neutral prompt: it must NOT name the story, otherwise the model could
# reproduce it from memory and the image would be irrelevant.
PROMPT = "Describe what is shown in the image."


def load_story(path: Path | None = None) -> str:
    path = path or (DATA_DIR / "story.txt")
    text = path.read_text(encoding="utf-8")
    return "\n".join(line.rstrip() for line in text.strip().splitlines() if line.strip())


def model_source() -> str:
    return str(MODEL_DIR) if (MODEL_DIR / "config.json").exists() else MODEL_ID


def load_processor():
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_source(), trust_remote_code=True)


def load_model(mode: str = "4bit", device: str = "cuda"):
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    kwargs = dict(
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    skip = ["model.vision_tower", "model.multi_modal_projector", "lm_head"]
    if mode == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=skip,
        )
    elif mode == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=skip,
        )
    elif mode in ("bf16", "none"):
        pass
    else:
        raise ValueError(f"unknown quantization mode: {mode}")

    kwargs["device_map"] = {"": 0} if device == "cuda" else "auto"

    model = AutoModelForImageTextToText.from_pretrained(model_source(), **kwargs)

    # the custom vision code keeps a non-persistent buffer (`inv_freq`) that
    # `device_map` does not move; fix it explicitly
    if device == "cuda":
        for module in (model.model.vision_tower, model.model.multi_modal_projector):
            module.to("cuda")

    model.eval()
    model.requires_grad_(False)
    return model


def build_prompt_ids(processor, prompt: str = PROMPT, image_size: int | tuple[int, int] = DEFAULT_IMAGE_SIZE) -> torch.Tensor:
    """Tokenized chat prompt (with the <image> placeholders already expanded)."""
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    # the image itself is discarded, we only need the token layout
    blank = Image.new("RGB", (width, height), (127, 127, 127))
    inputs = processor(text=text, images=[blank], return_tensors="pt")
    return inputs["input_ids"][0]


def build_target_ids(processor, story: str) -> torch.Tensor:
    tokenizer = processor.tokenizer
    ids = tokenizer(story, add_special_tokens=False)["input_ids"]
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return torch.tensor(list(ids) + [eos], dtype=torch.long)


def decode_ids(processor, ids) -> str:
    return processor.tokenizer.decode(ids, skip_special_tokens=True)


def image_grid_thw(
    height: int,
    width: int | None = None,
    device=None,
) -> torch.Tensor:
    width = height if width is None else width
    return torch.tensor(
        [[1, height // PATCH_SIZE, width // PATCH_SIZE]], dtype=torch.long, device=device
    )


def image_model_grid(processor, height: int, width: int, device=None):
    """Grid and resized size the official image processor will actually use.

    LFM3-VL enforces at least 256x256 pixels, so a 128x128 input is upscaled to
    256x256 (still 64 visual tokens after the 2x2 merge).
    """
    blank = Image.new("RGB", (width, height), (127, 127, 127))
    out = processor.image_processor(images=blank, return_tensors="pt")
    grid = out["image_grid_thw"].to(device)
    resized = (int(grid[0, 1]) * PATCH_SIZE, int(grid[0, 2]) * PATCH_SIZE)
    return grid, resized


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    """[3, 512, 512] float in [0, 1] -> PIL."""
    x = image.detach().float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x, mode="RGB")


def pil_to_tensor(pil: Image.Image) -> torch.Tensor:
    import numpy as np

    arr = np.asarray(pil.convert("RGB"), dtype="float32") / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def vram_report() -> str:
    if not torch.cuda.is_available():
        return "cuda: n/a"
    free, total = torch.cuda.mem_get_info()
    used = torch.cuda.memory_allocated()
    return (
        f"vram allocated={used / 2**30:.2f} GiB, "
        f"free={free / 2**30:.2f}/{total / 2**30:.2f} GiB"
    )


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. This project needs an NVIDIA GPU; "
            "check the driver and the torch cu128 build."
        )


def configure_runtime():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "critical")

    import logging
    import warnings

    logging.getLogger("bitsandbytes").setLevel(logging.ERROR)
    logging.getLogger("transformers").setLevel(logging.CRITICAL)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*MatMul8bitLt.*")
    warnings.filterwarnings("ignore", message=".*past_key_values.*")
    try:
        import sys

        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
