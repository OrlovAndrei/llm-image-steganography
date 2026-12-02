"""Input validation and conservative GPU memory planning for the local UI."""

from __future__ import annotations

import math

MODES = {"4bit": 1.6, "8bit": 2.3, "bf16": 3.7}
SIZES = (256, 512, 1024)
MAX_TARGET_TOKENS = 2048  # including EOS
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000


def integer(data, key, default, minimum, maximum):
    value = data.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer from {minimum} to {maximum}.")
    return value


def number(data, key, default, minimum, maximum):
    value = data.get(key, default)
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}.")
    return float(value)


def model_mode(data):
    mode = data.get("mode", "8bit")
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Select 4bit, 8bit or bf16.")
    return mode


def training_settings(data):
    target = data.get("target", "")
    if not isinstance(target, str) or len(target) > 20_000:
        raise ValueError("Target text must be no longer than 20,000 characters.")
    if not target.strip():
        raise ValueError("Enter the text you want the image to reproduce.")
    size = integer(data, "size", 512, 256, 1024)
    if size not in SIZES:
        raise ValueError("Select 256, 512 or 1024 pixels.")
    steps = integer(data, "steps", 400, 1, 10_000)
    init = data.get("init", "noise")
    if init not in ("noise", "upload"):
        raise ValueError("Select random noise or an uploaded image.")
    return dict(
        mode=model_mode(data), target=target, size=size, init=init, steps=steps,
        lr=number(data, "lr", 0.05, 0.000001, 100),
        max_delta=integer(data, "max_delta", 0, 0, 255),
        warmup=integer(data, "warmup", min(10, steps), 0, steps),
        min_lr_frac=number(data, "min_lr_frac", 0.05, 0, 1),
        grad_clip=number(data, "grad_clip", 1, 0.000001, 100),
        seed=integer(data, "seed", 0, 0, 2**32 - 1),
    )


def memory_budget(mode, size, patches, sequence_tokens):
    # Planning heuristic, not a CUDA allocation model. Include the worst of
    # the training/backward and cached validation paths plus runtime headroom.
    pixels = size**2 / 512**2
    vision = patches / 1024
    sequence = sequence_tokens / 635
    runtime = 0.95 + 0.14 * pixels + 0.48 * vision + 0.7 * sequence
    if mode == "8bit":
        runtime += 0.3  # int8 kernels can allocate extra workspace
    low = MODES[mode] + runtime
    return [math.ceil(low * 10) / 10, math.ceil(low * 1.3 * 10) / 10]
