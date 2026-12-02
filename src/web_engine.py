"""Single-image optimization and greedy recovery for the web worker."""

from __future__ import annotations

import math
from argparse import Namespace

import torch
from PIL import Image

from .common import (
    PROMPT, build_prompt_ids, build_target_ids, configure_runtime, image_model_grid,
    load_model, load_processor, pil_to_tensor, require_cuda,
)
from .generate import common_prefix_len, greedy_generate
from .pixels import (
    differentiable_pixel_values, image_from_logits, logits_from_image, quantize_uint8_st,
)
from .target_token import lr_at, save_png
from .web_config import MAX_TARGET_TOKENS, memory_budget


def prepare_target(processor, text):
    ids = build_target_ids(processor, text)
    if len(ids) <= 1 or len(ids) > MAX_TARGET_TOKENS:
        raise ValueError(f"Target must be 1–{MAX_TARGET_TOKENS - 1} text tokens before EOS.")
    if set(ids[:-1].tolist()).intersection(processor.tokenizer.all_special_ids):
        raise ValueError("Target text must not contain model control tokens.")
    return ids


def estimate(settings):
    processor = load_processor()
    size = settings["size"]
    target = prepare_target(processor, settings["target"])
    grid, resized = image_model_grid(processor, size, size)
    prompt = build_prompt_ids(processor, PROMPT, size)
    patches = int(grid.prod())
    gpu = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        gpu = dict(name=torch.cuda.get_device_name(), free=round(free / 2**30, 2),
                   total=round(total / 2**30, 2))
    return dict(gib=memory_budget(settings["mode"], size, patches, len(prompt) + len(target)),
                target_tokens=len(target), prompt_tokens=len(prompt), model_size=resized, gpu=gpu)


def train(settings, init_image, result_path, stop, publish, record):
    require_cuda()
    configure_runtime()
    args = Namespace(**settings)
    processor = load_processor()
    target_cpu = prepare_target(processor, args.target)
    prompt = build_prompt_ids(processor, PROMPT, args.size)
    publish(target_tokens=len(target_cpu))
    if init_image is None:
        rng = torch.Generator().manual_seed(args.seed)
        initial = torch.rand(3, args.size, args.size, generator=rng)
    else:
        initial = pil_to_tensor(init_image.resize((args.size, args.size), Image.Resampling.BICUBIC))
    if stop.is_set():
        save_png(initial, result_path, fallback=False)
        return
    torch.cuda.reset_peak_memory_stats()
    model = load_model(mode=args.mode)
    grid, resize_to = image_model_grid(processor, args.size, args.size, device="cuda")
    base = quantize_uint8_st(initial.cuda())
    eps = args.max_delta / 255
    w = (torch.zeros_like(base) if eps else logits_from_image(base)).requires_grad_(True)
    optimizer = torch.optim.Adam([w], lr=args.lr)
    target = target_cpu.cuda()
    input_ids = torch.cat((prompt.cuda(), target)).unsqueeze(0)
    labels = torch.full_like(input_ids, -100)
    labels[:, len(prompt):] = target
    prediction = slice(len(prompt) - 1, len(prompt) - 1 + len(target))

    def current_image():
        raw = (base + eps * w.tanh()).clamp(0, 1) if eps else image_from_logits(w)
        return quantize_uint8_st(raw)

    def forward(image):
        pv = differentiable_pixel_values(image, resize_to=resize_to).to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=input_ids, labels=labels, pixel_values=pv,
                         image_grid_thw=grid, use_cache=False)

    @torch.no_grad()
    def metrics(out):
        acc = (out.logits[0, prediction].argmax(-1) == target).float().mean()
        loss = float(out.loss)
        if not math.isfinite(loss):
            raise ValueError("Non-finite loss. Try a lower learning rate.")
        return dict(loss=loss, acc=float(acc))

    completed_step, saved_step = 0, None
    for step in range(1, args.steps + 1):
        if stop.is_set():
            break
        lr = lr_at(step - 1, args)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        out = forward(current_image())
        row = metrics(out)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_([w], args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        completed_step = step
        del out
        record(dict(kind="train", step=step, lr=lr, **row))

        if (step % 100 == 0 or step == args.steps) and not stop.is_set():
            with torch.no_grad():
                image = current_image()
                # Save before validation, including if the user stops during greedy decoding.
                save_png(image, result_path, fallback=False)
                saved_step = step
                row = metrics(forward(image))
            text, ids = greedy_generate(model, processor, image, prompt, len(target_cpu),
                                        target_ids=target_cpu, should_stop=stop.is_set)
            if not stop.is_set():
                record(dict(kind="val", step=step, prefix=common_prefix_len(ids, target_cpu.tolist()),
                            text=text, **row))

    if saved_step != completed_step:
        with torch.no_grad():
            save_png(current_image(), result_path, fallback=False)
    publish(peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))


def restore(mode, pil, max_tokens, stop, publish):
    require_cuda()
    configure_runtime()
    processor = load_processor()
    prompt = build_prompt_ids(processor, PROMPT, (pil.height, pil.width))
    if stop.is_set():
        return
    model = load_model(mode=mode)
    if stop.is_set():
        return
    text, ids = greedy_generate(model, processor, pil_to_tensor(pil), prompt, max_tokens,
                                should_stop=stop.is_set)
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    publish(text=text, generated_tokens=len(ids), eos=bool(ids and ids[-1] == eos))
