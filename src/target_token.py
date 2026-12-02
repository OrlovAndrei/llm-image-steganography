"""Optimize ONE image so the frozen model emits a chosen answer (e.g. "dog").

No weights are trained. The only variable is the image tensor itself, so this
is a per-image optimization (targeted model inversion / adversarial example),
not learning: ~hundreds of Adam steps on 3*H*W floats.

Objective: teacher-forced cross-entropy of the target answer placed right
after the chat prompt, i.e. maximize p(answer | image, prompt).

Usage:
    uv run python -m src.target_token --target "Собака"
    uv run python -m src.target_token --target "dog" --steps 300
    uv run python -m src.target_token --target "dog" \
        --init-image input/photo.jpg --max-delta 10   # stays a photo
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import (
    OUTPUTS_DIR,
    PROMPT,
    build_prompt_ids,
    build_target_ids,
    configure_runtime,
    decode_ids,
    image_model_grid,
    load_model,
    load_processor,
    load_story,
    pil_to_tensor,
    require_cuda,
    tensor_to_pil,
    vram_report,
)
from .generate import common_prefix_len, greedy_generate
from .pixels import (
    differentiable_pixel_values,
    image_from_logits,
    logits_from_image,
    quantize_uint8_st,
)

ANSWER_PROMPT = "Что изображено на картинке? Ответь одним словом."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", default="Собака", help="answer text to maximize")
    p.add_argument("--target-file", type=Path, help="text file whose whole content is the target answer")
    p.add_argument("--first-token-only", action="store_true", help="only maximize the first target token")
    p.add_argument("--prompt", default=None, help="chat prompt (default depends on target)")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--min-lr-frac", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--init", choices=["noise", "gray", "white"], default="noise")
    p.add_argument("--init-image", type=Path, help="start from an existing image instead of noise")
    p.add_argument("--init-w", type=Path, help="resume from a saved final_w.pt (exact parametrization)")
    p.add_argument(
        "--max-delta",
        type=int,
        default=0,
        help="L-inf bound on pixel changes in 0..255 units around the init image (0 = unbounded)",
    )
    p.add_argument("--tv-weight", type=float, default=0.0, help="total-variation penalty (smoother image)")
    p.add_argument("--anchor-weight", type=float, default=0.0, help="L2 pull toward the init image")
    p.add_argument("--blur-sigma", type=float, default=0.0, help="Gaussian sigma; blur the init and re-project after every step")
    p.add_argument("--blur-kernel", type=int, default=7, help="Gaussian kernel size (odd)")
    p.add_argument("--blur-every", type=int, default=1, help="apply the Gaussian projection every K steps")
    p.add_argument(
        "--blur-mode",
        choices=["projection", "forward"],
        default="projection",
        help="projection: blur after the step (no gradient through blur); "
        "forward: blur inside the forward pass (gradients flow through it)",
    )
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--gen-max-tokens", type=int, default=24)
    p.add_argument("--mode", choices=["4bit", "8bit", "bf16"], default="8bit")
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "target_token")
    return p.parse_args()


def lr_at(step: int, args: argparse.Namespace) -> float:
    import math

    if step < args.warmup:
        return args.lr * (step + 1) / max(1, args.warmup)
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * cosine)


def initial_image(args: argparse.Namespace) -> torch.Tensor:
    if args.init_image:
        from PIL import Image

        pil = Image.open(args.init_image).convert("RGB")
        if pil.size != (args.image_size, args.image_size):
            pil = pil.resize((args.image_size, args.image_size), Image.BICUBIC)
        image = pil_to_tensor(pil)
    elif args.init == "noise":
        image = torch.rand(3, args.image_size, args.image_size)
    elif args.init == "white":
        image = torch.full((3, args.image_size, args.image_size), 0.999)
    else:
        image = torch.full((3, args.image_size, args.image_size), 0.5)
    return image


def save_png(image: torch.Tensor, path: Path, *, fallback: bool = True) -> None:
    """Atomic PNG save; Windows sometimes rejects overwriting a freshly synced file."""
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.tmp.png")
    for attempt in range(5):
        try:
            tensor_to_pil(image).save(tmp, format="PNG")
            os.replace(tmp, path)
            return
        except OSError as exc:
            if attempt == 4:
                if not fallback:
                    raise
                alt = path.with_name(f"{path.stem}_{int(time.time())}.png")
                tensor_to_pil(image).save(alt, format="PNG")
                print(f"warning: could not write {path} ({exc}); saved {alt}", flush=True)
                return
            time.sleep(0.5)


def gaussian_smooth(image: torch.Tensor, kernel: int, sigma: float) -> torch.Tensor:
    import torchvision.transforms.v2.functional as tvF

    k = kernel if kernel % 2 == 1 else kernel + 1
    return tvF.gaussian_blur(image, kernel_size=[k, k], sigma=[sigma, sigma]).clamp(0, 1)


def tv_loss(image: torch.Tensor) -> torch.Tensor:
    return (image[:, 1:, :] - image[:, :-1, :]).abs().mean() + (
        image[:, :, 1:] - image[:, :, :-1]
    ).abs().mean()


def target_ids_for(processor, text: str) -> list[int]:
    ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise SystemExit("target text tokenizes to nothing")
    return ids


@torch.no_grad()
def measure(model, prompt_ids, target_ids, image, device, grid, resize_to):
    """Teacher-forced metrics: CE, per-token p, token accuracy, first-token rank."""
    target = torch.tensor(target_ids, device=device)
    input_ids = torch.cat([prompt_ids.to(device), target]).unsqueeze(0)
    pv = differentiable_pixel_values(image.detach(), resize_to=resize_to).to(torch.bfloat16)
    labels = torch.full_like(input_ids, -100)
    labels[0, len(prompt_ids) :] = input_ids[0, len(prompt_ids) :]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            input_ids=input_ids,
            labels=labels,
            pixel_values=pv,
            image_grid_thw=grid,
            use_cache=False,
        )
    first_logits = out.logits[0, len(prompt_ids) - 1].float()
    probs = first_logits.softmax(-1)
    first = target_ids[0]
    rank = int((first_logits > first_logits[first]).sum()) + 1

    pred_logits = out.logits[0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(target_ids)].float()
    acc = float((pred_logits.argmax(-1) == target).float().mean().item())
    p_tok = float(torch.exp(-out.loss).item())  # geometric mean per-token probability
    top = torch.topk(probs, 5)
    return float(out.loss), p_tok, acc, rank, float(probs[first]), list(
        zip(top.indices.tolist(), top.values.tolist())
    )


def main() -> None:
    args = parse_args()
    require_cuda()
    configure_runtime()
    torch.manual_seed(args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    processor = load_processor()
    if args.target_file:
        target_text = load_story(args.target_file)
        target_ids = build_target_ids(processor, target_text)  # includes <|im_end|>
        args.prompt = args.prompt or PROMPT
        gen_max = len(target_ids) + 16
    else:
        target_text = args.target
        target_ids = target_ids_for(processor, target_text)
        args.prompt = args.prompt or ANSWER_PROMPT
        gen_max = args.gen_max_tokens
    prompt_ids = build_prompt_ids(processor, args.prompt, args.image_size)
    target_ids_t = torch.tensor(target_ids)
    print(f"target: {target_text[:60]!r}... -> {len(target_ids)} tokens")
    if len(target_ids) <= 16:
        print(f"pieces: {[processor.tokenizer.decode([i]) for i in target_ids]}")
    print(f"prompt: {args.prompt!r}")
    print(f"prompt tokens: {len(prompt_ids)} | image: {args.image_size}x{args.image_size}")

    model = load_model(mode=args.mode, device="cuda")
    grid, resize_to = image_model_grid(processor, args.image_size, args.image_size, device="cuda")

    init_img = initial_image(args)
    base = init_img.to("cuda")
    bounded = args.max_delta > 0
    eps = args.max_delta / 255.0
    if bounded and not args.init_image:
        raise SystemExit("--max-delta needs --init-image")
    if bounded and args.blur_sigma > 0 and args.blur_mode == "projection":
        raise SystemExit("--blur-mode projection together with --max-delta is not implemented")
    if args.blur_sigma > 0 and args.blur_mode == "projection":
        # initial smooth noise; in forward mode the blur is already applied
        init_img = gaussian_smooth(init_img, args.blur_kernel, args.blur_sigma)
    if args.init_image:
        anchor = base.detach().clone()

    if bounded:
        w = torch.zeros_like(base).requires_grad_(True)
    else:
        w = logits_from_image(init_img).to("cuda").requires_grad_(True)
    if args.init_w:
        ckpt = torch.load(args.init_w, map_location="cuda")
        w0 = ckpt["w"] if isinstance(ckpt, dict) and "w" in ckpt else ckpt
        w = w0.to("cuda").float().detach().clone().requires_grad_(True)
        if bounded and isinstance(ckpt, dict) and "base" in ckpt:
            base = ckpt["base"].to("cuda").float()

    def raw_image() -> torch.Tensor:
        img = (base + eps * torch.tanh(w)).clamp(0, 1) if bounded else image_from_logits(w)
        if args.blur_sigma > 0 and args.blur_mode == "forward":
            img = gaussian_smooth(img, args.blur_kernel, args.blur_sigma)
        return img

    def current_image() -> torch.Tensor:
        return quantize_uint8_st(raw_image())

    optimizer = torch.optim.Adam([w], lr=args.lr, betas=(0.9, 0.999))

    save_png(current_image(), args.out / "init_image.png")
    (args.out / "target.txt").write_text(target_text, encoding="utf-8")
    (args.out / "run_config.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    log_file = (args.out / "loss.csv").open("w", newline="", encoding="utf-8")
    logger = csv.writer(log_file)
    logger.writerow(["step", "loss", "p_tok", "acc", "rank", "lr", "sec"])

    best_prefix = -1
    best_acc = -1.0
    t0 = time.time()
    for step in range(args.steps):
        t_step = time.time()
        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        image = current_image()
        pv = differentiable_pixel_values(image, resize_to=resize_to).to(torch.bfloat16)
        input_ids = torch.cat([prompt_ids, torch.tensor(target_ids)]).unsqueeze(0).to("cuda")
        labels = torch.full_like(input_ids, -100)
        labels[0, len(prompt_ids) :] = input_ids[0, len(prompt_ids) :]
        if args.first_token_only:
            labels[0, len(prompt_ids) + 1 :] = -100

        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                input_ids=input_ids,
                labels=labels,
                pixel_values=pv,
                image_grid_thw=grid,
                use_cache=False,
            )
        loss = out.loss
        if args.tv_weight:
            loss = loss + args.tv_weight * tv_loss(image)
        if args.anchor_weight and args.init_image:
            loss = loss + args.anchor_weight * F.mse_loss(image, anchor)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w], args.grad_clip)
        optimizer.step()

        if (
            args.blur_sigma > 0
            and args.blur_mode == "projection"
            and (step + 1) % args.blur_every == 0
        ):
            # projected gradient: pull the image back onto the set of smooth
            # images, then re-encode it into the sigmoid/logit parametrization
            with torch.no_grad():
                smoothed = gaussian_smooth(raw_image().detach(), args.blur_kernel, args.blur_sigma)
                w.data.copy_(logits_from_image(smoothed))

        if step % args.log_every == 0:
            # one no-grad measurement for honest target metrics
            ce, p_tok, acc, rank, p_first, top = measure(
                model, prompt_ids, target_ids, current_image().detach(), "cuda", grid, resize_to
            )
            logger.writerow([step, f"{ce:.5f}", f"{p_tok:.5f}", f"{acc:.5f}", rank, f"{lr:.5f}", f"{time.time() - t_step:.2f}"])
            log_file.flush()
            print(
                f"step {step:4d} | ce {ce:7.4f} | acc {acc:6.2%} | p_tok {p_tok:6.2%} "
                f"| rank {rank:5d} | lr {lr:.4f} | {time.time() - t_step:4.1f}s | {vram_report()}",
                flush=True,
            )
            if step == 0 and len(target_ids) <= 4:
                words = ", ".join(f"{processor.tokenizer.decode([i])!r}={v:.1%}" for i, v in top)
                print(f"         full-answer top5: {words}", flush=True)

        if args.eval_every and (step + 1) % args.eval_every == 0:
            image = current_image().detach()
            ce, p_tok, acc, rank, p_first, _ = measure(
                model, prompt_ids, target_ids, image, "cuda", grid, resize_to
            )
            text, ids = greedy_generate(
                model,
                processor,
                image,
                prompt_ids,
                gen_max,
                "cuda",
                target_ids=target_ids_t,
            )
            prefix = common_prefix_len(ids, target_ids)
            print(
                f"  [eval {step}] ce {ce:.4f} | acc {acc:.2%} | prefix {prefix}/{len(target_ids)} "
                f"| greedy: {text[:60]!r}",
                flush=True,
            )
            with (args.out / "samples.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    f"=== step {step} | ce {ce:.4f} acc {acc:.4f} prefix {prefix}/{len(target_ids)} ===\n{text}\n\n"
                )
            save_png(image, args.out / f"image_step{step:04d}.png")
            if prefix > best_prefix or (prefix == best_prefix and acc > best_acc):
                best_prefix = prefix
                best_acc = acc
                save_png(image, args.out / "best_image.png")

    log_file.close()
    final_image = current_image().detach()
    save_png(final_image, args.out / "final_image.png")
    torch.save({"w": w.detach().cpu(), "base": base.detach().cpu(), "max_delta": args.max_delta}, args.out / "final_w.pt")

    ce, p_tok, acc, rank, p_first, top = measure(
        model, prompt_ids, target_ids, final_image, "cuda", grid, resize_to
    )
    text, ids = greedy_generate(
        model,
        processor,
        final_image,
        prompt_ids,
        gen_max,
        "cuda",
        target_ids=target_ids_t,
    )
    prefix = common_prefix_len(ids, target_ids)
    (args.out / "final_generation.txt").write_text(text, encoding="utf-8")
    print(
        f"\nfinal: ce {ce:.4f} | acc {acc:.2%} | p_tok {p_tok:.2%} | "
        f"prefix {prefix}/{len(target_ids)} | first-token rank {rank}"
    )
    print(f"greedy: {text!r}")
    print(f"saved to {args.out} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
