"""Greedy generation from an image.

`model.generate(use_cache=True)` is broken for this custom model on
transformers 5.24 (it collapses into a repeated token), so we run the
prefill + incremental decode loop by hand. That cache path is correct.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from .common import decode_ids, image_model_grid
from .pixels import differentiable_pixel_values


@torch.no_grad()
def greedy_generate(
    model,
    processor,
    image: torch.Tensor,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    device: str = "cuda",
    target_ids: torch.Tensor | None = None,
    verbose: bool = False,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[str, list[int]]:
    """Feed ``image`` to the model and greedily decode its answer.

    If ``target_ids`` is given, stop at the first mismatching token: with a
    broken/looping model this keeps the check cheap.
    """
    was_training = model.training
    model.eval()
    try:
        grid, resize_to = image_model_grid(processor, image.shape[-2], image.shape[-1], device=device)
        pv = differentiable_pixel_values(
            image.detach().float(), resize_to=resize_to
        ).to(device=device, dtype=torch.bfloat16)
        out = model(
            input_ids=prompt_ids.unsqueeze(0).to(device),
            pixel_values=pv,
            image_grid_thw=grid,
            use_cache=True,
        )
        past = out.past_key_values
        logits = out.logits[0, -1]

        eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        new_ids: list[int] = []
        for _ in range(max_new_tokens):
            if should_stop is not None and should_stop():
                break
            nxt = int(logits.argmax())
            new_ids.append(nxt)
            if nxt == eos:
                break
            if target_ids is not None:
                pos = len(new_ids) - 1
                if pos >= len(target_ids) or nxt != int(target_ids[pos]):
                    break
            out = model(
                input_ids=torch.tensor([[nxt]], device=device),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            logits = out.logits[0, -1]
            if verbose and len(new_ids) % 128 == 0:
                print(f"  generated {len(new_ids)} tokens", flush=True)
    finally:
        if was_training:
            model.train()
    return decode_ids(processor, new_ids), new_ids


def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n
