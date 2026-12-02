# llm-image-steganography

[Русская версия](README.ru.md)

`llm-image-steganography` is a local web app that optimizes a single image so a frozen [LFM3‑VL‑2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) generates a chosen text. Only the pixels change; model weights stay frozen.

## Example: hiding a message in an image

The app optimized a **512 × 512** PNG for **500 steps** using LFM3‑VL‑2B in **8-bit**, with **Max pixel change = 10** per RGB channel. Upload the optimized PNG in **Recover text from an image** with the same model precision to recover these four lines from Shakespeare’s *Romeo and Juliet*:

| Original image | Image with the hidden message |
| --- | --- |
| ![Original PNG](images/source-image.png) | ![Optimized PNG carrying the message](images/optimized-image.png) |

```text
Two households, both alike in dignity,
In fair Verona, where we lay our scene,
From ancient grudge break to new mutiny,
Where civil blood makes civil hands unclean.
```

## Run locally

### Prerequisites

- Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and make sure `uv --version` works in your terminal. `uv` can install Python 3.12 for you.
- Install an [NVIDIA driver](https://www.nvidia.com/Download/index.aspx) that supports CUDA 12.8 and use a GPU with bfloat16 support. Check that `nvidia-smi` lists your GPU. **No separate CUDA Toolkit installation is required:** the locked PyTorch wheels supply the CUDA runtime. CPU-only training and inference are not supported.
- Allow several gigabytes of disk space for the dependencies and model weights. The first setup needs internet access to download dependencies, and the first model use needs access to Hugging Face unless the model is already cached or available locally.

### Set up and start

From the downloaded or cloned project root (the folder containing `pyproject.toml`):

```sh
uv python install 3.12
uv sync --locked --python 3.12
uv run --locked python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Native BF16:', torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))"
uv run --locked python -m src.web
```

The GPU check should print `True` for both CUDA and native BF16. If CUDA is `False`, verify that `nvidia-smi` works and that you ran the check through the project's `uv` environment rather than a system Python. GPU memory needs depend on the precision, image size, and target length; use **Estimate VRAM** in the app before training.

Open **http://localhost:8000**. To use a different port, append `--port 8765`. The server binds to `127.0.0.1` only; do not expose it to the network. On first use the model and/or processor are downloaded from Hugging Face if unavailable locally. The loader uses the model's custom Python code (`trust_remote_code=True`); use only the official source or a trusted local copy in `models/LFM3-VL-2B/`. Target text and uploads are processed locally; no external inference API is used.

Use **Shut down app** to stop the local server. If training is active, the app stops it at a safe point and saves the current PNG to `outputs/web/` before exiting.

## Optimize an image

1. Select **LFM3‑VL‑2B** in **4-bit NF4**, **8-bit**, or **bfloat16**. The app does not support arbitrary model IDs.
2. Enter the exact target text (up to 2,047 text tokens plus EOS). Select **256 × 256**, **512 × 512**, or **1024 × 1024** and start from random noise or upload a PNG, JPEG, or WebP (up to 10 MiB). The upload is converted to RGB and resized to the selected square.
3. Set the step count, learning rate and optional pixel-change bound. For a nonzero bound, each RGB channel can move at most that many levels on the 0–255 scale relative to the starting pixels **after resizing**. A bound of **0** disables the constraint. Advanced settings include warmup steps, the minimum cosine learning-rate fraction, gradient clipping, and the noise seed.
4. Click **Estimate VRAM**. The app tokenizes the actual prompt and target, checks the processor's image grid, and shows a planning range and currently free GPU memory. It does not load the model weights for this estimate. The range is approximate, not an allocation test or a guarantee; large images or long targets may not fit. The monitor shows measured peak **allocated** CUDA memory after training, not total GPU usage.
5. Click **Start optimization** and watch the live monitor. Use **Stop training** to stop at the next safe point (the current GPU operation or model loading may need to finish). Download the latest PNG once the run finishes or stops. Files are kept in `outputs/web/<job-id>/image.png`; the monitor tracks only the current job and does not keep a history after restarting the server.

### Train vs. validation

- **Train loss and accuracy** are measured on the forward pass before each optimizer update. Loss is mean cross-entropy; accuracy is the share of target tokens for which the model's top prediction is correct, given the true previous target tokens (**teacher forcing**). Both include EOS.
- **Validation** runs every 100 steps and at normal completion, on the updated image and the same target, not on a held-out dataset. It reports the same loss and accuracy without gradients, plus the **greedy prefix**: how many consecutive tokens match from the start when generating from the image and fixed prompt alone. Validation stops generation at the first mismatch; `N/N` means every target token including EOS matched. A stopped run need not have a final validation point.

## Recover text

In **Recover text from an image**, select a model precision, upload the optimized PNG, and set the token limit above the expected output length. Recovery uses greedy decoding with the same fixed prompt as training, `Describe what is shown in the image.`, and no target text. Use the original downloaded PNG and the training precision for the best chance of reproducing the target. Exact matches are not guaranteed and can break when the precision, prompt, or image is changed. Only one GPU job runs at a time.

## Repository

- `src/web.py` — localhost server and job controller
- `src/web_engine.py` — pixel optimization and recovery
- `src/web_static/` — browser UI and live charts
- `src/target_token.py` — original optimization CLI

Run the CPU-only API and job tests with `uv run --locked python -m unittest discover -s tests`.
Model weights, local inputs, and run artifacts are excluded by `.gitignore`.
