# Classifier-free guidance in text-to-image diffusion models

Exam project for Machine Learning for Computer Vision (ITU, autumn 2026), topic 4.

## Question

How does the classifier-free guidance scale affect generated images? We vary the scale on two
pre-trained models while holding everything else fixed, and measure text–image alignment,
diversity across seeds and visual quality.

## Setup

| | Stable Diffusion v1.5 | Z-Image (base) |
|---|---|---|
| Guidance scales `w` | 1, 2, 4, 7.5, 10, 15, 20 | 1, 2, 3, 4, 5, 7, 10 |
| Resolution | 512×512 | 1024×1024 |
| Steps | 30 | 30 |
| Sampler | DDIM | flow-matching Euler |

- **Guidance scale:** `pred = pred_uncond + w * (pred_cond - pred_uncond)`, so `w = 1` means no
  guidance. Z-Image's pipeline takes `w - 1`; the code converts.
- **Prompts:** 10 fixed prompts in `prompts.csv`, 5 simple and 5 complex.
- **Seeds:** 4 fixed seeds, reused for every prompt and scale, so images differ only in `w`.
- **Alignment:** cosine similarity between image and prompt from CLIP ViT-B/32.
- **Diversity:** mean pairwise distance between the four seeds' images in CLIP image space.

Per model: 10 prompts × 7 scales × 4 seeds = 280 images.

## Status

| Task | Status | Owner |
|---|---|---|
| Cluster setup + generation code | written, not yet run | |
| Prompts | draft | |
| Generate images | to do | |
| Scoring + analysis | to do | |
| Report | to do | both |

## Running

    sbatch jobs/env.job              # once: environment + model downloads
    sbatch jobs/generate_sd15.job    # -> results/sd15/
    sbatch jobs/generate_zimage.job  # -> results/zimage/

Details are in the header of each job file and in `python generate.py --help`.
