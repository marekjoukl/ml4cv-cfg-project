# Classifier-free guidance in text-to-image diffusion models

Exam project for Machine Learning for Computer Vision (ITU, autumn 2026), topic 4.

## Question

How does the classifier-free guidance scale affect generated images? We vary the scale on two
pre-trained models while holding everything else fixed, and measure text–image alignment,
diversity across seeds and visual quality.

## Setup

| | Stable Diffusion v1.5 | Z-Image (base) |
|---|---|---|
| Guidance scales `w` | 1, 2, 3, 4, 5, 7.5, 10, 15, 20 | the same |
| Resolution | 512×512 | 1024×1024 |
| Steps | 30 | 30 |
| Sampler | DDIM | flow-matching Euler |

- **Guidance scale:** `pred = pred_uncond + w * (pred_cond - pred_uncond)`, so `w = 1` means no
  guidance. Z-Image's pipeline takes `w - 1`; the code converts. Both models use the same nine
  scales, so they can be compared at every scale.
- **Prompts:** 10 fixed prompts in `prompts.csv`, 5 simple and 5 complex.
- **Seeds:** 4 fixed seeds, reused for every prompt and scale, so images differ only in `w`.
- **Alignment:** cosine similarity between image and prompt from CLIP ViT-B/32.
- **Diversity:** mean pairwise distance between the four seeds' images in CLIP image space.
- **Correctness (complex prompts):** CLIP is weak on counting and spatial relations, so we also
  check each complex image by hand: does it show what the prompt says, yes or no?
- **Visual quality:** each of us rates the images from 1 to 5 without seeing `w`. Colour
  saturation per image supports the rating.

Per model: 10 prompts × 9 scales × 4 seeds = 360 images.

## Status

| Task | Status | Owner |
|---|---|---|
| Cluster setup + generation code | done, covered by tests | |
| Prompts | done | |
| Generate images | to do | |
| Scoring + analysis | to do | |
| Manual checks (correctness, quality rating) | to do | all |
| Report | to do | all |

## Running

    sbatch jobs/env.job              # once: environment + model downloads
    sbatch jobs/generate_sd15.job    # -> results/sd15/
    sbatch jobs/generate_zimage.job  # -> results/zimage/

Details are in the header of each job file and in `python generate.py --help`.

Every image file stores the settings that made it (prompt, seed, `w`, steps, resolution, model).
A resubmitted job skips the finished images. It stops if the results folder holds images made
with other settings, so move or delete old test results before a real run.

Each generation job ends by pushing `results/` to the `results` branch on GitHub; see
`jobs/push_results.sh`.

## Tests

    uv venv .venv
    VIRTUAL_ENV=.venv uv pip install torch==2.14.1 diffusers==0.43.0 transformers==5.23.0 pillow pytest
    .venv/bin/python -m pytest

Run them on a laptop, not on the cluster's login node. They need no GPU and no model download:
the tests replace the real pipeline with a fake one. They cover the file names, the seeds and
scales passed to the pipeline, resuming, and the settings check.
