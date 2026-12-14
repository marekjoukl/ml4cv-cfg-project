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
- **Alignment:** CLIPScore = 2.5 × max(cos, 0), where cos is the cosine similarity between the
  image and its prompt from CLIP ViT-B/32 (Hessel et al., 2021).
- **Diversity:** mean pairwise distance between the four seeds' images in CLIP image space.
- **Correctness (complex prompts):** CLIP is weak on counting and spatial relations, so we also
  check each complex image by hand: does it show what the prompt says, yes or no?
- **Visual quality:** each of us rates the images from 1 to 5 without seeing `w`. Colour
  saturation and contrast per image support the rating.

Per model: 10 prompts × 9 scales × 4 seeds = 360 images.

## Status

| Task | Status | Owner |
|---|---|---|
| Cluster setup + generation code | done, covered by tests; not yet run in full on the cluster | |
| Prompts | done, frozen | |
| Generate images | **next step**: the full runs, from one cluster account | Rafael |
| Scoring (`score.py`, `jobs/score.job`) | written and tested; runs after the full runs | Rafael |
| Manual checks (correctness, quality rating) | to do: rating page, then the rating | all |
| Analysis + plots | to do | |
| Report | to do | all |

The next step is steps 1 to 8 of [`jobs/README.md`](jobs/README.md).

## Running

[`jobs/README.md`](jobs/README.md) has the full procedure: the one-time setup, the rules for a
valid run, the steps in order with a check after each step, and what the error messages mean.
In short:

    sbatch jobs/env.job              # once: environment + model downloads
    sbatch jobs/generate_sd15.job    # -> results/sd15/
    sbatch jobs/generate_zimage.job  # -> results/zimage/
    sbatch jobs/score.job            # after both: scores.csv, diversity.csv in each results folder

Details are in the header of each job file and in `python generate.py --help`.

Every image file stores the settings that made it (prompt, seed, `w`, steps, resolution, model).
A resubmitted job skips the finished images. It stops if the results folder holds images made
with other settings, so move or delete old test results before a real run.

`score.py` scores only a complete run: it stops if an image is missing, was made with other
settings, or does not belong to the run. It also checks the metric itself: on average, an image
must match its own prompt better than the other prompts.

Each generation and scoring job ends by pushing `results/` to the `results` branch on GitHub;
see `jobs/push_results.sh`.

## Files

| File | What it is |
|---|---|
| `prompts.csv` | The 10 prompts, with the rule for simple and complex |
| `generate.py` | Generates the images of one model |
| `score.py` | Scores a complete run: alignment, diversity, colour |
| `jobs/` | Cluster jobs, and the procedure for the full run in `jobs/README.md` |
| `tests/` | Tests for `generate.py` and `score.py` |
| `presentation/` | Slides from the project sharing round (3 Dec). They show an earlier plan: the scale lists are out of date, and `index.html` also has the old prompts. |
| `results/` | Not on `main`. The cluster jobs push it to the `results` branch. |

## Tests

    uv venv .venv
    VIRTUAL_ENV=.venv uv pip install torch==2.14.1 torchvision diffusers==0.43.0 transformers==5.23.0 pillow pytest
    .venv/bin/python -m pytest

Run them on a laptop, not on the cluster's login node. They need no GPU and no model download:
the tests replace the real pipeline and the CLIP model with fakes. They cover the file names,
the seeds and scales passed to the pipeline, resuming, the settings check and every number that
`score.py` writes. One extra test runs the real CLIP model; it is skipped unless the model is
already in the local Hugging Face cache. The tests of `jobs/push_results.sh` use a local folder
in place of GitHub (they need `git` and `rsync`).
