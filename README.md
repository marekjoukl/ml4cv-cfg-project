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
| Cluster setup + generation code | done, covered by tests | |
| Prompts | done, frozen | |
| Generate images | done: 360 images per model, on the `results` branch | Rafael |
| Scoring (`score.py`, `jobs/score.job`) | done: `scores.csv` and `diversity.csv` per model, on the `results` branch | Rafael |
| Manual checks (correctness, quality rating) | **next step**: everyone rates with `rate.py` | all |
| Analysis + plots (`analyze.py`) | written and tested with practice data; runs when the ratings exist | |
| Report | outline in `report/main.tex`; text to do | all |

The next step is the rating: see [Rating the images by eye](#rating-the-images-by-eye). To get the
images, see [Looking at the images](jobs/README.md#looking-at-the-images).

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

## Rating the images by eye

After the images are scored, each of us rates the same 360 images once: seeds 0 and 1 of every
prompt, scale and model (about 30 minutes). We chose this half on 16 Dec at the start of the
rating, to halve the work; no earlier rating is kept. The automatic measures still use all four
seeds. You can stop at any time and continue later. You need only Python 3, no packages.

    git clone -b results --single-branch https://github.com/marekjoukl/ml4cv-cfg-project.git results   # once, in the repo root
    git -C results pull                 # later: get the newest results
    python rate.py --name <your name>   # one short word; always use the same one

A page opens in the browser. For every picture, press `1` to `5` for the quality. For a complex
prompt the page then shows the prompt and a yes/no question: press `Y` or `N`. `Backspace` goes
back one picture. Every rating is saved at once in `ratings/<name>.csv`. Commit that file when
you are done.

- **Blind:** the page shows one picture at a time, in a random order that mixes both models,
  all scales and both rated seeds. It never shows the scale, the seed, the model or the file name. For
  a simple prompt it does not show the prompt either. Each rater gets a different order.
- **Same conditions:** all pictures have the same size on the screen, on a neutral grey
  background. Rate alone, and do not discuss single pictures before all three of us are done.
- **Quality** is about the picture itself, not about what it shows: 1 = broken (the picture is
  destroyed: heavy distortion, burned colours or noise), 2 = poor (clear defects that you see at
  once), 3 = acceptable (a normal picture with small defects), 4 = good (defects only when you
  look closely), 5 = clean (no visible defects; natural colours and contrast).
- **Correct** (complex prompts only) is a strict yes or no to one question for each kind of
  prompt, for example "Is the number of objects exactly the number in the prompt?". The five
  questions are in `QUESTIONS` in `rate.py`.

## Tables and figures

When the scores exist (and, for the rating figures, the ratings):

    pip install pandas matplotlib pillow    # once
    python analyze.py                       # reads results/ and ratings/, writes figures/

It writes `summary_by_scale.csv` (the numbers behind every figure), `sweet_spots.csv`, the
figures as PDF and PNG, two image grids per model, and `agreement.json` (how well the raters
agree). It runs in seconds, so run it again whenever a new ratings file arrives. Only raters
who rated every image of seeds 0 and 1 are used; the others are named and left out.

Three rules were fixed before any result existed, so that we cannot choose them to fit:

- **Sweet spot of alignment:** the smallest scale that reaches 95 % of the rise of the mean
  CLIPScore from `w = 1` to its best value.
- **Best quality:** the scale with the highest mean quality rating.
- **Image grids in the report:** the first simple and the first complex prompt of
  `prompts.csv`, with all seeds and scales. Any other example we show is marked as hand-picked.

An average is taken first per prompt and then over the prompts, so every prompt has the same
weight. The band in the figures is the standard error of that average.

## Files

| File | What it is |
|---|---|
| `prompts.csv` | The 10 prompts, with the rule for simple and complex |
| `generate.py` | Generates the images of one model |
| `score.py` | Scores a complete run: alignment, diversity, colour |
| `rate.py`, `rating_page.html` | The blind rating tool: a small local web page |
| `analyze.py` | Makes the tables and figures of the report from the scores and ratings |
| `figures/` | The output of `analyze.py`; commit it when the numbers are final |
| `ratings/` | One file of ratings per rater (made by `rate.py`) |
| `report/` | The report in the course's LaTeX template. `main.tex` is an outline for now. |
| `jobs/` | Cluster jobs, and the procedure for the full run in `jobs/README.md` |
| `tests/` | Tests for `generate.py`, `score.py`, `rate.py`, `analyze.py` and `jobs/push_results.sh` |
| `presentation/` | Slides from the project sharing round (3 Dec). They show an earlier plan: the scale lists are out of date, and `index.html` also has the old prompts. |
| `results/` | Not on `main`. The cluster jobs push it to the `results` branch. |

## Tests

    uv venv .venv
    VIRTUAL_ENV=.venv uv pip install torch==2.14.1 torchvision diffusers==0.43.0 transformers==5.23.0 pillow pandas matplotlib pytest
    .venv/bin/python -m pytest

Run them on a laptop, not on the cluster's login node. They need no GPU and no model download:
the tests replace the real pipeline and the CLIP model with fakes. They cover the file names,
the seeds and scales passed to the pipeline, resuming, the settings check and every number that
`score.py` writes. One extra test runs the real CLIP model; it is skipped unless the model is
already in the local Hugging Face cache. The tests of `jobs/push_results.sh` use a local folder
in place of GitHub (they need `git` and `rsync`). The tests of `rate.py` start its local web
server and talk to it as the rating page does. The tests of `analyze.py` use a small results
folder with numbers that can be checked by hand.
