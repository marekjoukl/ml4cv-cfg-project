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
  guidance. Z-Image's pipeline takes `w - 1` as its argument; the code converts.
- **Prompts:** 10 fixed prompts, 5 simple and 5 complex, in `prompts.csv`.
- **Seeds:** 4 fixed seeds, reused for every prompt and scale, so each row of images differs only
  in `w`.
- **Alignment:** cosine similarity between image and prompt from CLIP ViT-B/32.
- **Diversity:** mean pairwise distance between the four seeds' images in CLIP image space.

Per model: 10 prompts × 7 scales × 4 seeds = 280 images.

## Layout

    jobs/        SLURM job files for the ITU HPC cluster
    results/     generated images and tables (not in git)

`prompts.csv`, `generate.py`, `score.py` and `analyze.py` are added as they are written.

## Running on the ITU HPC cluster

Log in from ITU++/eduroam or the VPN: `ssh <itu-username>@hpc.itu.dk`. Everything heavy, including
the install, runs as a job, not on the login node.

    mkdir -p $HOME/tmp
    sbatch jobs/gpu_test.job     # checks that you can get a GPU; output in gpu_test.out
    sbatch jobs/env.job          # installs the Python environment; output in cfg_env.out

The environment is a Python venv at `$HOME/envs/cfg`.
