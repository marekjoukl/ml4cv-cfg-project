"""Generate the image grid for one model: prompts x guidance scales x seeds.

    python generate.py --model zimage            # full run, settings from MODELS, SCALES and SEEDS below
    python generate.py --model sd15 --prompt-ids s1 c1 --seeds 0 --scales 1 7.5   # quick test

Outputs go to results/<model>/:
    images/<prompt_id>_seed<seed>_w<w>.png   one image per combination, with its settings stored inside
    grids/<prompt_id>.png                    rows = seeds, columns = scales (for looking, not scoring)
    generation.csv                           log: one row per generated image (settings, time, peak GPU memory)
    run_config.json                          everything needed to describe the last run in the report

Images that already exist are skipped, so a job that was cut off or bumped from the queue can be
resubmitted and continues where it stopped. An existing image is only reused if the settings stored
inside it are the settings of the current run. If they differ (other prompt text, steps, resolution
or model), the run stops before it generates anything, so one folder never mixes two experiments.

Guidance convention (README): pred = pred_uncond + w * (pred_cond - pred_uncond); w = 1 is no
guidance. SD 1.5 takes w directly. Z-Image computes cond + g * (cond - uncond), i.e. g = w - 1.
"""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import diffusers
import torch
import transformers
from PIL import Image
from PIL.PngImagePlugin import PngInfo

MODELS = {
    "sd15": {
        "repo": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "size": 512,
        "steps": 30,
        "dtype": torch.float16,
        "sampler": "DDIM (eta = 0)",
    },
    "zimage": {
        "repo": "Tongyi-MAI/Z-Image",
        "size": 1024,
        "steps": 30,
        "dtype": torch.bfloat16,
        "sampler": "flow-matching Euler (pipeline default)",
    },
}
# Standard CFG weights w. Both models use the same list, so they can be compared at every scale:
# w = 1 is no guidance, 7.5 is the usual SD 1.5 setting, 15 and 20 are far beyond normal use.
SCALES = [1, 2, 3, 4, 5, 7.5, 10, 15, 20]
SEEDS = [0, 1, 2, 3]

CSV_FIELDS = [
    "model", "prompt_id", "category", "challenge", "prompt", "seed", "w",
    "pipeline_guidance_scale", "steps", "height", "width", "seconds", "peak_mem_gb", "file",
]


def read_prompts(path):
    """prompts.csv, skipping '#' comment lines. Every id must be unique: it names the image files."""
    with open(path, newline="") as f:
        rows = csv.DictReader(line for line in f if not line.lstrip().startswith("#"))
        prompts = [r for r in rows if r["prompt"].strip()]
    ids = [r["id"] for r in prompts]
    twice = sorted({i for i in ids if ids.count(i) > 1})
    if twice:
        raise SystemExit(f"{path}: these prompt ids are used more than once: {twice}")
    return prompts


def pipeline_scale(model, w):
    """Convert the standard CFG weight w to the value the pipeline expects."""
    return w - 1.0 if model == "zimage" else float(w)


def image_name(prompt_id, seed, w):
    """File name of one image, for example c2_seed0_w7.5.png ('g' writes 2.0 as 2)."""
    return f"{prompt_id}_seed{seed}_w{w:g}.png"


def image_settings(model, repo, prompt, seed, w, steps, size):
    """Everything that decides what one image looks like, as one line of text (JSON).

    save_image stores this text inside the PNG file.
    """
    return json.dumps({"model": model, "repo": repo, "prompt": prompt, "seed": seed, "w": w,
                       "pipeline_guidance_scale": pipeline_scale(model, w), "steps": steps, "size": size},
                      sort_keys=True)


def save_image(image, path, settings):
    """Write one PNG file, with the settings text stored inside the file.

    The file is written under a temporary name and then renamed. If the job is killed while
    writing, no half-written file is left under the final name (a resumed run would skip it).
    """
    info = PngInfo()
    info.add_text("settings", settings)
    tmp = path.with_suffix(".tmp.png")
    image.save(tmp, pnginfo=info)
    tmp.replace(path)


def stored_settings(path):
    """The settings text that save_image stored in a PNG file; None if the file has none."""
    try:
        with Image.open(path) as image:
            return image.info.get("settings")
    except OSError:                             # damaged file, for example a copy that was cut off
        return None


def check_existing(settings):
    """Stop the run if an image that already exists was made with other settings.

    settings maps every image file of this run to its settings text. A resumed run skips the
    images that exist. Without this check, a folder that still holds images from an earlier run
    (other prompts, steps, resolution or model) would be mixed into the new results unnoticed.
    """
    wrong = [path for path, text in settings.items() if path.exists() and stored_settings(path) != text]
    if wrong:
        folder = wrong[0].parent.parent
        raise SystemExit(
            f"{len(wrong)} image(s) in {folder} were made with other settings than this run "
            f"(or have no stored settings), for example {wrong[0].name}.\n"
            f"Move or delete {folder}, or write to another folder with --out.")


def load_pipeline(model, repo, device, offload):
    cfg = MODELS[model]
    if model == "sd15":
        from diffusers import DDIMScheduler, StableDiffusionPipeline
        kwargs = {"dtype": cfg["dtype"] if device == "cuda" else torch.float32,
                  # the safety checker blacks out false positives; our prompts are harmless
                  "safety_checker": None, "requires_safety_checker": False}
        if repo == cfg["repo"]:
            kwargs["variant"] = "fp16"          # env.job only downloads the fp16 weights
        pipe = StableDiffusionPipeline.from_pretrained(repo, **kwargs)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    else:
        from diffusers import ZImagePipeline
        pipe = ZImagePipeline.from_pretrained(repo, dtype=cfg["dtype"])

    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(pipe, model, prompt, w, seed, steps, size):
    kwargs = {
        "prompt": prompt,
        "height": size,
        "width": size,
        "num_inference_steps": steps,
        "guidance_scale": pipeline_scale(model, w),
        # CPU generator: the starting noise is identical on every GPU type
        "generator": torch.Generator("cpu").manual_seed(seed),
    }
    if model == "zimage":
        # Plain CFG: do not rescale the guided prediction, and never switch guidance off during
        # the steps. Both are the pipeline's defaults; they are written out to make that visible.
        kwargs["cfg_normalization"] = False
        kwargs["cfg_truncation"] = 1.0
    return pipe(**kwargs).images[0]


def save_grid(paths, rows, cols, out_path, thumb=256):
    grid = Image.new("RGB", (cols * thumb, rows * thumb), "white")
    for i, p in enumerate(paths):
        if p.exists():
            grid.paste(Image.open(p).convert("RGB").resize((thumb, thumb)),
                       ((i % cols) * thumb, (i // cols) * thumb))
    grid.save(out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--prompts", default="prompts.csv")
    p.add_argument("--prompt-ids", nargs="+", help="only these prompt ids (default: all)")
    p.add_argument("--scales", type=float, nargs="+", help="override the default scales (standard w)")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--steps", type=int, help="override the model's number of steps")
    p.add_argument("--size", type=int, help="override the model's resolution")
    p.add_argument("--out", help="output folder (default: results/<model>)")
    p.add_argument("--model-id", help="override the Hugging Face repo (e.g. a tiny test model)")
    p.add_argument("--offload", choices=["auto", "on", "off"], default="auto",
                   help="CPU-offload idle submodels; auto = only Z-Image on GPUs under 40 GB")
    p.add_argument("--no-warmup", action="store_true", help="skip the untimed warm-up image")
    args = p.parse_args()

    cfg = MODELS[args.model]
    scales = [float(w) for w in args.scales or SCALES]      # 1 and 1.0 must give the same settings text
    if min(scales) < 1:
        raise SystemExit("scales are standard CFG weights w and must be >= 1")
    steps = args.steps or cfg["steps"]
    size = args.size or cfg["size"]
    repo = args.model_id or cfg["repo"]
    out = Path(args.out or f"results/{args.model}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "grids").mkdir(exist_ok=True)

    prompts = read_prompts(args.prompts)
    if args.prompt_ids:
        unknown = set(args.prompt_ids) - {r["id"] for r in prompts}
        if unknown:
            raise SystemExit(f"unknown prompt ids: {sorted(unknown)}")
        prompts = [r for r in prompts if r["id"] in args.prompt_ids]

    # the settings text of every image of this run; checked before the model is loaded,
    # so a folder with old images stops the job within seconds
    settings = {out / "images" / image_name(row["id"], seed, w):
                image_settings(args.model, repo, row["prompt"], seed, w, steps, size)
                for row in prompts for seed in args.seeds for w in scales}
    check_existing(settings)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "cpu"
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if device == "cuda" else 0
    offload = device == "cuda" and (
        args.offload == "on" or (args.offload == "auto" and args.model == "zimage" and gpu_gb < 39))
    print(f"{args.model} on {gpu} ({gpu_gb:.0f} GB), offload={offload}", flush=True)

    t0 = time.perf_counter()
    pipe = load_pipeline(args.model, repo, device, offload)
    load_s = time.perf_counter() - t0
    print(f"model loaded in {load_s:.1f}s", flush=True)

    if not args.no_warmup:                      # first call pays one-time GPU setup costs
        generate(pipe, args.model, "warm-up", 4.0, 0, 2, size)

    (out / "run_config.json").write_text(json.dumps({
        "model": args.model, "repo": repo, "scales": scales, "seeds": args.seeds,
        "steps": steps, "size": size, "sampler": cfg["sampler"], "dtype": str(cfg["dtype"]),
        "negative_prompt": "", "guidance_convention": "standard w; Z-Image gets w - 1",
        "generator": "torch.Generator('cpu')", "prompts": prompts,
        "gpu": gpu, "offload": offload, "model_load_seconds": round(load_s, 1),
        "torch": torch.__version__, "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }, indent=2))

    csv_path = out / "generation.csv"
    new_csv = not csv_path.exists()
    total = len(settings)
    n = 0
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_csv:
            writer.writeheader()

        for row in prompts:
            paths = []
            for seed in args.seeds:
                for w in scales:
                    n += 1
                    name = image_name(row["id"], seed, w)
                    path = out / "images" / name
                    paths.append(path)
                    if path.exists():           # made with the same settings (check_existing)
                        print(f"[{n}/{total}] skip {name}", flush=True)
                        continue

                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    t = time.perf_counter()
                    image = generate(pipe, args.model, row["prompt"], w, seed, steps, size)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    secs = time.perf_counter() - t
                    peak = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0

                    save_image(image, path, settings[path])
                    writer.writerow({
                        "model": args.model, "prompt_id": row["id"], "category": row["category"],
                        "challenge": row["challenge"], "prompt": row["prompt"], "seed": seed, "w": w,
                        "pipeline_guidance_scale": pipeline_scale(args.model, w), "steps": steps,
                        "height": size, "width": size, "seconds": round(secs, 2),
                        "peak_mem_gb": round(peak, 2), "file": f"images/{name}",
                    })
                    f.flush()
                    print(f"[{n}/{total}] {name}  {secs:.1f}s  peak {peak:.1f} GB", flush=True)

            save_grid(paths, len(args.seeds), len(scales), out / "grids" / f"{row['id']}.png")

    print(f"done -> {out}", flush=True)


if __name__ == "__main__":
    main()
