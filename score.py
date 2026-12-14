"""Score the generated images of one model: text-image alignment, diversity, colour.

    python score.py --model sd15        # reads results/sd15/images, writes the files below

Outputs go to results/<model>/:
    scores.csv          one row per image: CLIP similarity to its own prompt, CLIPScore, mean
                        similarity to the other prompts, colour saturation, contrast
    diversity.csv       one row per prompt and scale: how different the seeds' images are
    score_config.json   what was used (CLIP model, library versions) and the sanity check

The script scores only a complete run: every image of prompts.csv x SEEDS x SCALES (generate.py)
must exist, with the experiment's settings stored inside it. Otherwise it stops.

Alignment: CLIP turns an image and a text into two vectors. The cosine of the angle between them
is high when the image shows what the text says. CLIPScore = 2.5 * max(cosine, 0), as defined by
Hessel et al., "CLIPScore: A Reference-free Evaluation Metric for Image Captioning", EMNLP 2021.

Diversity: for each prompt and scale, the mean of (1 - cosine) between the CLIP image vectors of
the different seeds. Sanity check: on average, an image must be more similar to its own prompt
than to the other prompts; if not, the script ends with an error.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image

import generate                                 # the prompts, seeds, scales and file names of the experiment

CLIP_ID = "openai/clip-vit-base-patch32"       # ViT-B/32: the CLIP model that CLIPScore was defined with

SCORE_FIELDS = [
    "model", "prompt_id", "category", "challenge", "prompt", "seed", "w",
    "clip_similarity", "clip_score", "clip_similarity_other", "saturation", "contrast", "file",
]
DIVERSITY_FIELDS = ["model", "prompt_id", "category", "challenge", "w", "diversity"]


def expected_images(model, prompts, out):
    """One entry per image of the full run of this model, in the order they were generated."""
    cfg = generate.MODELS[model]
    images = []
    for row in prompts:
        for seed in generate.SEEDS:
            for w in generate.SCALES:
                w = float(w)
                images.append({
                    "row": row, "seed": seed, "w": w,
                    "path": out / "images" / generate.image_name(row["id"], seed, w),
                    "settings": generate.image_settings(model, cfg["repo"], row["prompt"], seed, w,
                                                        cfg["steps"], cfg["size"]),
                })
    return images


def check_images(images):
    """Stop if the results folder is not exactly the complete, current experiment.

    Every expected image must exist, and the settings stored inside it (see generate.py) must be
    the settings of the experiment. The folder must hold no other PNG files. So scores can never
    come from a half-finished run, or from a folder that also has images of another run.
    """
    expected = {im["path"] for im in images}
    folder = images[0]["path"].parent
    missing = [im["path"] for im in images if not im["path"].exists()]
    wrong = [im["path"] for im in images
             if im["path"].exists() and generate.stored_settings(im["path"]) != im["settings"]]
    extra = sorted(path for path in folder.glob("*.png") if path not in expected)
    if missing or wrong or extra:
        example = (missing + wrong + extra)[0]
        raise SystemExit(
            f"{folder.parent} is not a complete run with the current settings: "
            f"{len(missing)} of {len(images)} images are missing, {len(wrong)} were made with other "
            f"settings, {len(extra)} other PNG files do not belong to the run. First problem: {example.name}")


def load_clip(device):
    """The CLIP model and its processor (which resizes images and turns text into tokens)."""
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    return model, CLIPProcessor.from_pretrained(CLIP_ID)


def embed_images(model, processor, paths, device, batch_size):
    """One CLIP vector per image file, scaled to length 1. Result: tensor [number of images, 512]."""
    vectors = []
    for start in range(0, len(paths), batch_size):
        batch = [Image.open(path).convert("RGB") for path in paths[start:start + batch_size]]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        with torch.no_grad():
            features = model.get_image_features(**inputs).pooler_output
        vectors.append(torch.nn.functional.normalize(features, dim=-1).cpu())
    return torch.cat(vectors)


def embed_texts(model, processor, texts, device):
    """One CLIP vector per text, scaled to length 1. Result: tensor [number of texts, 512]."""
    inputs = processor(text=texts, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        features = model.get_text_features(**inputs).pooler_output
    return torch.nn.functional.normalize(features, dim=-1).cpu()


def clip_score(similarity):
    """CLIPScore (Hessel et al., 2021) from the cosine similarity of an image and a text."""
    return 2.5 * max(similarity, 0.0)


def mean_pairwise_distance(vectors):
    """Diversity of a group of images: the mean of (1 - cosine similarity) over all pairs.

    vectors has one row per image, and every row has length 1, so the dot product of two rows is
    their cosine similarity. 0 = all images are the same for CLIP; larger = more different.
    """
    n = len(vectors)
    if n < 2:
        raise ValueError("diversity needs at least two images")
    similarity = vectors @ vectors.T                            # n x n; entry (i, j) compares image i with image j
    pairs = torch.triu_indices(n, n, offset=1)                  # every pair once: i < j
    return float((1 - similarity[pairs[0], pairs[1]]).mean())


def colour_stats(image):
    """Two simple numbers for the look of one image, both between 0 and 1.

    saturation: mean colour saturation of the pixels (0 = grey, 1 = pure colours)
    contrast:   standard deviation of the pixel brightness (0 = one flat brightness)
    Images made with a very high guidance scale tend to be oversaturated and to have harsh contrast.
    """
    saturation = np.asarray(image.convert("HSV"))[:, :, 1].mean() / 255
    contrast = np.asarray(image.convert("L")).std() / 255
    return float(saturation), float(contrast)


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=generate.MODELS, required=True)
    p.add_argument("--prompts", default="prompts.csv")
    p.add_argument("--out", help="results folder of the model (default: results/<model>)")
    p.add_argument("--batch-size", type=int, default=32, help="images per CLIP call")
    args = p.parse_args()

    out = Path(args.out or f"results/{args.model}")
    prompts = generate.read_prompts(args.prompts)
    images = expected_images(args.model, prompts, out)
    check_images(images)                        # before the CLIP model is loaded
    if len(prompts) < 2:
        raise SystemExit("scoring needs at least two prompts: each image is also compared with the other prompts")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{args.model}: {len(images)} images, {CLIP_ID} on {device}", flush=True)
    model, processor = load_clip(device)
    image_vectors = embed_images(model, processor, [im["path"] for im in images], device, args.batch_size)
    text_vectors = embed_texts(model, processor, [row["prompt"] for row in prompts], device)

    # All vectors have length 1, so a dot product is a cosine similarity.
    # similarity[i, j] compares image i with prompt j (prompts in the order of prompts.csv).
    similarity = image_vectors @ text_vectors.T
    column = {row["id"]: j for j, row in enumerate(prompts)}
    own = torch.tensor([column[im["row"]["id"]] for im in images])
    own_similarity = similarity[torch.arange(len(images)), own]
    # mean over the other prompts = (sum of the row - the own entry) / (number of other prompts)
    other_similarity = (similarity.sum(dim=1) - own_similarity) / (len(prompts) - 1)

    score_rows = []
    for i, im in enumerate(images):
        row = im["row"]
        saturation, contrast = colour_stats(Image.open(im["path"]))
        score_rows.append({
            "model": args.model, "prompt_id": row["id"], "category": row["category"],
            "challenge": row["challenge"], "prompt": row["prompt"], "seed": im["seed"], "w": im["w"],
            "clip_similarity": round(float(own_similarity[i]), 4),
            "clip_score": round(clip_score(float(own_similarity[i])), 4),
            "clip_similarity_other": round(float(other_similarity[i]), 4),
            "saturation": round(saturation, 4), "contrast": round(contrast, 4),
            "file": f"images/{im['path'].name}",
        })
    write_csv(out / "scores.csv", SCORE_FIELDS, score_rows)

    # diversity: for each prompt and scale, compare the images of the different seeds with each other
    diversity_rows = []
    for row in prompts:
        for w in [float(w) for w in generate.SCALES]:
            group = [i for i, im in enumerate(images) if im["row"]["id"] == row["id"] and im["w"] == w]
            diversity_rows.append({
                "model": args.model, "prompt_id": row["id"], "category": row["category"],
                "challenge": row["challenge"], "w": w,
                "diversity": round(mean_pairwise_distance(image_vectors[group]), 4),
            })
    write_csv(out / "diversity.csv", DIVERSITY_FIELDS, diversity_rows)

    # Sanity check of the metric: on average, an image must match its own prompt better than the
    # other prompts. If it does not, the scores mean nothing (or the images are not what we think).
    own_mean, other_mean = float(own_similarity.mean()), float(other_similarity.mean())
    passed = own_mean > other_mean
    (out / "score_config.json").write_text(json.dumps({
        "model": args.model, "clip_model": CLIP_ID, "device": device,
        "images": len(images), "prompts": len(prompts),
        "mean_similarity_own_prompt": round(own_mean, 4),
        "mean_similarity_other_prompts": round(other_mean, 4),
        "sanity_check": "passed" if passed else "failed",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }, indent=2))
    print(f"mean similarity to the own prompt {own_mean:.4f}, to the other prompts {other_mean:.4f}", flush=True)
    if not passed:
        raise SystemExit("Sanity check failed: the images do not match their own prompt better than "
                         "the other prompts. Do not use these scores.")
    print(f"done -> {out}/scores.csv, diversity.csv, score_config.json", flush=True)


if __name__ == "__main__":
    main()
