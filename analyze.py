"""Turn the scores and the ratings into the tables and figures of the report.

    python analyze.py          # reads results/ and ratings/, writes figures/

Reads   results/<model>/scores.csv, diversity.csv and the images   (made by score.py)
        ratings/<name>.csv                                           (made by rate.py)
Writes  figures/summary_by_scale.csv       the numbers behind the figures: one row per model and scale
        figures/sweet_spots.csv            the best scale of each model, by the rules below
        figures/measures.pdf and .png      every measure against the guidance scale, both models
        figures/simple_complex.pdf, .png   alignment of the simple and of the complex prompts
        figures/per_prompt.pdf, .png       alignment of every single prompt
        figures/correct_by_challenge.pdf, .png   share of correct images for each kind of complex prompt
        figures/grid_<model>_<prompt>.jpg  the images of two prompts: one row per seed, one column per scale
        figures/agreement.json             how well the raters agree

How an average is made: first per prompt (over its seeds, and over the raters), then over the
prompts. So every prompt has the same weight. The band in the figures is the standard error of
that last average. The ratings cover seeds 0 and 1 only (RATED_SEEDS in rate.py); the scores cover
all four seeds. Only raters who rated every image of seeds 0 and 1 are used; the others are named
and left out.

Rules that were fixed before the results existed:
  - sweet spot of alignment: the smallest scale that reaches 95 % of the rise of the mean CLIPScore
    from w = 1 to its best value
  - best quality: the scale with the highest mean quality rating (the smaller one if two are equal)
  - the grids show the first simple and the first complex prompt of prompts.csv, with all seeds

Needs pandas, matplotlib and Pillow. No torch, no GPU.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                           # draw into files; no window is opened
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter
from PIL import Image

from rate import RATED_SEEDS                     # the seeds whose images the group rates

MODELS = ["sd15", "zimage"]
NAMES = {"sd15": "Stable Diffusion 1.5", "zimage": "Z-Image"}
# Two colours that stay different for colour-blind readers; the marker shape repeats the difference.
COLOURS = {"sd15": "#257de0", "zimage": "#f47230"}
MARKERS = {"sd15": "o", "zimage": "s"}
RISE_SHARE = 0.95                               # the sweet spot rule, see above
LABELLED_SCALES = {1, 2, 3, 5, 10, 20}          # every scale gets a tick; these also get a number (no overlap)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
    "text.color": "#191919", "axes.labelcolor": "#191919", "xtick.color": "#191919", "ytick.color": "#191919",
    "axes.edgecolor": "#b3b3b3", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.8,
    "pdf.fonttype": 42,                         # real fonts in the PDF, as publishers ask
})


# ---------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------

def load_table(results, models, name):
    """results/<model>/<name> of all models as one table."""
    tables = []
    for model in models:
        path = Path(results) / model / name
        if not path.exists():
            raise SystemExit(f"{path} is missing. Run score.py for {model} first.")
        tables.append(pd.read_csv(path, keep_default_na=False))      # an empty cell stays "", not "missing"
    return pd.concat(tables, ignore_index=True)


def load_scores(results, models):
    return load_table(results, models, "scores.csv")


def load_ratings(folder, scores):
    """The ratings of every rater who rated all images of RATED_SEEDS, with the prompt and scale of each image.

    Returns the table and a list of (name, number of ratings) for the raters who are not finished.
    """
    rated_set = scores[scores["seed"].isin(RATED_SEEDS)]
    expected = set(zip(rated_set["model"], rated_set["file"]))
    tables, skipped = [], []
    for path in sorted(Path(folder).glob("*.csv")):
        table = pd.read_csv(path, keep_default_na=False)
        rated = list(zip(table["model"], table["file"]))
        if len(set(rated)) != len(rated) or not set(rated) <= expected:
            seeds = " and ".join(str(seed) for seed in RATED_SEEDS)
            raise SystemExit(f"{path} has a rating for an image that is not one of the scored images of seeds {seeds}, "
                             f"or two ratings for one image.")
        if set(rated) == expected:
            tables.append(table[["rater", "model", "file", "quality", "correct"]])
        else:
            skipped.append((path.stem, len(table)))
    ratings = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(
        columns=["rater", "model", "file", "quality", "correct"])
    # the scale is not trusted from the ratings file: it comes from the scores, by model and file
    about = scores[["model", "file", "prompt_id", "category", "challenge", "seed", "w"]]
    return ratings.merge(about, on=["model", "file"]), skipped


# ---------------------------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------------------------

def mean_by_scale(table, value, unit="prompt_id"):
    """Mean and standard error of one column for each model and scale.

    First one value per unit (per prompt: the mean over its seeds), then the mean over the units,
    so every prompt counts the same. For a table of one prompt, use unit="seed".
    """
    per_unit = table.groupby(["model", "w", unit], as_index=False)[value].mean()
    groups = per_unit.groupby(["model", "w"])[value]
    return pd.DataFrame({"mean": groups.mean(), "sem": groups.sem()}).reset_index()


def sweet_spot(means):
    """The smallest scale that reaches RISE_SHARE of the rise from w = 1 to the best value.

    means: the mean of a measure, indexed by the scale.
    """
    means = means.sort_index()
    start, best = means.iloc[0], means.max()
    needed = start + RISE_SHARE * (best - start)
    return float(means[means >= needed - 1e-9].index[0])       # 1e-9: 0.6 + 0.19 is not exactly 0.79 in a computer


def per_image(ratings, value):
    """The mean over the raters, for every image."""
    return ratings.groupby(["model", "file", "prompt_id", "category", "challenge", "seed", "w"], as_index=False)[value].mean()


def correct_answers(ratings):
    """The yes/no answers for the complex prompts as 1 and 0, averaged over the raters per image."""
    answers = ratings[ratings["category"] == "complex"].copy()
    answers["correct"] = (answers["correct"] == "yes").astype(float)
    return per_image(answers, "correct")


def agreement(ratings):
    """How well the raters agree, as the mean over all pairs of raters."""
    raters = sorted(ratings["rater"].unique())
    pairs = [(a, b) for i, a in enumerate(raters) for b in raters[i + 1:]]
    quality = ratings.pivot(index=["model", "file"], columns="rater", values="quality").astype(float)
    answers = ratings[ratings["category"] == "complex"].pivot(index=["model", "file"], columns="rater", values="correct")

    def mean_over_pairs(function):
        value = sum(function(a, b) for a, b in pairs) / len(pairs)
        return None if pd.isna(value) else round(float(value), 4)

    return {
        "raters": len(raters),
        # mean distance between two raters' quality scores for the same image, in points of the 1-5 scale
        "quality_mean_difference": mean_over_pairs(lambda a, b: (quality[a] - quality[b]).abs().mean()),
        # Spearman's rank correlation: do two raters put the images in the same order? (1 = the same order)
        "quality_rank_correlation": mean_over_pairs(lambda a, b: quality[a].rank().corr(quality[b].rank())),
        # share of complex images for which two raters gave the same yes or no
        "correct_same_answer": mean_over_pairs(lambda a, b: (answers[a] == answers[b]).mean()),
    }


def summary_table(scores, diversity, ratings):
    """One row per model and scale, one column per measure."""
    def column(table, value, name):
        return mean_by_scale(table, value)[["model", "w", "mean"]].rename(columns={"mean": name})

    columns = [
        column(scores, "clip_score", "clip_score"),
        column(scores[scores["category"] == "simple"], "clip_score", "clip_score_simple"),
        column(scores[scores["category"] == "complex"], "clip_score", "clip_score_complex"),
        column(scores, "clip_similarity", "similarity_own_prompt"),
        column(scores, "clip_similarity_other", "similarity_other_prompts"),
        column(diversity, "diversity", "diversity"),
        column(scores, "saturation", "saturation"),
        column(scores, "contrast", "contrast"),
    ]
    if len(ratings):
        columns.append(column(per_image(ratings, "quality"), "quality", "quality"))
        columns.append(column(correct_answers(ratings), "correct", "correct"))
    summary = columns[0]
    for more in columns[1:]:
        summary = summary.merge(more, on=["model", "w"], how="left")
    return summary.round(4)


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

def draw_lines(ax, table, scales, models, label=True, **style):
    """One line per model: the mean against the scale, with a band of one standard error."""
    for model in models:
        rows = table[table["model"] == model].sort_values("w")
        ax.plot(rows["w"], rows["mean"], color=COLOURS[model], marker=MARKERS[model],
                label=NAMES.get(model, model) if label else None, **style)
        ax.fill_between(rows["w"], rows["mean"] - rows["sem"], rows["mean"] + rows["sem"],
                        color=COLOURS[model], alpha=0.15, linewidth=0)
    ax.set_xscale("log")                                         # the scales 1, 2, 3 ... 20 are then spread evenly
    ax.set_xticks(scales, [f"{w:g}" if w in LABELLED_SCALES else "" for w in scales])
    ax.minorticks_off()


def as_share(ax):
    """A y axis for a share: from 0 % to 100 %."""
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")         # for the report
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=200)    # to look at
    plt.close(fig)


def figure_measures(out, scores, diversity, ratings, models):
    """Small panels, three in a row: one measure each, the same two lines in every panel.

    The figure is as wide as the text of a two-column IEEE page (7.16 inches), so LaTeX does not
    shrink it and the text stays readable.
    """
    panels = [(mean_by_scale(scores, "clip_score"), "CLIPScore (alignment)"),
              (mean_by_scale(diversity, "diversity"), "Diversity between seeds"),
              (mean_by_scale(scores, "saturation"), "Colour saturation")]
    if len(ratings):
        panels.append((mean_by_scale(per_image(ratings, "quality"), "quality"), "Rated quality (1 to 5)"))
        panels.append((mean_by_scale(correct_answers(ratings), "correct"), "Correct images (complex prompts)"))
    scales = sorted(scores["w"].unique())
    columns = 3
    rows = -(-len(panels) // columns)                            # rounded up
    fig, axes = plt.subplots(rows, columns, figsize=(7.16, 2.0 * rows), squeeze=False)
    for ax, (table, title) in zip(axes.flat, panels):
        draw_lines(ax, table, scales, models)
        ax.set_title(title, loc="left")
        ax.set_xlabel("guidance scale w")
        if title.startswith("Rated quality"):
            ax.set_ylim(0.9, 5.1)                                 # the whole rating scale
        if title.startswith("Correct images"):
            as_share(ax)
    handles, labels = axes[0][0].get_legend_handles_labels()
    free = axes.flat[len(panels):]
    for ax in free:
        ax.axis("off")
    if len(free):                                                 # the legend goes into the empty place
        free[0].legend(handles, labels, loc="center", frameon=False)
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(models), frameon=False)
    fig.tight_layout()
    save(fig, out, "measures")


def figure_simple_complex(out, scores, models):
    """One panel per model: the simple prompts (solid line) and the complex prompts (dashed line)."""
    scales = sorted(scores["w"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models), 2.1), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        for category, line in (("simple", "-"), ("complex", "--")):
            table = mean_by_scale(scores[(scores["model"] == model) & (scores["category"] == category)], "clip_score")
            draw_lines(ax, table, scales, [model], label=False, linestyle=line)
            ax.plot([], [], color=COLOURS[model], marker=MARKERS[model], linestyle=line, label=category)
        ax.set_title(NAMES.get(model, model), loc="left")
        ax.set_xlabel("guidance scale w")
        ax.legend(frameon=False, loc="lower right")
    axes[0][0].set_ylabel("CLIPScore")
    fig.tight_layout()
    save(fig, out, "simple_complex")


def figure_small_panels(out, name, table, value, group, titles, ylabel, models, share=False, columns=5):
    """One small panel per prompt, or per kind of complex prompt, with one line per model.

    Each panel holds one prompt, so its band is the standard error over the seeds.
    """
    scales = sorted(table["w"].unique())
    keys = list(titles)
    rows = -(-len(keys) // columns)                              # rounded up
    fig, axes = plt.subplots(rows, columns, figsize=(1.45 * columns, 1.5 * rows + 0.2), sharex=True, sharey=True, squeeze=False)
    for ax, key in zip(axes.flat, keys):
        draw_lines(ax, mean_by_scale(table[table[group] == key], value, unit="seed"), scales, models)
        ax.set_title(titles[key], loc="left", fontsize=7)
        ax.tick_params(labelsize=6)
        if share:
            as_share(ax)
    for ax in axes.flat[len(keys):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(models), frameon=False)
    fig.supxlabel("guidance scale w", fontsize=8)
    fig.supylabel(ylabel, fontsize=8)
    fig.tight_layout()
    save(fig, out, name)


def figure_grid(out, scores, model, prompt_id, results, thumb=192):
    """The images of one prompt and one model: one row per seed, one column per scale."""
    rows = scores[(scores["model"] == model) & (scores["prompt_id"] == prompt_id)]
    seeds, scales = sorted(rows["seed"].unique()), sorted(rows["w"].unique())
    fig, axes = plt.subplots(len(seeds), len(scales), figsize=(0.8 * len(scales) + 0.3, 0.8 * len(seeds) + 0.25), squeeze=False)
    for r, seed in enumerate(seeds):
        for c, w in enumerate(scales):
            ax = axes[r][c]
            file = rows[(rows["seed"] == seed) & (rows["w"] == w)]["file"].iloc[0]
            ax.imshow(Image.open(Path(results) / model / file).convert("RGB").resize((thumb, thumb)))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(False)
            if r == 0:
                ax.set_title(f"w = {w:g}" if c == 0 else f"{w:g}", fontsize=7, pad=2)
            if c == 0:
                ax.set_ylabel(f"seed {seed}", fontsize=7)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    fig.savefig(out / f"grid_{model}_{prompt_id}.jpg", bbox_inches="tight", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results", help="folder with <model>/scores.csv, diversity.csv and the images")
    p.add_argument("--ratings", default="ratings", help="folder with the ratings files")
    p.add_argument("--out", default="figures", help="folder for the tables and figures")
    p.add_argument("--models", nargs="+", default=MODELS)
    args = p.parse_args()

    scores = load_scores(args.results, args.models)
    diversity = load_table(args.results, args.models, "diversity.csv")
    ratings, skipped = load_ratings(args.ratings, scores)
    raters = sorted(ratings["rater"].unique())
    print(f"{len(scores)} scored images; complete ratings from {len(raters)} rater(s): {', '.join(raters) or 'none'}")
    for name, count in skipped:
        print(f"  left out: {name} has rated {count} of {len(scores)} images")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = summary_table(scores, diversity, ratings)
    summary.to_csv(out / "summary_by_scale.csv", index=False)

    spots = []
    for model in args.models:
        of_model = summary[summary["model"] == model].set_index("w")
        spot = {"model": model, "alignment_w": sweet_spot(of_model["clip_score"])}
        if len(ratings):
            spot["best_quality_w"] = float(of_model["quality"].sort_index().idxmax())
        spots.append(spot)
    pd.DataFrame(spots).to_csv(out / "sweet_spots.csv", index=False)

    figure_measures(out, scores, diversity, ratings, args.models)
    figure_simple_complex(out, scores, args.models)
    prompts = scores.drop_duplicates("prompt_id")
    # panel titles: the id and the kind of complex prompt, or for a simple prompt its (short) text
    titles = {row.prompt_id: f"{row.prompt_id}: {row.challenge or row.prompt.removeprefix('a photo of ')}"
              for row in prompts.itertuples()}
    figure_small_panels(out, "per_prompt", scores, "clip_score", "prompt_id", titles, "CLIPScore", args.models)
    if len(ratings):
        correct = correct_answers(ratings)
        challenges = prompts[prompts["category"] == "complex"]["challenge"].unique()
        figure_small_panels(out, "correct_by_challenge", correct, "correct", "challenge",
                            {challenge: challenge for challenge in challenges}, "correct images", args.models, share=True)
    if len(raters) >= 2:
        (out / "agreement.json").write_text(json.dumps(agreement(ratings), indent=2))

    # the grids: the first simple and the first complex prompt, as fixed before the results
    for category in ("simple", "complex"):
        of_category = prompts[prompts["category"] == category]["prompt_id"]
        for model in args.models if len(of_category) else []:
            figure_grid(out, scores, model, of_category.iloc[0], args.results)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
