"""Tests for analyze.py. They need pandas, matplotlib and Pillow, but no torch and no GPU.

A small results folder is built by hand: 2 models x 2 prompts x 2 seeds x 2 scales, with scores
chosen so that every expected number below can be checked by hand.

Run from the repo root:   pytest
"""
import csv
import json
import sys

import pandas as pd
import pytest
from PIL import Image

import analyze

PROMPTS = [("s1", "simple", "", "a photo of a dog"), ("c2", "complex", "counting", "a photo of four apples")]
SCORE_FIELDS = ["model", "prompt_id", "category", "challenge", "prompt", "seed", "w",
                "clip_similarity", "clip_score", "clip_similarity_other", "saturation", "contrast", "file"]

# CLIPScore of every image of sd15: (prompt, w) -> the two seeds. Z-Image gets 0.05 more everywhere.
#   by hand, sd15:  s1 at w = 1: mean 0.55     c2 at w = 1: mean 0.35     both prompts: 0.45
#                   s1 at w = 7.5: mean 0.85   c2 at w = 7.5: mean 0.65   both prompts: 0.75
CLIP = {("s1", "1.0"): (0.50, 0.60), ("s1", "7.5"): (0.80, 0.90), ("c2", "1.0"): (0.30, 0.40), ("c2", "7.5"): (0.60, 0.70)}
# diversity of every (prompt, w) of sd15; by hand: mean 0.5 at w = 1 and 0.25 at w = 7.5
DIVERSITY = {("s1", "1.0"): 0.4, ("s1", "7.5"): 0.2, ("c2", "1.0"): 0.6, ("c2", "7.5"): 0.3}


def image_file(prompt_id, seed, w):
    return f"images/{prompt_id}_seed{seed}_w{w.removesuffix('.0')}.png"


def make_results(tmp_path):
    results = tmp_path / "results"
    for model, extra in (("sd15", 0.0), ("zimage", 0.05)):
        (results / model / "images").mkdir(parents=True)
        scores, diversity = [], []
        for prompt_id, category, challenge, prompt in PROMPTS:
            for w in ("1.0", "7.5"):
                diversity.append({"model": model, "prompt_id": prompt_id, "category": category, "challenge": challenge,
                                  "w": w, "diversity": DIVERSITY[prompt_id, w]})
                for seed in (0, 1):
                    name = image_file(prompt_id, seed, w)
                    Image.new("RGB", (16, 16), (200, 40 * seed, 60)).save(results / model / name)
                    clip = CLIP[prompt_id, w][seed] + extra
                    scores.append({"model": model, "prompt_id": prompt_id, "category": category, "challenge": challenge,
                                   "prompt": prompt, "seed": seed, "w": w, "clip_similarity": round(clip / 2.5, 4),
                                   "clip_score": round(clip, 4), "clip_similarity_other": 0.1,
                                   "saturation": 0.3 if w == "1.0" else 0.5, "contrast": 0.2, "file": name})
        for name, fields, rows in (("scores.csv", SCORE_FIELDS, scores),
                                   ("diversity.csv", ["model", "prompt_id", "category", "challenge", "w", "diversity"], diversity)):
            with open(results / model / name, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    return results


def make_ratings(tmp_path, name, quality, correct, only_first=None):
    """One rater's file. quality(w) gives the quality; correct(seed, w) gives yes/no for the complex prompt."""
    folder = tmp_path / "ratings"
    folder.mkdir(exist_ok=True)
    rows = []
    for model in ("sd15", "zimage"):
        for prompt_id, category, _, _ in PROMPTS:
            for w in ("1.0", "7.5"):
                for seed in (0, 1):
                    rows.append({"rater": name, "model": model, "prompt_id": prompt_id, "seed": seed, "w": w,
                                 "quality": quality(w), "correct": correct(seed, w) if category == "complex" else "",
                                 "file": image_file(prompt_id, seed, w)})
    with open(folder / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rater", "model", "prompt_id", "seed", "w", "quality", "correct", "file"])
        writer.writeheader()
        writer.writerows(rows[:only_first])
    return folder


def anna_and_ben(tmp_path):
    """Anna: quality 2 at w = 1 and 4 at w = 7.5; the complex prompt is wrong at w = 1 and right at w = 7.5.
    Ben: one point higher everywhere; at w = 1 he finds seed 1 right, so they disagree on that image."""
    make_ratings(tmp_path, "anna", lambda w: 2 if w == "1.0" else 4, lambda seed, w: "no" if w == "1.0" else "yes")
    return make_ratings(tmp_path, "ben", lambda w: 3 if w == "1.0" else 5,
                        lambda seed, w: "yes" if (w == "7.5" or seed == 1) else "no")


def run(monkeypatch, tmp_path, *extra):
    out = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--results", str(tmp_path / "results"),
                                      "--ratings", str(tmp_path / "ratings"), "--out", str(out), *extra])
    analyze.main()
    return out


# ---------------------------------------------------------------------------------------------
# The calculations
# ---------------------------------------------------------------------------------------------

def test_mean_by_scale_gives_every_prompt_the_same_weight(tmp_path):
    scores = analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"])

    table = analyze.mean_by_scale(scores, "clip_score").set_index(["model", "w"])

    assert table.loc[("sd15", 1.0), "mean"] == pytest.approx(0.45)      # mean of the prompt means 0.55 and 0.35
    assert table.loc[("sd15", 7.5), "mean"] == pytest.approx(0.75)
    assert table.loc[("zimage", 1.0), "mean"] == pytest.approx(0.50)


def test_the_error_is_the_standard_error_over_the_prompts(tmp_path):
    scores = analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"])

    table = analyze.mean_by_scale(scores, "clip_score").set_index(["model", "w"])

    # prompt means 0.55 and 0.35: standard deviation 0.1414, divided by the square root of 2 prompts = 0.1
    assert table.loc[("sd15", 1.0), "sem"] == pytest.approx(0.1)


def test_for_one_prompt_the_error_is_taken_over_its_seeds(tmp_path):
    scores = analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"])
    one_prompt = scores[scores["prompt_id"] == "s1"]

    table = analyze.mean_by_scale(one_prompt, "clip_score", unit="seed").set_index(["model", "w"])

    # seeds 0.50 and 0.60: mean 0.55; standard deviation 0.0707, divided by the square root of 2 seeds = 0.05
    assert table.loc[("sd15", 1.0), "mean"] == pytest.approx(0.55)
    assert table.loc[("sd15", 1.0), "sem"] == pytest.approx(0.05)


def test_the_sweet_spot_is_the_smallest_scale_with_95_percent_of_the_rise():
    means = pd.Series({1.0: 0.60, 2.0: 0.70, 4.0: 0.79, 7.5: 0.80, 10.0: 0.78})

    # rise from w = 1 to the best: 0.20; 95 % of it is reached at 0.79, first at w = 4
    assert analyze.sweet_spot(means) == 4.0


def test_the_sweet_spot_ignores_a_better_value_at_a_larger_scale():
    means = pd.Series({1.0: 0.60, 2.0: 0.795, 4.0: 0.79, 20.0: 0.80})

    assert analyze.sweet_spot(means) == 2.0


def test_a_value_exactly_at_95_percent_of_the_rise_counts():
    # rise from 0.3 to 0.9 is 0.6; 95 % of it is 0.57, so 0.87 is exactly enough.
    # (A computer adds this up to 0.8700000000000001, which must not push the sweet spot to the next scale.)
    means = pd.Series({1.0: 0.3, 2.0: 0.87, 4.0: 0.9})

    assert analyze.sweet_spot(means) == 2.0


def test_without_any_rise_the_sweet_spot_is_no_guidance():
    assert analyze.sweet_spot(pd.Series({1.0: 0.80, 2.0: 0.70, 4.0: 0.60})) == 1.0


# ---------------------------------------------------------------------------------------------
# The ratings
# ---------------------------------------------------------------------------------------------

def test_ratings_of_all_complete_raters_are_used(tmp_path):
    scores = analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"])

    ratings, skipped = analyze.load_ratings(anna_and_ben(tmp_path), scores)

    assert sorted(ratings["rater"].unique()) == ["anna", "ben"]
    assert len(ratings) == 2 * 16                              # 2 raters x 16 images
    assert skipped == []


def with_unrated_seeds(scores):
    """The scores as in the real run, which has 4 seeds: seeds 2 and 3 are scored but not rated."""
    more = []
    for seed in (2, 3):
        rows = scores[scores["seed"] == 0].copy()
        rows["seed"] = seed
        rows["file"] = rows["file"].str.replace("_seed0_", f"_seed{seed}_")
        more.append(rows)
    return pd.concat([scores, *more], ignore_index=True)


def test_a_rater_who_rated_seeds_0_and_1_of_every_image_is_complete(tmp_path):
    scores = with_unrated_seeds(analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"]))

    ratings, skipped = analyze.load_ratings(anna_and_ben(tmp_path), scores)

    assert sorted(ratings["rater"].unique()) == ["anna", "ben"]
    assert len(ratings) == 2 * 16                              # 2 raters x 16 images of seeds 0 and 1
    assert skipped == []


def test_a_rating_for_a_seed_that_is_not_rated_stops_the_analysis(tmp_path):
    scores = with_unrated_seeds(analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"]))
    folder = anna_and_ben(tmp_path)
    path = folder / "anna.csv"
    path.write_text(path.read_text().replace("images/s1_seed0_w1.png", "images/s1_seed2_w1.png"))

    with pytest.raises(SystemExit) as stop:
        analyze.load_ratings(folder, scores)

    assert "anna.csv" in str(stop.value) and "seeds 0 and 1" in str(stop.value)


def test_a_rater_who_is_not_finished_is_left_out_and_named(tmp_path):
    scores = analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"])
    anna_and_ben(tmp_path)
    folder = make_ratings(tmp_path, "carl", lambda w: 3, lambda seed, w: "yes", only_first=5)

    ratings, skipped = analyze.load_ratings(folder, scores)

    assert sorted(ratings["rater"].unique()) == ["anna", "ben"]
    assert skipped == [("carl", 5)]


def test_a_rating_for_an_image_that_was_not_scored_stops_the_analysis(tmp_path):
    scores = analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"])
    folder = anna_and_ben(tmp_path)
    path = folder / "anna.csv"
    path.write_text(path.read_text().replace("images/s1_seed0_w1.png", "images/s1_seed0_w3.png"))

    with pytest.raises(SystemExit) as stop:
        analyze.load_ratings(folder, scores)

    assert "anna.csv" in str(stop.value)


def test_without_a_ratings_folder_there_are_no_ratings(tmp_path):
    scores = analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"])

    ratings, skipped = analyze.load_ratings(tmp_path / "ratings", scores)

    assert len(ratings) == 0 and skipped == []


def test_agreement_of_two_raters(tmp_path):
    scores = analyze.load_scores(make_results(tmp_path), ["sd15", "zimage"])
    ratings, _ = analyze.load_ratings(anna_and_ben(tmp_path), scores)

    result = analyze.agreement(ratings)

    assert result["raters"] == 2
    assert result["quality_mean_difference"] == pytest.approx(1.0)      # Ben is always one point higher
    assert result["quality_rank_correlation"] == pytest.approx(1.0)     # but they order the images the same way
    assert result["correct_same_answer"] == pytest.approx(0.75)         # they disagree on 1 of 4 complex images per model


# ---------------------------------------------------------------------------------------------
# The whole script
# ---------------------------------------------------------------------------------------------

def test_summary_table_has_one_row_per_model_and_scale(tmp_path, monkeypatch):
    make_results(tmp_path)
    anna_and_ben(tmp_path)

    out = run(monkeypatch, tmp_path)

    table = pd.read_csv(out / "summary_by_scale.csv").set_index(["model", "w"])
    assert len(table) == 4
    row = table.loc[("sd15", 1.0)]
    assert row["clip_score"] == pytest.approx(0.45)
    assert row["clip_score_simple"] == pytest.approx(0.55)
    assert row["clip_score_complex"] == pytest.approx(0.35)
    assert row["diversity"] == pytest.approx(0.5)
    assert row["saturation"] == pytest.approx(0.3)
    assert row["quality"] == pytest.approx(2.5)               # Anna 2, Ben 3
    assert row["correct"] == pytest.approx(0.25)              # of 4 answers at w = 1, only Ben's seed 1 is a yes
    assert table.loc[("sd15", 7.5), "correct"] == pytest.approx(1.0)
    assert table.loc[("zimage", 7.5), "clip_score"] == pytest.approx(0.80)


def test_sweet_spots_are_written_for_each_model(tmp_path, monkeypatch):
    make_results(tmp_path)
    anna_and_ben(tmp_path)

    out = run(monkeypatch, tmp_path)

    table = pd.read_csv(out / "sweet_spots.csv").set_index("model")
    assert table.loc["sd15", "alignment_w"] == 7.5            # only two scales here; the rise is reached at 7.5
    assert table.loc["sd15", "best_quality_w"] == 7.5         # quality 4.5 at w = 7.5 against 2.5 at w = 1


def test_figures_and_tables_are_written(tmp_path, monkeypatch):
    make_results(tmp_path)
    anna_and_ben(tmp_path)

    out = run(monkeypatch, tmp_path)

    expected = ["measures.pdf", "measures.png", "simple_complex.pdf", "simple_complex.png", "per_prompt.pdf",
                "per_prompt.png", "correct_by_challenge.pdf", "correct_by_challenge.png",
                "grid_sd15_s1.jpg", "grid_sd15_c2.jpg", "grid_zimage_s1.jpg", "grid_zimage_c2.jpg",
                "summary_by_scale.csv", "sweet_spots.csv", "agreement.json"]
    assert sorted(p.name for p in out.iterdir()) == sorted(expected)
    assert all((out / name).stat().st_size > 0 for name in expected)
    assert json.loads((out / "agreement.json").read_text())["raters"] == 2


def test_without_ratings_the_other_results_are_still_made(tmp_path, monkeypatch):
    make_results(tmp_path)

    out = run(monkeypatch, tmp_path)

    names = {p.name for p in out.iterdir()}
    assert {"measures.pdf", "simple_complex.pdf", "per_prompt.pdf", "summary_by_scale.csv", "sweet_spots.csv"} <= names
    assert "correct_by_challenge.pdf" not in names and "agreement.json" not in names
    table = pd.read_csv(out / "summary_by_scale.csv")
    assert "quality" not in table.columns
    assert "best_quality_w" not in pd.read_csv(out / "sweet_spots.csv").columns


def test_a_grid_shows_seeds_as_rows_and_scales_as_columns(tmp_path, monkeypatch):
    make_results(tmp_path)

    out = run(monkeypatch, tmp_path)

    grid = Image.open(out / "grid_sd15_s1.jpg").convert("RGB")
    assert grid.width > grid.height * 0.9                     # 2 columns and 2 rows here, plus the labels
    # The test images are red, with more green for seed 1. Look inside the right column (3/4 of the
    # width), once in the upper row and once in the lower row: the lower one must be greener.
    x = 3 * grid.width // 4
    upper = grid.getpixel((x, grid.height // 4 + grid.height // 12))
    lower = grid.getpixel((x, 3 * grid.height // 4))
    assert upper[0] > 150 and lower[0] > 150                  # both points are on a red test image, not on white
    assert lower[1] > upper[1] + 15


def test_the_analysis_needs_the_scores(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()

    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, tmp_path)

    assert "scores.csv" in str(stop.value)
