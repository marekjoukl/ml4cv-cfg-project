"""Tests for score.py. Most of them need no CLIP model and no download.

The results folder is made by the real generate.py with the fake pipeline (tests/fakes.py). The
three CLIP functions of score.py are replaced by fakes that return simple, known vectors, so every
expected number below can be checked by hand. One test at the end runs the real CLIP model; it is
skipped when the model is not in the local Hugging Face cache.

Run from the repo root, in an environment that has torch and diffusers:   pytest
"""
import csv
import json
import sys

import pytest
import torch
from PIL import Image

import score
from fakes import run_generate, write_prompts

E = torch.eye(8)        # eight directions at right angles to each other, each of length 1


def make_results(tmp_path, monkeypatch, *prompt_rows, model="sd15"):
    """A complete results folder (all seeds, all scales) from generate.py and the fake pipeline."""
    prompts = write_prompts(tmp_path / "prompts.csv", *prompt_rows)
    out = tmp_path / "results"
    run_generate(monkeypatch, "--model", model, "--prompts", prompts, "--out", out)
    return prompts, out


def fake_clip(monkeypatch, image_vector, text_vectors):
    """Replace the CLIP functions of score.py.

    image_vector(prompt_id, seed, w) gives the vector of one image; text_vectors maps a prompt
    text to its vector. Returns a list that records every time the model is "loaded".
    """
    loads = []

    def embed_images(model, processor, paths, device, batch_size):
        vectors = []
        for path in paths:
            prompt_id, seed, w = path.stem.split("_")            # for example s1_seed0_w7.5
            vectors.append(image_vector(prompt_id, int(seed[4:]), float(w[1:])))
        return torch.stack(vectors)

    monkeypatch.setattr(score, "load_clip", lambda device: loads.append(device) or ("model", "processor"))
    monkeypatch.setattr(score, "embed_images", embed_images)
    monkeypatch.setattr(score, "embed_texts",
                        lambda model, processor, texts, device: torch.stack([text_vectors[t] for t in texts]))
    return loads


def run_score(monkeypatch, *args):
    """Run score.py as from the command line."""
    monkeypatch.setattr(sys, "argv", ["score.py", *[str(a) for a in args]])
    score.main()


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# Two prompts. Each image points partly along its own prompt and partly along a direction of its
# own seed:   0.6 * prompt + 0.8 * seed  at w = 1,   0.8 * prompt + 0.6 * seed  at every other w.
# So, by hand:  similarity to the own prompt = 0.6 at w = 1 and 0.8 otherwise,
#               similarity to the other prompt = 0,
#               similarity between two seeds = 0.36 at w = 1 and 0.64 otherwise.
TWO_PROMPTS = ("s1,simple,,a photo of a cat", "c1,complex,counting,a photo of two cats")
TWO_TEXTS = {"a photo of a cat": E[0], "a photo of two cats": E[1]}


def two_prompt_image(prompt_id, seed, w):
    prompt_direction = E[0] if prompt_id == "s1" else E[1]
    a, b = (0.6, 0.8) if w == 1 else (0.8, 0.6)
    return a * prompt_direction + b * E[4 + seed]


# ---------------------------------------------------------------------------------------------
# The three small calculations
# ---------------------------------------------------------------------------------------------

def test_clip_score_is_two_and_a_half_times_the_similarity():
    assert score.clip_score(0.3) == pytest.approx(0.75)


def test_clip_score_is_never_negative():
    assert score.clip_score(-0.2) == 0.0


def test_identical_vectors_have_no_diversity():
    assert score.mean_pairwise_distance(torch.stack([E[0], E[0], E[0]])) == pytest.approx(0.0)


def test_vectors_at_right_angles_have_diversity_one():
    assert score.mean_pairwise_distance(torch.stack([E[0], E[1], E[2], E[3]])) == pytest.approx(1.0)


def test_diversity_is_the_mean_over_all_pairs():
    # similarities of the three pairs: 1 (same vector), 0 and 0  ->  distances 0, 1, 1  ->  mean 2/3
    assert score.mean_pairwise_distance(torch.stack([E[0], E[0], E[1]])) == pytest.approx(2 / 3)


def test_diversity_needs_at_least_two_images():
    with pytest.raises(ValueError):
        score.mean_pairwise_distance(torch.stack([E[0]]))


def test_a_pure_red_image_is_fully_saturated_and_has_no_contrast():
    saturation, contrast = score.colour_stats(Image.new("RGB", (4, 4), (255, 0, 0)))
    assert saturation == pytest.approx(1.0)
    assert contrast == pytest.approx(0.0)


def test_a_grey_image_has_no_saturation():
    saturation, _ = score.colour_stats(Image.new("RGB", (4, 4), (128, 128, 128)))
    assert saturation == pytest.approx(0.0)


def test_half_black_half_white_has_contrast_one_half():
    image = Image.new("RGB", (4, 4), "black")
    image.paste("white", (0, 0, 2, 4))                        # left half white
    saturation, contrast = score.colour_stats(image)
    assert saturation == pytest.approx(0.0)
    assert contrast == pytest.approx(0.5)


def test_saturation_is_the_mean_over_the_pixels():
    image = Image.new("RGB", (4, 4), (128, 128, 128))
    image.paste((255, 0, 0), (0, 0, 2, 4))                    # left half pure red, right half grey
    saturation, _ = score.colour_stats(image)
    assert saturation == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------
# scores.csv, diversity.csv and score_config.json
# ---------------------------------------------------------------------------------------------

def test_scores_csv_has_one_row_per_image(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, *TWO_PROMPTS)
    fake_clip(monkeypatch, two_prompt_image, TWO_TEXTS)

    run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    rows = read_csv(out / "scores.csv")
    assert len(rows) == 2 * 4 * 9                             # prompts x seeds x scales
    assert sorted(row["file"] for row in rows) == sorted(f"images/{p.name}" for p in (out / "images").iterdir())


def test_scores_csv_row_of_an_image_without_guidance(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, *TWO_PROMPTS)
    fake_clip(monkeypatch, two_prompt_image, TWO_TEXTS)

    run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    (row,) = [r for r in read_csv(out / "scores.csv") if r["file"] == "images/s1_seed0_w1.png"]
    assert (row["model"], row["prompt_id"], row["category"], row["challenge"]) == ("sd15", "s1", "simple", "")
    assert (row["prompt"], row["seed"], row["w"]) == ("a photo of a cat", "0", "1.0")
    assert float(row["clip_similarity"]) == pytest.approx(0.6)
    assert float(row["clip_score"]) == pytest.approx(1.5)
    assert float(row["clip_similarity_other"]) == pytest.approx(0.0)
    # the fake pipeline made this image in one colour, RGB (20, 10, 128): saturation (128 - 10) / 128 = 0.92
    assert float(row["saturation"]) == pytest.approx(0.92, abs=0.01)
    assert float(row["contrast"]) == pytest.approx(0.0)


def test_scores_csv_row_of_an_image_with_guidance(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, *TWO_PROMPTS)
    fake_clip(monkeypatch, two_prompt_image, TWO_TEXTS)

    run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    (row,) = [r for r in read_csv(out / "scores.csv") if r["file"] == "images/c1_seed3_w7.5.png"]
    assert (row["prompt_id"], row["category"], row["challenge"], row["seed"], row["w"]) == ("c1", "complex", "counting", "3", "7.5")
    assert float(row["clip_similarity"]) == pytest.approx(0.8)
    assert float(row["clip_score"]) == pytest.approx(2.0)


def test_similarity_to_the_other_prompts_is_their_mean(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, "p0,simple,,zero", "p1,simple,,one", "p2,simple,,two")
    # every image: 0.8 along its own prompt and 0.6 along the next prompt -> others are 0.6 and 0 -> mean 0.3
    fake_clip(monkeypatch,
              lambda prompt_id, seed, w: 0.8 * E[int(prompt_id[1])] + 0.6 * E[(int(prompt_id[1]) + 1) % 3],
              {"zero": E[0], "one": E[1], "two": E[2]})

    run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    rows = read_csv(out / "scores.csv")
    assert [float(r["clip_similarity"]) for r in rows] == [pytest.approx(0.8)] * 108       # 3 prompts x 36 images
    assert [float(r["clip_similarity_other"]) for r in rows] == [pytest.approx(0.3)] * 108


def test_diversity_csv_has_one_row_per_prompt_and_scale(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, *TWO_PROMPTS)
    fake_clip(monkeypatch, two_prompt_image, TWO_TEXTS)

    run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    rows = read_csv(out / "diversity.csv")
    assert [(r["prompt_id"], r["w"]) for r in rows] == [
        (prompt_id, w) for prompt_id in ("s1", "c1") for w in ("1.0", "2.0", "3.0", "4.0", "5.0", "7.5", "10.0", "15.0", "20.0")]
    assert (rows[0]["model"], rows[0]["category"], rows[0]["challenge"]) == ("sd15", "simple", "")
    # two seeds share only the prompt part: similarity 0.6 * 0.6 = 0.36 at w = 1, 0.8 * 0.8 = 0.64 otherwise
    assert [float(r["diversity"]) for r in rows if r["w"] == "1.0"] == [pytest.approx(0.64)] * 2
    assert [float(r["diversity"]) for r in rows if r["w"] != "1.0"] == [pytest.approx(0.36)] * 16


def test_score_config_records_the_model_and_the_sanity_check(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, *TWO_PROMPTS)
    fake_clip(monkeypatch, two_prompt_image, TWO_TEXTS)

    run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    config = json.loads((out / "score_config.json").read_text())
    assert config["clip_model"] == "openai/clip-vit-base-patch32"
    assert config["images"] == 72
    # per prompt: 4 images at 0.6 and 32 images at 0.8  ->  (4 * 0.6 + 32 * 0.8) / 36 = 0.7778
    assert config["mean_similarity_own_prompt"] == pytest.approx(0.7778, abs=1e-4)
    assert config["mean_similarity_other_prompts"] == pytest.approx(0.0, abs=1e-4)


# ---------------------------------------------------------------------------------------------
# Scoring refuses a results folder that is not the complete, current experiment
# ---------------------------------------------------------------------------------------------

def test_scoring_stops_if_an_image_is_missing(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, *TWO_PROMPTS)
    loads = fake_clip(monkeypatch, two_prompt_image, TWO_TEXTS)
    (out / "images" / "s1_seed2_w10.png").unlink()

    with pytest.raises(SystemExit) as stop:
        run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    assert "s1_seed2_w10.png" in str(stop.value)
    assert loads == []                                        # stops before the CLIP model is loaded
    assert not (out / "scores.csv").exists()


def test_scoring_stops_if_the_images_were_made_from_another_prompt(tmp_path, monkeypatch, pipe):
    _, out = make_results(tmp_path, monkeypatch, *TWO_PROMPTS)
    # the same two ids, but s1 now has another text than the one its images were made from
    new_prompts = write_prompts(tmp_path / "new.csv", "s1,simple,,a photo of a dog", TWO_PROMPTS[1])
    loads = fake_clip(monkeypatch, two_prompt_image, {"a photo of a dog": E[0], "a photo of two cats": E[1]})

    with pytest.raises(SystemExit) as stop:
        run_score(monkeypatch, "--model", "sd15", "--prompts", new_prompts, "--out", out)

    assert "36 were made with other settings" in str(stop.value)     # all 36 images of s1, none of c1
    assert loads == []
    assert not (out / "scores.csv").exists()


def test_scoring_stops_if_the_folder_holds_images_that_are_not_part_of_the_run(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, *TWO_PROMPTS)
    loads = fake_clip(monkeypatch, two_prompt_image, TWO_TEXTS)
    Image.new("RGB", (8, 8)).save(out / "images" / "s1_seed0_w7.png")      # w = 7 is not one of the scales

    with pytest.raises(SystemExit) as stop:
        run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    assert "s1_seed0_w7.png" in str(stop.value)
    assert loads == []
    assert not (out / "scores.csv").exists()


def test_scoring_needs_at_least_two_prompts(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, "s1,simple,,a photo of a cat")
    fake_clip(monkeypatch, lambda prompt_id, seed, w: E[0], {"a photo of a cat": E[0]})

    with pytest.raises(SystemExit) as stop:
        run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    assert "two prompts" in str(stop.value)                   # not a confusing "sanity check failed"
    assert not (out / "scores.csv").exists()


def test_scoring_stops_if_images_do_not_match_their_own_prompt_better_than_the_others(tmp_path, monkeypatch, pipe):
    prompts, out = make_results(tmp_path, monkeypatch, *TWO_PROMPTS)
    # every image: 0.6 along its own prompt but 0.8 along the other prompt: the metric must be broken
    fake_clip(monkeypatch,
              lambda prompt_id, seed, w: 0.6 * E[0 if prompt_id == "s1" else 1] + 0.8 * E[1 if prompt_id == "s1" else 0],
              TWO_TEXTS)

    with pytest.raises(SystemExit) as stop:
        run_score(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out)

    assert "sanity" in str(stop.value).lower()


# ---------------------------------------------------------------------------------------------
# The real CLIP model (skipped when it is not in the local Hugging Face cache)
# ---------------------------------------------------------------------------------------------

def clip_is_cached():
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(score.CLIP_ID, "config.json"), str)


@pytest.mark.skipif(not clip_is_cached(), reason="the CLIP model is not in the local Hugging Face cache")
def test_real_clip_matches_each_colour_to_its_text(tmp_path):
    paths = []
    for name, rgb in [("red", (255, 0, 0)), ("green", (0, 255, 0)), ("blue", (0, 0, 255))]:
        paths.append(tmp_path / f"{name}.png")
        Image.new("RGB", (224, 224), rgb).save(paths[-1])
    model, processor = score.load_clip("cpu")

    images = score.embed_images(model, processor, paths, "cpu", batch_size=2)       # two batches: 2 + 1
    texts = score.embed_texts(model, processor, ["a red image", "a green image", "a blue image"], "cpu")

    assert (images @ texts.T).argmax(dim=1).tolist() == [0, 1, 2]
    assert torch.allclose(images.norm(dim=1), torch.ones(3), atol=1e-5)             # vectors of length 1,
    assert torch.allclose(texts.norm(dim=1), torch.ones(3), atol=1e-5)              # so a dot product is a cosine
    one_by_one = score.embed_images(model, processor, paths, "cpu", batch_size=1)
    assert torch.allclose(images, one_by_one, atol=1e-4)                            # batching does not change the result
