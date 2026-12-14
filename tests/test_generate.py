"""Tests for generate.py. They need no GPU and no model download.

The real pipeline (several GB of weights) is replaced by FakePipe, which records how it was
called and returns a small single-colour image. Everything else is the real code: reading the
prompts, the list of images, the file names, resuming, generation.csv and the grids.

Run from the repo root, in an environment that has torch and diffusers:   pytest
"""
import csv
import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

import generate


class FakePipe:
    """Stands in for a diffusers pipeline.

    The colour of the returned image depends on the seed and the guidance scale, so a test can
    tell which image ended up where:  red = 20 + 40 * seed,  green = 10 * guidance scale.
    """

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        seed = kwargs["generator"].initial_seed()
        colour = (20 + 40 * seed, int(10 * kwargs["guidance_scale"]), 128)
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), colour)])


@pytest.fixture
def pipe(monkeypatch):
    """The fake pipeline, put in place of the function that loads the real one."""
    fake = FakePipe()
    monkeypatch.setattr(generate, "load_pipeline", lambda *args, **kwargs: fake)
    return fake


def write_prompts(path, *rows):
    path.write_text("# a comment line\nid,category,challenge,prompt\n" + "".join(row + "\n" for row in rows))
    return path


def run(monkeypatch, *args):
    """Run generate.py as from the command line (without the warm-up image)."""
    monkeypatch.setattr(sys, "argv", ["generate.py", "--no-warmup", *[str(a) for a in args]])
    generate.main()


def image_names(out):
    return sorted(p.name for p in (out / "images").iterdir())


# ---------------------------------------------------------------------------------------------
# What the script already did before the fixes of 2026-12-14 (these tests keep it that way)
# ---------------------------------------------------------------------------------------------

def test_one_image_per_prompt_seed_and_scale(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat", "c1,complex,counting,a photo of two cats")
    out = tmp_path / "out"

    run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out, "--seeds", 0, 1, "--scales", 1, 7.5)

    assert image_names(out) == [
        "c1_seed0_w1.png", "c1_seed0_w7.5.png", "c1_seed1_w1.png", "c1_seed1_w7.5.png",
        "s1_seed0_w1.png", "s1_seed0_w7.5.png", "s1_seed1_w1.png", "s1_seed1_w7.5.png",
    ]
    assert len(pipe.calls) == 8


def test_pipeline_gets_the_prompt_the_seed_and_the_settings(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")

    run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", tmp_path / "out",
        "--seeds", 3, "--scales", 7.5, "--steps", 12, "--size", 64)

    (call,) = pipe.calls
    assert call["prompt"] == "a photo of a cat"
    assert call["guidance_scale"] == 7.5
    assert call["num_inference_steps"] == 12
    assert (call["height"], call["width"]) == (64, 64)
    assert call["generator"].device.type == "cpu"
    assert call["generator"].initial_seed() == 3


def test_z_image_pipeline_gets_w_minus_one(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")

    run(monkeypatch, "--model", "zimage", "--prompts", prompts, "--out", tmp_path / "out",
        "--seeds", 0, "--scales", 1, 5)

    assert [call["guidance_scale"] for call in pipe.calls] == [0.0, 4.0]
    assert all(call["cfg_normalization"] is False for call in pipe.calls)


def test_quoted_prompt_and_comment_lines_are_read_correctly(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", 'c5,complex,text rendering,"a photo of a sign that says ""HELLO"""')

    run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", tmp_path / "out", "--seeds", 0, "--scales", 2)

    assert [call["prompt"] for call in pipe.calls] == ['a photo of a sign that says "HELLO"']


def test_a_second_run_with_the_same_settings_generates_nothing(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")
    args = ["--model", "sd15", "--prompts", prompts, "--out", tmp_path / "out", "--seeds", 0, 1, "--scales", 1, 7.5]
    run(monkeypatch, *args)
    first = {p.name: p.read_bytes() for p in (tmp_path / "out" / "images").iterdir()}

    run(monkeypatch, *args)

    assert len(pipe.calls) == 4
    assert {p.name: p.read_bytes() for p in (tmp_path / "out" / "images").iterdir()} == first


def test_a_resumed_run_generates_only_the_missing_image(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")
    out = tmp_path / "out"
    args = ["--model", "sd15", "--prompts", prompts, "--out", out, "--seeds", 0, 1, "--scales", 1, 7.5]
    run(monkeypatch, *args)
    (out / "images" / "s1_seed1_w7.5.png").unlink()
    pipe.calls.clear()

    run(monkeypatch, *args)

    (call,) = pipe.calls
    assert (call["generator"].initial_seed(), call["guidance_scale"]) == (1, 7.5)
    assert (out / "images" / "s1_seed1_w7.5.png").exists()


def test_generation_csv_has_one_row_per_generated_image(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "c2,complex,counting,a photo of four apples")
    out = tmp_path / "out"

    run(monkeypatch, "--model", "zimage", "--prompts", prompts, "--out", out, "--seeds", 0, "--scales", 1, 7.5)

    with open(out / "generation.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:                      # time and memory differ from run to run
        del row["seconds"], row["peak_mem_gb"]
    same = {"model": "zimage", "prompt_id": "c2", "category": "complex", "challenge": "counting",
            "prompt": "a photo of four apples", "seed": "0", "steps": "30", "height": "1024", "width": "1024"}
    assert rows == [
        {**same, "w": "1.0", "pipeline_guidance_scale": "0.0", "file": "images/c2_seed0_w1.png"},
        {**same, "w": "7.5", "pipeline_guidance_scale": "6.5", "file": "images/c2_seed0_w7.5.png"},
    ]


def test_grid_rows_are_seeds_and_columns_are_scales(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")
    out = tmp_path / "out"

    run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out, "--seeds", 0, 1, "--scales", 1, 2, 4)

    grid = Image.open(out / "grids" / "s1.png")
    assert grid.size == (3 * 256, 2 * 256)
    # centre of each 256-pixel cell; colours from FakePipe: red = 20 + 40 * seed, green = 10 * w
    assert [grid.getpixel((128 + 256 * col, 128)) for col in range(3)] == [(20, 10, 128), (20, 20, 128), (20, 40, 128)]
    assert [grid.getpixel((128 + 256 * col, 384)) for col in range(3)] == [(60, 10, 128), (60, 20, 128), (60, 40, 128)]


def test_scales_below_one_are_refused(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")

    with pytest.raises(SystemExit):
        run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", tmp_path / "out", "--scales", 0.5)

    assert pipe.calls == []


# ---------------------------------------------------------------------------------------------
# Both models use the same scales
# ---------------------------------------------------------------------------------------------

def test_default_run_of_sd15_uses_the_nine_common_scales(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")

    run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", tmp_path / "out", "--seeds", 0)

    assert [call["guidance_scale"] for call in pipe.calls] == [1, 2, 3, 4, 5, 7.5, 10, 15, 20]


def test_default_run_of_z_image_uses_the_same_scales_minus_one(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")

    run(monkeypatch, "--model", "zimage", "--prompts", prompts, "--out", tmp_path / "out", "--seeds", 0)

    assert [call["guidance_scale"] for call in pipe.calls] == [0, 1, 2, 3, 4, 6.5, 9, 14, 19]


def test_z_image_uses_plain_cfg_at_every_step(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")

    run(monkeypatch, "--model", "zimage", "--prompts", prompts, "--out", tmp_path / "out", "--seeds", 0, "--scales", 5)

    (call,) = pipe.calls
    assert call["cfg_truncation"] == 1.0          # 1.0 = guidance is never switched off during the steps


# ---------------------------------------------------------------------------------------------
# One folder never mixes images that were made with different settings
# ---------------------------------------------------------------------------------------------

def test_two_prompts_with_the_same_id_are_refused(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat", "s1,simple,,a photo of a dog")

    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", tmp_path / "out", "--seeds", 0, "--scales", 2)

    assert "s1" in str(stop.value)
    assert pipe.calls == []


def test_each_image_stores_the_settings_that_made_it(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "c2,complex,counting,a photo of four apples")
    out = tmp_path / "out"

    run(monkeypatch, "--model", "zimage", "--prompts", prompts, "--out", out, "--seeds", 2, "--scales", 5)

    stored = json.loads(Image.open(out / "images" / "c2_seed2_w5.png").text["settings"])
    assert stored == {
        "model": "zimage", "repo": "Tongyi-MAI/Z-Image", "prompt": "a photo of four apples", "seed": 2,
        "w": 5.0, "pipeline_guidance_scale": 4.0, "steps": 30, "size": 1024,
    }


def test_run_stops_if_an_existing_image_was_made_from_another_prompt(tmp_path, monkeypatch, pipe):
    out = tmp_path / "out"
    args = ["--model", "sd15", "--out", out, "--seeds", 0, "--scales", 1, 7.5]
    run(monkeypatch, *args, "--prompts", write_prompts(tmp_path / "old.csv", "s1,simple,,a photo of a cat"))
    before = {p.name: p.read_bytes() for p in (out / "images").iterdir()}
    pipe.calls.clear()

    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, *args, "--prompts", write_prompts(tmp_path / "new.csv", "s1,simple,,a photo of a dog"))

    assert str(out) in str(stop.value)            # the message names the folder to move away
    assert pipe.calls == []
    assert {p.name: p.read_bytes() for p in (out / "images").iterdir()} == before


@pytest.mark.parametrize("changed", [["--steps", "10"], ["--size", "256"], ["--model-id", "someone/another-model"]])
def test_run_stops_if_an_existing_image_was_made_with_other_settings(tmp_path, monkeypatch, pipe, changed):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")
    args = ["--model", "sd15", "--prompts", prompts, "--out", tmp_path / "out", "--seeds", 0, "--scales", 1, 7.5]
    run(monkeypatch, *args, *changed)             # for example a quick test with fewer steps
    pipe.calls.clear()

    with pytest.raises(SystemExit):
        run(monkeypatch, *args)                   # the real run, into the same folder

    assert pipe.calls == []


def test_run_stops_if_an_existing_image_has_no_stored_settings(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")
    out = tmp_path / "out"
    (out / "images").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(out / "images" / "s1_seed0_w1.png")      # as the script wrote images before the fix

    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out, "--seeds", 0, "--scales", 1, 7.5)

    assert "s1_seed0_w1.png" in str(stop.value)
    assert pipe.calls == []                       # nothing is generated, also not the image that is still missing


def test_the_settings_check_runs_before_the_model_is_loaded(tmp_path, monkeypatch):
    loads = []
    monkeypatch.setattr(generate, "load_pipeline", lambda *args, **kwargs: loads.append("loaded") or FakePipe())
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")
    out = tmp_path / "out"
    (out / "images").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(out / "images" / "s1_seed0_w1.png")

    with pytest.raises(SystemExit):
        run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out, "--seeds", 0, "--scales", 1)

    assert loads == []


def test_a_scale_typed_on_the_command_line_matches_the_default_run(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")
    args = ["--model", "sd15", "--prompts", prompts, "--out", tmp_path / "out", "--seeds", 0]
    run(monkeypatch, *args)                       # default scales; the code writes them as 1, 2, ... 20
    pipe.calls.clear()

    run(monkeypatch, *args, "--scales", 1, 20)    # the same two scales, typed as arguments (read as 1.0, 20.0)

    assert pipe.calls == []                       # the same images: nothing to generate, and no stop


def test_run_stops_if_an_existing_image_file_is_damaged(tmp_path, monkeypatch, pipe):
    prompts = write_prompts(tmp_path / "p.csv", "s1,simple,,a photo of a cat")
    out = tmp_path / "out"
    (out / "images").mkdir(parents=True)
    (out / "images" / "s1_seed0_w1.png").write_bytes(b"half of a copied file")

    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, "--model", "sd15", "--prompts", prompts, "--out", out, "--seeds", 0, "--scales", 1)

    assert "s1_seed0_w1.png" in str(stop.value)
    assert pipe.calls == []
