"""Helpers shared by the test files: a fake pipeline and two small functions."""
import sys
from types import SimpleNamespace

from PIL import Image

import generate


class FakePipe:
    """Stands in for a diffusers pipeline.

    It records how it was called and returns a small single-colour image. The colour depends on
    the seed and the guidance scale, so a test can tell which image ended up where:
    red = 20 + 40 * seed,  green = 10 * guidance scale.
    """

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        seed = kwargs["generator"].initial_seed()
        colour = (20 + 40 * seed, int(10 * kwargs["guidance_scale"]), 128)
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), colour)])


def write_prompts(path, *rows):
    """Write a small prompts.csv; each row is a line like 's1,simple,,a photo of a cat'."""
    path.write_text("# a comment line\nid,category,challenge,prompt\n" + "".join(row + "\n" for row in rows))
    return path


def run_generate(monkeypatch, *args):
    """Run generate.py as from the command line (without the warm-up image)."""
    monkeypatch.setattr(sys, "argv", ["generate.py", "--no-warmup", *[str(a) for a in args]])
    generate.main()
