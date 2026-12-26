"""Rate the generated images by eye, without seeing the guidance scale.

    python rate.py --name marek        # opens the rating page in your browser; stop with Ctrl+C

Every group member rates the same images once: seeds 0 and 1 of every prompt, scale and model
(RATED_SEEDS below), so 360 of the 720 scored images:
    quality   1 = broken, 2 = poor, 3 = acceptable, 4 = good, 5 = clean; for every image
    correct   yes or no, only for the complex prompts: does the image show what the prompt says?
              (QUESTIONS below has the exact question for each kind of complex prompt)

The rating is blind. The page shows one image at a time, in a random order that mixes both models,
all scales and both rated seeds. It never shows the scale, the seed, the model or the file name,
and for a simple prompt it does not show the prompt either. Every rater gets a different order.
The order is fixed by the rater's name, so a rater can stop at any time and continue later.

Input:   results/<model>/scores.csv and the images (score.py writes scores.csv only for a complete run)
Output:  ratings/<name>.csv, one row per image, written after every rating
Needs only Python: no extra packages, no GPU.
"""

import argparse
import csv
import json
import os
import random
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MODELS = ["sd15", "zimage"]

# The seeds whose images the group rates: seeds 0 and 1 of every prompt, scale and model, so 360 of
# the 720 scored images. Fixed on 16 Dec 2026 at the start of the rating, to halve the work; no
# earlier rating is kept. The seeds are random noise, so any two are as good as any other two.
# score.py still uses all four seeds, and analyze.py takes this list from here.
RATED_SEEDS = (0, 1)

# The yes/no question for a complex prompt, by the "challenge" column of prompts.csv.
QUESTIONS = {
    "two objects": "Are both objects in the picture?",
    "counting": "Is the number of objects exactly the number in the prompt?",
    "colour binding": "Are both objects in the picture, each with the colour from the prompt?",
    "spatial relation": "Are both objects in the picture, in the position from the prompt (left and right as you look at it)?",
    "text rendering": "Does the picture show exactly the text from the prompt, with no wrong or extra letters?",
}

FIELDS = ["rater", "model", "prompt_id", "seed", "w", "quality", "correct", "file"]


def clean_name(text):
    """The rater's name in lower case; it becomes the name of the ratings file."""
    name = text.strip().lower()
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise SystemExit(f"'{text}' cannot be used as a name: use one word of letters, digits, - or _")
    return name


def load_items(results, models):
    """The images that the group rates (RATED_SEEDS of every model), from results/<model>/scores.csv."""
    items = []
    for model in models:
        scores = Path(results) / model / "scores.csv"
        if not scores.exists():
            raise SystemExit(f"{scores} is missing. Rate only complete, scored runs: run score.py for {model} first.")
        with open(scores, newline="") as f:
            for row in csv.DictReader(f):
                if int(row["seed"]) not in RATED_SEEDS:
                    continue
                path = Path(results) / model / row["file"]
                if not path.exists():
                    raise SystemExit(f"{path} is missing, but {scores} lists it.")
                items.append({"model": model, "file": row["file"], "path": path, "prompt_id": row["prompt_id"],
                              "category": row["category"], "challenge": row["challenge"], "prompt": row["prompt"],
                              "seed": row["seed"], "w": row["w"]})
    return items


def rating_order(items, name):
    """The images in this rater's random order. The same name always gives the same order."""
    order = list(items)
    random.Random(name).shuffle(order)
    return order


class Session:
    """One rater's progress: the order of the images, and the ratings file."""

    def __init__(self, name, items, path):
        unknown = sorted({item["challenge"] for item in items if item["category"] == "complex"} - set(QUESTIONS))
        if unknown:
            raise SystemExit(f"no yes/no question for these challenges: {unknown}. Add them to QUESTIONS in rate.py.")
        self.name = name
        self.path = Path(path)
        self.order = rating_order(items, name)
        self.done = self.check_file()           # how many images are rated; the next one is order[done]

    def read_rows(self):
        if not self.path.exists():
            return []
        with open(self.path, newline="") as f:
            return list(csv.DictReader(f))

    def check_file(self):
        """The ratings file must hold the first images of this rater's order, and nothing else."""
        rows = self.read_rows()
        rated = [(row["model"], row["file"]) for row in rows]
        expected = [(item["model"], item["file"]) for item in self.order[:len(rows)]]
        if rated != expected:
            raise SystemExit(f"{self.path} does not fit these images and the order of rater '{self.name}'. "
                             f"Was it made by another rater, or for other images? Move it away to start again.")
        return len(rows)

    def state(self):
        """What the page needs to show now. Nothing here tells the scale, the seed, the model or the file."""
        state = {"rater": self.name, "done": self.done, "total": len(self.order), "index": None,
                 "needs_correct": False, "prompt": "", "question": ""}
        if self.done < len(self.order):
            item = self.order[self.done]
            state["index"] = self.done
            if item["category"] == "complex":
                state.update(needs_correct=True, prompt=item["prompt"], question=QUESTIONS[item["challenge"]])
        return state

    def rate(self, index, quality, correct):
        """Save the rating of the image that is shown now, and go to the next image."""
        if self.done == len(self.order) or index != self.done:
            raise ValueError("this rating is not for the picture that is shown now")
        if type(quality) is not int or not 1 <= quality <= 5:
            raise ValueError("quality must be a whole number from 1 to 5")
        item = self.order[index]
        allowed = ("yes", "no") if item["category"] == "complex" else ("",)
        if correct not in allowed:
            raise ValueError(f"'correct' must be one of {allowed} for this picture")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists()
        with open(self.path, "a", newline="") as f:      # closed after every rating, so it is on disk at once
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if is_new:
                writer.writeheader()
            writer.writerow({"rater": self.name, "model": item["model"], "prompt_id": item["prompt_id"],
                             "seed": item["seed"], "w": item["w"], "quality": quality, "correct": correct,
                             "file": item["file"]})
        self.done += 1

    def undo(self):
        """Go back one image: remove the last rating, so that this image is shown again."""
        if self.done == 0:
            return
        rows = self.read_rows()[:-1]
        tmp = self.path.with_suffix(".tmp")              # write a new file, then swap: a crash cannot lose ratings
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, self.path)
        self.done -= 1


def make_handler(session, page):
    """The web server's answers. It serves only the page, the state and the images of this session."""

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, data):
            self.send(status, json.dumps(data).encode(), "application/json")

        def do_GET(self):
            if self.path == "/":
                self.send(200, page.encode(), "text/html; charset=utf-8")
            elif self.path == "/state":
                self.send_json(200, session.state())
            elif self.path.startswith("/image/"):
                # An image is asked for by its place in the rater's order, never by its file name.
                number = self.path[len("/image/"):]
                if number.isdecimal() and int(number) < len(session.order):
                    self.send(200, session.order[int(number)]["path"].read_bytes(), "image/png")
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/rate":
                    session.rate(data.get("index"), data.get("quality"), data.get("correct"))
                elif self.path == "/undo":
                    session.undo()
                else:
                    return self.send_error(404)
            except ValueError as error:                  # a rating that is not valid, or a body that is not JSON
                return self.send_json(400, {"error": str(error), **session.state()})
            self.send_json(200, session.state())

        def log_message(self, format, *args):            # no log line for every request
            pass

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="your first name; it fixes your order and names your ratings file")
    p.add_argument("--results", default="results", help="folder with <model>/scores.csv and the images")
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--ratings", default="ratings", help="folder for the ratings files")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open the page; print its address only")
    args = p.parse_args()

    name = clean_name(args.name)
    session = Session(name, load_items(args.results, args.models), Path(args.ratings) / f"{name}.csv")
    page = Path(__file__).with_name("rating_page.html").read_text(encoding="utf-8")
    server = HTTPServer(("127.0.0.1", args.port), make_handler(session, page))    # 127.0.0.1: this computer only

    url = f"http://127.0.0.1:{args.port}/"
    print(f"{session.done} of {len(session.order)} pictures are rated. Ratings go to {session.path}")
    print(f"Rating page: {url}   (stop with Ctrl+C; every rating is saved at once)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\nStopped. {session.done} of {len(session.order)} pictures are rated.")


if __name__ == "__main__":
    main()
