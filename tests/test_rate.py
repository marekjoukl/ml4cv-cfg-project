"""Tests for rate.py, the blind rating tool. They need only Python: no torch, no browser.

A small results folder with a scores.csv per model stands in for the real one. The last tests
start the real local web server of rate.py and talk to it as the rating page does.

Run from the repo root:   pytest
"""
import csv
import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import pytest

import rate

SCORE_FIELDS = ["model", "prompt_id", "category", "challenge", "prompt", "seed", "w",
                "clip_similarity", "clip_score", "clip_similarity_other", "saturation", "contrast", "file"]
PROMPTS = [("s1", "simple", "", "a photo of a dog"), ("c2", "complex", "counting", "a photo of four apples")]
SEEDS = (0, 1, 2, 3)                                          # as in the real run; only seeds 0 and 1 are rated


def make_results(tmp_path, models=("sd15", "zimage")):
    """results/<model>/scores.csv and the image files: 2 prompts x 4 seeds x 2 scales per model."""
    results = tmp_path / "results"
    for model in models:
        (results / model / "images").mkdir(parents=True)
        rows = []
        for prompt_id, category, challenge, prompt in PROMPTS:
            for seed in SEEDS:
                for w in ("1.0", "7.5"):
                    name = f"images/{prompt_id}_seed{seed}_w{w.removesuffix('.0')}.png"
                    (results / model / name).write_bytes(f"picture {model} {name}".encode())
                    rows.append({"model": model, "prompt_id": prompt_id, "category": category, "challenge": challenge,
                                 "prompt": prompt, "seed": seed, "w": w, "clip_similarity": 0.3, "clip_score": 0.75,
                                 "clip_similarity_other": 0.2, "saturation": 0.5, "contrast": 0.2, "file": name})
        with open(results / model / "scores.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SCORE_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    return results


def new_session(tmp_path, name="marek"):
    results = tmp_path / "results"
    if not results.exists():
        make_results(tmp_path)
    return rate.Session(name, rate.load_items(results, ["sd15", "zimage"]), tmp_path / "ratings" / f"{name}.csv")


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def rate_current(session, quality=3):
    """Rate the picture that is shown now, with a valid answer."""
    state = session.state()
    session.rate(state["index"], quality, "yes" if state["needs_correct"] else "")


# ---------------------------------------------------------------------------------------------
# Which pictures are rated, and in which order
# ---------------------------------------------------------------------------------------------

def test_seeds_0_and_1_of_every_prompt_scale_and_model_are_rated(tmp_path):
    items = rate.load_items(make_results(tmp_path), ["sd15", "zimage"])

    rated = [(item["model"], item["prompt_id"], int(item["seed"]), item["w"]) for item in items]
    assert sorted(rated) == sorted((model, prompt_id, seed, w) for model in ("sd15", "zimage")
                                   for prompt_id, *_ in PROMPTS for seed in (0, 1) for w in ("1.0", "7.5"))
    assert all(item["path"].exists() for item in items)


def test_rating_needs_the_scores_of_a_complete_run(tmp_path):
    results = make_results(tmp_path, models=("sd15",))        # zimage was never scored

    with pytest.raises(SystemExit) as stop:
        rate.load_items(results, ["sd15", "zimage"])

    assert "zimage" in str(stop.value) and "scores.csv" in str(stop.value)


def test_rating_stops_if_an_image_file_is_missing(tmp_path):
    results = make_results(tmp_path)
    (results / "sd15" / "images" / "s1_seed0_w1.png").unlink()

    with pytest.raises(SystemExit) as stop:
        rate.load_items(results, ["sd15", "zimage"])

    assert "s1_seed0_w1.png" in str(stop.value)


def test_a_rater_always_gets_the_same_order(tmp_path):
    items = rate.load_items(make_results(tmp_path), ["sd15", "zimage"])

    assert rate.rating_order(items, "marek") == rate.rating_order(items, "marek")


def test_two_raters_get_different_orders_of_the_same_pictures(tmp_path):
    items = rate.load_items(make_results(tmp_path), ["sd15", "zimage"])
    first, second = rate.rating_order(items, "marek"), rate.rating_order(items, "rafael")

    assert first != second
    key = lambda item: (item["model"], item["file"])
    assert sorted(first, key=key) == sorted(second, key=key) == sorted(items, key=key)


def test_the_order_is_shuffled_and_the_list_of_images_is_left_as_it_was(tmp_path):
    items = rate.load_items(make_results(tmp_path), ["sd15", "zimage"])
    before = list(items)

    order = rate.rating_order(items, "marek")

    assert items == before
    assert order != items                                     # not sorted by model, prompt, seed and scale any more


def test_the_rater_name_is_made_lower_case_so_one_person_has_one_file():
    assert rate.clean_name(" Marek ") == "marek"


@pytest.mark.parametrize("name", ["", "../marek", "marek joukl", "a/b", "marek.csv"])
def test_a_name_that_is_not_a_plain_word_is_refused(name):
    with pytest.raises(SystemExit):
        rate.clean_name(name)


# ---------------------------------------------------------------------------------------------
# What the rater sees: nothing that tells the guidance scale
# ---------------------------------------------------------------------------------------------

def test_the_state_for_the_page_does_not_tell_the_scale_the_seed_the_model_or_the_file(tmp_path):
    session = new_session(tmp_path)

    state = session.state()

    assert set(state) == {"rater", "done", "total", "index", "needs_correct", "prompt", "question"}
    assert (state["rater"], state["done"], state["total"], state["index"]) == ("marek", 0, 16, 0)


def test_a_simple_prompt_gets_only_the_quality_question(tmp_path):
    session = new_session(tmp_path)
    index = next(i for i, item in enumerate(session.order) if item["category"] == "simple")
    session.done = index

    state = session.state()

    assert (state["needs_correct"], state["prompt"], state["question"]) == (False, "", "")


def test_a_complex_prompt_also_gets_its_prompt_and_the_question_for_its_challenge(tmp_path):
    session = new_session(tmp_path)
    index = next(i for i, item in enumerate(session.order) if item["category"] == "complex")
    session.done = index

    state = session.state()

    assert state["needs_correct"] is True
    assert state["prompt"] == "a photo of four apples"
    assert state["question"] == "Is the number of objects exactly the number in the prompt?"


def test_every_challenge_of_prompts_csv_has_a_question():
    with open("prompts.csv", newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    challenges = {row["challenge"] for row in rows if row["category"] == "complex"}

    assert challenges <= set(rate.QUESTIONS)


def test_a_challenge_without_a_question_stops_the_tool(tmp_path):
    results = make_results(tmp_path)
    scores = results / "sd15" / "scores.csv"
    scores.write_text(scores.read_text().replace("counting", "mind reading"))

    with pytest.raises(SystemExit) as stop:
        new_session(tmp_path)

    assert "mind reading" in str(stop.value)


# ---------------------------------------------------------------------------------------------
# Saving the ratings
# ---------------------------------------------------------------------------------------------

def test_a_rating_is_written_to_the_file_at_once(tmp_path):
    session = new_session(tmp_path)
    item = session.order[0]
    needs_correct = session.state()["needs_correct"]

    session.rate(0, 4, "no" if needs_correct else "")

    assert read_rows(tmp_path / "ratings" / "marek.csv") == [{
        "rater": "marek", "model": item["model"], "prompt_id": item["prompt_id"], "seed": item["seed"],
        "w": item["w"], "quality": "4", "correct": "no" if needs_correct else "", "file": item["file"]}]
    assert session.state()["done"] == 1
    assert session.state()["index"] == 1


@pytest.mark.parametrize("quality", [0, 6, "4", 2.5, None])
def test_a_quality_that_is_not_a_whole_number_from_1_to_5_is_refused(tmp_path, quality):
    session = new_session(tmp_path)
    state = session.state()

    with pytest.raises(ValueError):
        session.rate(state["index"], quality, "yes" if state["needs_correct"] else "")

    assert session.state()["done"] == 0
    assert not (tmp_path / "ratings" / "marek.csv").exists()


def test_a_complex_prompt_needs_a_yes_or_no(tmp_path):
    session = new_session(tmp_path)
    session.done = next(i for i, item in enumerate(session.order) if item["category"] == "complex")
    index = session.state()["index"]

    for answer in ["", "maybe", None]:
        with pytest.raises(ValueError):
            session.rate(index, 3, answer)

    assert session.state()["index"] == index


def test_a_simple_prompt_takes_no_yes_or_no(tmp_path):
    session = new_session(tmp_path)
    session.done = next(i for i, item in enumerate(session.order) if item["category"] == "simple")
    index = session.state()["index"]

    with pytest.raises(ValueError):
        session.rate(index, 3, "yes")

    assert session.state()["index"] == index


def test_a_rating_for_another_picture_than_the_one_shown_is_refused(tmp_path):
    session = new_session(tmp_path)

    with pytest.raises(ValueError):
        session.rate(5, 3, "")                                # the page shows picture 0

    assert session.state()["done"] == 0


def test_after_the_last_picture_there_is_nothing_more_to_rate(tmp_path):
    session = new_session(tmp_path)

    for _ in range(16):
        rate_current(session)

    state = session.state()
    assert (state["done"], state["total"], state["index"]) == (16, 16, None)
    assert len(read_rows(tmp_path / "ratings" / "marek.csv")) == 16


# ---------------------------------------------------------------------------------------------
# Stopping, continuing and going back
# ---------------------------------------------------------------------------------------------

def test_a_rater_who_starts_again_continues_where_they_stopped(tmp_path):
    session = new_session(tmp_path)
    for _ in range(5):
        rate_current(session)

    again = new_session(tmp_path)

    assert (again.state()["done"], again.state()["index"]) == (5, 5)
    assert again.order == session.order


def test_going_back_removes_the_last_rating(tmp_path):
    session = new_session(tmp_path)
    rate_current(session, quality=1)
    rate_current(session, quality=5)

    session.undo()

    assert session.state()["index"] == 1
    assert [row["quality"] for row in read_rows(tmp_path / "ratings" / "marek.csv")] == ["1"]


def test_going_back_before_the_first_rating_changes_nothing(tmp_path):
    session = new_session(tmp_path)

    session.undo()

    assert session.state()["index"] == 0


def test_a_ratings_file_that_does_not_fit_the_images_stops_the_tool(tmp_path):
    session = new_session(tmp_path, name="marek")
    for _ in range(3):
        rate_current(session)
    path = tmp_path / "ratings" / "marek.csv"
    path.rename(tmp_path / "ratings" / "rafael.csv")          # another rater has another order

    with pytest.raises(SystemExit) as stop:
        new_session(tmp_path, name="rafael")

    assert "rafael.csv" in str(stop.value)


# ---------------------------------------------------------------------------------------------
# The local web server that the rating page talks to
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def server(tmp_path):
    session = new_session(tmp_path)
    httpd = HTTPServer(("127.0.0.1", 0), rate.make_handler(session, "<html>the rating page</html>"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield session, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def get(url):
    with urllib.request.urlopen(url) as response:
        return response.status, response.headers.get_content_type(), response.read()


def post(url, data):
    request = urllib.request.Request(url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_the_server_serves_the_page_and_the_state(server):
    session, url = server

    assert get(url + "/") == (200, "text/html", b"<html>the rating page</html>")
    status, content_type, body = get(url + "/state")
    assert (status, content_type, json.loads(body)) == (200, "application/json", session.state())


def test_the_server_serves_a_picture_by_its_place_in_the_order_not_by_its_name(server):
    session, url = server

    status, content_type, body = get(url + "/image/3")

    assert (status, content_type) == (200, "image/png")
    assert body == session.order[3]["path"].read_bytes()


@pytest.mark.parametrize("path", ["/image/16", "/image/-1", "/image/abc", "/image/../rate.py", "/results/sd15/scores.csv", "/nothing"])
def test_the_server_serves_nothing_else(server, path):
    _, url = server

    with pytest.raises(urllib.error.HTTPError) as error:
        get(url + path)

    assert error.value.code == 404


def test_a_rating_sent_by_the_page_is_saved_and_the_next_picture_comes(server):
    session, url = server
    first = session.state()

    status, state = post(url + "/rate", {"index": 0, "quality": 2, "correct": "yes" if first["needs_correct"] else ""})

    assert (status, state["done"], state["index"]) == (200, 1, 1)
    assert [row["quality"] for row in read_rows(session.path)] == ["2"]


def test_a_wrong_rating_sent_by_the_page_gets_an_error_and_is_not_saved(server):
    session, url = server

    status, state = post(url + "/rate", {"index": 0, "quality": 9, "correct": ""})

    assert status == 400
    assert "error" in state
    assert (state["done"], state["index"]) == (0, 0)          # the page still shows the same picture
    assert not session.path.exists()


def test_going_back_through_the_server(server):
    session, url = server
    rate_current(session)

    status, state = post(url + "/undo", {})

    assert (status, state["done"], state["index"]) == (200, 0, 0)
