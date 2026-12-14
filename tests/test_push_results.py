"""Tests for jobs/push_results.sh. They need git and rsync, but no network and no GitHub.

A bare git repository in a temporary folder plays the role of GitHub. The script is run unchanged,
except for the one line that says where "GitHub" is. Its home folder is a temporary folder too.

Run from the repo root:   pytest
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "jobs" / "push_results.sh"

pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("rsync") is None,
                                reason="needs git and rsync")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


class Cluster:
    """A pretend cluster account: a repo root with results/, and the script pointed at a 'GitHub'."""

    def __init__(self, tmp_path, github):
        self.root = tmp_path / "repo"
        (self.root / "results" / "sd15" / "images").mkdir(parents=True)
        self.home = tmp_path / "home"
        self.home.mkdir()
        self.github = github
        lines = SCRIPT.read_text().splitlines(keepends=True)
        remote_lines = [i for i, line in enumerate(lines) if line.startswith("remote=")]
        assert len(remote_lines) == 1, "the script must set remote= exactly once"
        lines[remote_lines[0]] = f"remote={github}\n"
        self.script = tmp_path / "push_results.sh"
        self.script.write_text("".join(lines))

    def add_result(self, name, text="image"):
        (self.root / "results" / "sd15" / "images" / name).write_text(text)

    def start_push(self):
        """Start the script from the repo root, as the job files do, without waiting for it."""
        return subprocess.Popen(["bash", str(self.script)], cwd=self.root, env={**os.environ, "HOME": str(self.home)},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def push(self):
        """Run the script and wait for it."""
        process = self.start_push()
        stdout, stderr = process.communicate()
        return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)

    def files_on_github(self):
        if not git("--git-dir", str(self.github), "branch", "--list", "results").strip():
            return None                                       # the branch does not exist
        return sorted(git("--git-dir", str(self.github), "ls-tree", "-r", "--name-only", "results").split())


@pytest.fixture
def github(tmp_path):
    """An empty 'GitHub' repository that can be reached."""
    path = tmp_path / "github.git"
    git("init", "-q", "--bare", str(path))
    return path


def test_first_push_creates_the_results_branch(tmp_path, github):
    cluster = Cluster(tmp_path, github)
    cluster.add_result("a.png")

    run = cluster.push()

    assert (run.returncode, run.stdout.strip()) == (0, "push_results: pushed")
    assert cluster.files_on_github() == ["sd15/images/a.png"]


def test_a_second_run_without_changes_pushes_nothing(tmp_path, github):
    cluster = Cluster(tmp_path, github)
    cluster.add_result("a.png")
    cluster.push()

    run = cluster.push()

    assert (run.returncode, run.stdout.strip()) == (0, "push_results: nothing new")


def test_new_and_deleted_results_reach_github(tmp_path, github):
    cluster = Cluster(tmp_path, github)
    cluster.add_result("a.png")
    cluster.add_result("b.png")
    cluster.push()
    cluster.add_result("c.png")
    (cluster.root / "results" / "sd15" / "images" / "a.png").unlink()

    run = cluster.push()

    assert (run.returncode, run.stdout.strip()) == (0, "push_results: pushed")
    assert cluster.files_on_github() == ["sd15/images/b.png", "sd15/images/c.png"]      # an exact copy of results/


def test_half_written_images_are_not_pushed(tmp_path, github):
    cluster = Cluster(tmp_path, github)
    cluster.add_result("a.png")
    cluster.add_result("b.tmp.png")                            # a running job is still writing this one

    cluster.push()

    assert cluster.files_on_github() == ["sd15/images/a.png"]


def test_a_push_that_fails_is_reported_as_a_failure(tmp_path):
    cluster = Cluster(tmp_path, tmp_path / "unreachable.git")    # no such repository: fetch and push both fail
    cluster.add_result("a.png")

    run = cluster.push()

    assert run.returncode == 1
    assert "push_results: push failed 3 times" in run.stderr
    assert "nothing new" not in run.stdout


def test_a_later_run_pushes_what_an_earlier_run_could_not(tmp_path):
    github = tmp_path / "github.git"
    cluster = Cluster(tmp_path, github)
    cluster.add_result("a.png")
    cluster.push()                                             # fails: 'GitHub' does not exist yet
    git("init", "-q", "--bare", str(github))                   # 'GitHub' can be reached again

    run = cluster.push()                                       # nothing in results/ has changed

    assert (run.returncode, run.stdout.strip()) == (0, "push_results: pushed")
    assert cluster.files_on_github() == ["sd15/images/a.png"]


def test_a_push_that_github_refuses_is_reported_as_a_failure(tmp_path, github):
    cluster = Cluster(tmp_path, github)
    cluster.add_result("a.png")
    cluster.push()                                             # the branch now exists, so the fetch works
    hook = github / "hooks" / "pre-receive"                    # from now on 'GitHub' refuses every push,
    hook.write_text("#!/bin/sh\nexit 1\n")                     # like a deploy key without write access
    hook.chmod(0o755)
    cluster.add_result("b.png")

    run = cluster.push()

    assert run.returncode == 1
    assert "push_results: push failed 3 times" in run.stderr
    assert cluster.files_on_github() == ["sd15/images/a.png"]


# ---------------------------------------------------------------------------------------------
# Jobs do not disturb each other's push
# ---------------------------------------------------------------------------------------------

def test_two_jobs_that_end_at_the_same_time_both_push(tmp_path, github):
    cluster = Cluster(tmp_path, github)
    cluster.add_result("a.png")
    cluster.add_result("b.png")

    first, second = cluster.start_push(), cluster.start_push()
    outputs = [first.communicate(), second.communicate()]

    assert (first.returncode, second.returncode) == (0, 0), outputs
    assert cluster.files_on_github() == ["sd15/images/a.png", "sd15/images/b.png"]


def test_a_job_that_was_killed_during_its_push_does_not_block_the_next_push(tmp_path, github):
    cluster = Cluster(tmp_path, github)
    cluster.add_result("a.png")
    cluster.push()
    # what a killed job leaves behind in every git folder it was using: git's lock file
    for git_folder in (cluster.home / "tmp").glob("*/.git"):
        (git_folder / "index.lock").touch()
    cluster.add_result("b.png")

    run = cluster.push()

    assert (run.returncode, run.stdout.strip()) == (0, "push_results: pushed")
    assert cluster.files_on_github() == ["sd15/images/a.png", "sd15/images/b.png"]


def test_a_finished_push_leaves_no_work_copy_behind(tmp_path, github):
    cluster = Cluster(tmp_path, github)
    cluster.add_result("a.png")

    cluster.push()

    assert list((cluster.home / "tmp").iterdir()) == []
