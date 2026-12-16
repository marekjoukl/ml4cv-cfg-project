# Jobs

Slurm job files for the ITU HPC cluster. Submit them from the repo root.

| Job | What it does | Runtime |
|---|---|---|
| `gpu_test.job` | Checks that you can get a GPU | < 1 min |
| `env.job` | Builds the Python environment and downloads the models (once) | ~1 h |
| `generate_sd15.job` | Generates all Stable Diffusion 1.5 images → `results/sd15/` | ~12 min (run of 15 Dec) |
| `generate_zimage.job` | Generates all Z-Image images → `results/zimage/` | ~2 h 40 min (run of 15 Dec) |
| `score.job` | Scores the images of both models → `scores.csv`, `diversity.csv` | ~15 min (run of 16 Dec) |

Logs (`*.out`) are written to `logs/`. Each file's header describes its inputs, outputs,
GPU options and whether it is safe to rerun.

## One-time setup for a cluster account

- **Environment and models:** `sbatch jobs/env.job`. It is done when `logs/cfg_env.out` ends
  with `ENV OK`.
- **Deploy key:** every generation and scoring job ends with `jobs/push_results.sh`, which pushes
  `results/` to GitHub. The header of that file describes the setup (an SSH key on the cluster,
  added by a repo admin under Settings > Deploy keys with write access, and an entry in
  `~/.ssh/config`). Test: `git ls-remote git@github-cfg:marekjoukl/ml4cv-cfg-project.git` must
  list the branches. Write access is first proven by the smoke test (step 4).
  A folder `~/tmp/cfg-results` from before 2026-12-14 is no longer used; delete it.

## Rules for a valid run

1. **One cluster account does all real runs.** `push_results.sh` makes the `results` branch an
   exact copy of that account's `results/` folder (`rsync --delete`). A run from a second account
   would remove the first account's results from the branch.
2. **The experiment is frozen.** Do not change `prompts.csv`, or `SCALES`, `SEEDS`, the steps or
   the resolution in `generate.py`, after the first real image exists. Every image stores the
   settings that made it. A change makes the existing images invalid, and all images of both
   models must be generated again. Agree on such a change in the group first.
3. **One GPU type per model.** The job files ask for `a100_40gb`. If you override `--gres`, use
   the same type for the smoke test, the full run and every later run of that model. The two
   models may use different types. To change the type after images exist, start that model again
   with an empty folder.
4. **One job per model at a time.** Two jobs that write to the same results folder disturb each
   other. A job that was bumped from the queue goes back into the queue by itself (`--requeue`):
   do not submit it again.
5. **No Python on the login node.** No `python`, `pip` or `pytest` on `hpc.itu.dk`; these run
   through `sbatch`, or on a laptop (the tests, and `python generate.py --help`). Light shell
   commands such as `git`, `ls`, `tail`, `awk` and `bash jobs/push_results.sh` are fine.
6. **Do not rerun `env.job` between the runs and the scoring.** A rerun is safe for the cluster,
   as its header says, but it builds the environment again, and some packages have no pinned
   version. All results should come from one build. Run it again only if the environment is missing.
7. **A test with other settings goes to its own folder**, for example `--out results/test_50steps`.
   One folder cannot mix settings, and `run_config.json` describes only the last run of its
   folder. The smoke test of step 4 uses the real settings, so it writes to the real folders on
   purpose.

## Watching a job

    squeue -u $USER                  # your jobs: PD = waiting, R = running
    squeue -u $USER --start          # the estimated start time of waiting jobs
    tail -f logs/<name>_<jobid>.out  # the log of a running job
    sacct -j <jobid> --format=JobID,JobName,State,Elapsed,ExitCode    # after the job has ended
    scancel <jobid>                  # stop a job

The generation jobs and `env.job` send an e-mail to the group when they end or fail. `score.job`
mails the person who submits it (add `--mail-user=<address>` to `sbatch` if no mail arrives).

## Looking at the images

The images are on the cluster and, after each job, on the `results` branch. To see them on a
laptop, run this once in the repo root (`results/` is ignored by git on `main`):

    git clone -b results --single-branch https://github.com/marekjoukl/ml4cv-cfg-project.git results

Later, `git -C results pull` updates the copy.

## The full run, step by step

1. **Update the code.** The real runs use the branch `main`.

       git checkout main && git pull

   Check: `git status` says `Your branch is up to date with 'origin/main'` and lists no changed
   files.
2. **Check the environment.** `tail -1 logs/cfg_env.out` must show `ENV OK`, and
   `ls ~/envs/cfg/bin/python` must find the file. If not, do the one-time setup above.
3. **Move old results away.** The folders `results/sd15` and `results/zimage` must not exist
   before the first real run. They can hold images, grids and a `generation.csv` from earlier
   tests.

       mkdir -p ~/cfg_old_results && mv results/sd15 results/zimage ~/cfg_old_results/

   (`mv` reports a folder that does not exist; that is fine.) Check: `ls results/sd15
   results/zimage` finds nothing. Do not rely on the job to find old images: it stops only for
   an old file that has the name of an image of the new run.
4. **Smoke test, 2 images per model.** They use the settings of the full run, so the full run
   keeps them and does not generate them again. Each job takes a few minutes, plus the queue wait.

       sbatch jobs/generate_sd15.job --prompt-ids s1 --seeds 0 --scales 1 7.5
       sbatch jobs/generate_zimage.job --prompt-ids s1 --seeds 0 --scales 1 5

   Check: each log (`logs/cfg_<model>_<jobid>.out`) ends with `done -> results/<model>` and then
   `push_results: pushed`. Then look at the four images (prompt `s1`, "a photo of a dog"). At
   `w = 1` a soft, messy or off-topic image is normal: that is the model without guidance. At
   `w = 7.5` (SD 1.5) and `w = 5` (Z-Image) the image must clearly show a dog. A black image,
   pure noise, or the same image at both scales means that something is wrong: stop and tell
   the group.
5. **Full runs.** The two jobs do not depend on each other.

       sbatch jobs/generate_sd15.job
       sbatch jobs/generate_zimage.job

   Check: the same two log lines as in step 4. If a job ended before all images were made (state
   FAILED, CANCELLED or TIMEOUT in `sacct`), submit it again: it skips the finished images. See
   rule 4 for a job that was bumped.
6. **Check the images.** If one of these checks fails, do not score. Tell the group.
   - `ls results/sd15/images/*.png | wc -l` and the same for `zimage` must each give 360
     (10 prompts × 9 scales × 4 seeds).
   - `ls results/*/images/*.tmp.png` must find nothing. A `.tmp.png` file is an image that a
     stopped job was still writing; submit the job again to finish it.
   - For Z-Image, the images at `w = 1` must take about half the time of the others. At `w = 1`
     the pipeline skips the second (unconditional) prediction, so this shows that the scale
     conversion to `w - 1` works. (In the full run of 15 Dec: 13 s against 25 s.) For SD 1.5 on a
     fast GPU the times are almost equal (0.91 s against 0.94 s): its two predictions run
     together as one batch. That is not an error. For each model:

         awk -F, 'NR > 1 { k = ($7 == 1) ? "w = 1" : "w > 1"; s[k] += $12; n[k]++ }
                  END { for (k in s) printf "%s: %.1f s per image (%d images)\n", k, s[k] / n[k], n[k] }' results/sd15/generation.csv

   - Look at some grids in `results/<model>/grids/` (rows = seeds, columns = scales from 1 to 20).
     The images must change along a row, and no image may be black.
7. **Score.** Only after both full runs are complete. First copy the exact package versions into
   `results/`, so that they are pushed with the scores (the report needs them):

       cp ~/envs/cfg/versions.txt results/versions.txt
       sbatch jobs/score.job

   Check: for each model the log shows `mean similarity to the own prompt ..., to the other
   prompts ...` and `done -> results/<model>/scores.csv, diversity.csv, score_config.json`, and it
   ends with `push_results: pushed`. `score.py` is also the check that a run is complete and
   valid: it stops if an image is missing, was made with other settings, or does not belong to
   the run.
8. **Check that GitHub has everything.** The log of the last job must end with
   `push_results: pushed`. Then, on a laptop (see "Looking at the images"):

       git -C results pull
       ls results/sd15/images/*.png | wc -l      # 360, and the same for zimage
       ls results/*/scores.csv results/versions.txt

   Keep `results/` and the environment on the cluster until the report is handed in.

After step 8 the work continues on the laptops: every group member rates the images (see
"Rating the images by eye" in the main README).

## Messages and what to do

| Message | Meaning | What to do |
|---|---|---|
| `... image(s) in results/<model> were made with other settings than this run (or have no stored settings)` | The folder holds images from another run: old tests, other prompts, steps or resolution. Nothing was generated. | Move the folder away (step 3) and submit again. If the settings were changed on purpose, see rule 2. |
| `... is not a complete run with the current settings: N of 360 images are missing, M were made with other settings, K other PNG files do not belong to the run` | `score.py` found an unfinished or mixed folder. Nothing was scored. | Missing images or `.tmp.png` files: submit the generation job again; it continues. Other extra files: move them out of the folder. Then score again. |
| `Sanity check failed: the images do not match their own prompt better than the other prompts` | The CLIP scores cannot be trusted. | Do not use the scores. Tell the group; look at the images and at `scores.csv`. |
| `push_results: push failed 3 times; results are still in results/` | GitHub could not be reached, or it refused the push (for example a deploy key without write access). The job ends as FAILED. The results are safe on the cluster. | Fix the cause, then run `bash jobs/push_results.sh`. A job that waits for this one (`--dependency=afterok`) does not start: submit it again. |
| `push_results: nothing new` | GitHub already has exactly these results: another job pushed them a moment earlier, or the script ran twice. | Nothing. |
| `error: failed to push some refs`, and later `push_results: pushed` or `nothing new` | Two jobs pushed at the same time. The script tried again, and it worked. | Nothing. |
| `these prompt ids are used more than once` | Two rows of `prompts.csv` have the same id. | Give every prompt its own id. |
