#!/bin/bash
# PURPOSE:      Share results/ with the group: copy it to the `results` branch on GitHub and push.
#               The branch has no shared history with main, so main stays small to clone.
# USAGE:        bash jobs/push_results.sh   (from the repo root; the generate_*.job and score.job files call it at the end)
#               Get the results: git clone -b results --single-branch https://github.com/marekjoukl/ml4cv-cfg-project.git
# INPUTS:       results/ (all models and test runs)
# OUTPUTS:      a commit on the `results` branch. The work copy ~/tmp/cfg-results.XXXXXX is removed at the
#               end; if a job is killed during the push, the folder stays and can be deleted by hand.
# RERUN:        safe; pushes only what changed, and nothing if nothing changed. Exit code 1 and
#               "push failed 3 times" if GitHub cannot be reached or refuses the push; a later
#               run then pushes what the failed run could not. Each run first downloads the
#               branch from GitHub (all results pushed so far).
# REQUIRES:     one-time setup on the cluster (write access for this repo only):
#                 ssh-keygen -t ed25519 -N "" -f ~/.ssh/github_cfg_deploy
#                 add ~/.ssh/github_cfg_deploy.pub on GitHub: repo Settings > Deploy keys, "Allow write access"
#                 ~/.ssh/config:  Host github-cfg / HostName ssh.github.com / Port 443 / User git
#                                 IdentityFile ~/.ssh/github_cfg_deploy / IdentitiesOnly yes
#               (port 443, because outgoing port 22 may be blocked on the compute nodes)
set -euo pipefail

remote=git@github-cfg:marekjoukl/ml4cv-cfg-project.git
# Every run gets a work copy of its own and removes it at the end. With one shared work copy, two
# jobs that end at the same time fail on git's lock file, and a job that is killed during its push
# leaves that lock file behind, which blocks every later push.
mkdir -p "$HOME/tmp"
work=$(mktemp -d "$HOME/tmp/cfg-results.XXXXXX")
trap 'rm -rf "$work"' EXIT
git_c=(git -C "$work" -c user.name="ITU HPC job" -c user.email="noreply@hpc.itu.dk")

git init -q -b results "$work"
git -C "$work" remote add origin "$remote"

# results/ on the cluster always holds everything, so each try rebuilds the commit on top of
# the newest remote state. A push from the other generate job in between then never conflicts.
for try in 1 2 3; do
  fetched=no
  if git -C "$work" fetch -q origin results 2>/dev/null; then
    git -C "$work" reset -q --hard FETCH_HEAD
    fetched=yes
  fi                                     # else: the branch does not exist yet, or GitHub cannot be reached
  # .tmp.png files are images that a running job is still writing (see generate.py)
  rsync -a --delete --exclude '.git' --exclude '*.tmp.png' results/ "$work/"
  "${git_c[@]}" add -A
  if ! "${git_c[@]}" diff --cached --quiet; then
    "${git_c[@]}" commit -q -m "Results from job ${SLURM_JOB_ID:-manual}"
  elif [ "$fetched" = yes ]; then
    echo "push_results: nothing new"; exit 0     # the work copy is what GitHub already has
  fi                                     # else: a commit from an earlier try was never pushed; push it now
  if "${git_c[@]}" push -q origin results; then echo "push_results: pushed"; exit 0; fi
done
echo "push_results: push failed 3 times; results are still in results/" >&2
exit 1
