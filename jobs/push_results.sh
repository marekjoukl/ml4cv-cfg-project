#!/bin/bash
# PURPOSE:      Share results/ with the group: copy it to the `results` branch on GitHub and push.
#               The branch has no shared history with main, so main stays small to clone.
# USAGE:        bash jobs/push_results.sh   (from the repo root; the generate_*.job files call it at the end)
#               Get the results: git clone -b results --single-branch https://github.com/marekjoukl/ml4cv-cfg-project.git
# INPUTS:       results/ (all models and test runs)
# OUTPUTS:      a commit on the `results` branch; work copy in ~/tmp/cfg-results
# RERUN:        safe; pushes only what changed, and nothing if nothing changed
# REQUIRES:     one-time setup on the cluster (write access for this repo only):
#                 ssh-keygen -t ed25519 -N "" -f ~/.ssh/github_cfg_deploy
#                 add ~/.ssh/github_cfg_deploy.pub on GitHub: repo Settings > Deploy keys, "Allow write access"
#                 ~/.ssh/config:  Host github-cfg / HostName ssh.github.com / Port 443 / User git
#                                 IdentityFile ~/.ssh/github_cfg_deploy / IdentitiesOnly yes
#               (port 443, because outgoing port 22 may be blocked on the compute nodes)
set -euo pipefail

remote=git@github-cfg:marekjoukl/ml4cv-cfg-project.git
work=$HOME/tmp/cfg-results
git_c=(git -C "$work" -c user.name="ITU HPC job" -c user.email="noreply@hpc.itu.dk")

if [ ! -d "$work/.git" ]; then
  git init -q -b results "$work"
  git -C "$work" remote add origin "$remote"
fi

# results/ on the cluster always holds everything, so each try rebuilds the commit on top of
# the newest remote state. A push from the other generate job in between then never conflicts.
for try in 1 2 3; do
  if git -C "$work" fetch -q origin results 2>/dev/null; then
    git -C "$work" reset -q --hard FETCH_HEAD
  fi                                     # else: the branch does not exist yet, start it from nothing
  # .tmp.png files are images that a running job is still writing (see generate.py)
  rsync -a --delete --exclude '.git' --exclude '*.tmp.png' results/ "$work/"
  "${git_c[@]}" add -A
  if "${git_c[@]}" diff --cached --quiet; then
    echo "push_results: nothing new"; exit 0
  fi
  "${git_c[@]}" commit -q -m "Results from job ${SLURM_JOB_ID:-manual}"
  if "${git_c[@]}" push -q origin results; then echo "push_results: pushed"; exit 0; fi
done
echo "push_results: push failed 3 times; results are still in results/" >&2
exit 1
