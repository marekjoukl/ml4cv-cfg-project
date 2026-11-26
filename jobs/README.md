# Jobs

Slurm job files for the ITU HPC cluster. Submit them from the repo root, in this order:

| Job | What it does | Runtime |
|---|---|---|
| `gpu_test.job` | Checks that you can get a GPU | < 1 min |
| `env.job` | Builds the Python environment and downloads the models (once) | ~1 h |
| `generate_sd15.job` | Generates all Stable Diffusion 1.5 images → `results/sd15/` | ~15 min |
| `generate_zimage.job` | Generates all Z-Image images → `results/zimage/` | ~3 h |

Logs (`*.out`) are written to `logs/`. Each file's header describes its inputs, outputs,
GPU options and whether it is safe to rerun.
