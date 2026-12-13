# Reproduce the main CausalCGM CelebA experiment

This folder contains the cluster entry point for the repository's main `run.py` experiment. It runs CelebA only, including the four configured models (`CausalCGM`, `CausalCGM_given`, `CEM`, and `CBM`) over five seeds. The launch script prepares CelebA features first if they are missing.

## Submit on the cluster

After installing `requirements.txt` in the `cgm` Conda environment, run from the project checkout:

```bash
cd /home/dani00003/CausalCGM_perturb_graph
mkdir -p logs/reproduce_cgm
condor_submit server_scripts/reproduce_cgm/cgm_celeba.sub
```

The job reads raw CelebA from `/home/dani00003/.cache/c2bm/CelebA/celeba`. If cached feature arrays are absent, it creates the CelebA data link and extracts ResNet-18 features and labels before starting `run.py`.

## Main experiment results

The main results are written to `results/celeba/`:

- `results_raw.csv`: per-seed test accuracy, perturbed-task accuracy, and CACE for each model.
- `intv_results_table.csv`: aggregate model metric table.
- `interventions.csv`, `interventions_c.csv`, `interventions_y.csv`, `interventions_abs.csv`: intervention score sequences.
- `pns.csv`: Probability of Necessity and Sufficiency results.
- `celeba_heatmap_*.pdf`: DAG heatmaps for CausalCGM runs.

HTCondor stdout, stderr, and event logs are saved under `logs/reproduce_cgm/`.

The separate graph perturbation experiment lives in `server_scripts/perturb_graph/`; its outputs go to `results/celeba_graph_sensitivity/`.
