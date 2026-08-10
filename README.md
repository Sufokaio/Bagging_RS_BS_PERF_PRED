# Data-Level and Feature-Level Diversity in Bagged Ensembles for Configurable Software Performance Prediction

This repository contains the source code, the data used, and the raw
results for each experiment from the corresponding paper.

## Documents

### /data

This folder contains the data used for all experiments. There is one CSV file for each subject system (eight in total). Each column represents a configuration option, and the last column is the performance value to be
predicted.

### /results_original
This folder contains the results for every run of each experiment across all evaluation scenarios. Future executions will save results in a separate `/results` directory.

The format of the results is as follows:

One folder per dataset, and within each dataset folder, one folder per
sample size (five per dataset).

In each sample size subfolder, there are 4 files named
`{Model-Name}_single_metrics.json`. These files represent the results
of the single variants of the corresponding model type (4 model
types).

Each file has the following format:

A JSON file containing one list with one dict entry. The dict represents the best variant of the corresponding model with its corresponding hyperparameters (visible in the `"Params"` entry). The dict also contains the mean values across 30 runs for each evaluation metric (`Mean_MAE`,
`Mean_MRE`, `Mean_MBRE`, `Mean_MIBRE`). Additionally, `"Metrics"` and
`"Runs"` contain the evaluation metric values of each run and the raw
predictions of each run for each element in the corresponding test sets.

Our experiments include 20 different combinations of ensemble variants for each model type: 3 diversification strategies (Bagging, Random Subspace and their combination), 2 combination rules (Mean and Median), 2 different numbers of single learners (5 and 10) and 2 feature subset sizes (50% and square root) for feature-based ensembles.

Similar to the single variants, we have:

-   `{Model-Name}_{DS}_N{k}_Fall_{combination-rule}.json`

with `k` representing the number of single learners, `combination-rule` representing the combination rule and `DS` representing the diversification strategy: Bagging (bagging), Random Subspace (rs), and their combination (rp).

These files contain a single dict with the mean values across 30 runs
for each evaluation metric (`Mean_MAE`, `Mean_MRE`, `Mean_MBRE`,
`Mean_MIBRE`). `"Metrics"` contains the evaluation metric
values of each run.

Other files with other ensemble variants can be ignored as they are not in scope of the corresponding paper.

### /DEEPPERF and /HINNPERF

These directories contain the implementations of both state-of-the-art
approaches, using their publicly available resources:
https://github.com/DeepPerf/DeepPerf and https://drive.google.com/drive/folders/1qxYzd5Om0HE1rK0syYQsTPhTQEBjghLh

### ML Techniques

Each ML technique has its own class based on the `Base` class in `base.py`. It contains the general logic described in the paper for
constructing the single variants.

### main.py

This file contains the general logic described in the paper for
evaluating the single variants and the ensemble variants.

### /analysis_paper

This folder contains the statistical analysis that turns the
raw per-run results in `/results_original` into the tables and figures
reported in the paper. It reads only the already-saved metrics and does
not re-run any experiment.

-   `scripts/00_build_cache.py` parses the raw JSON results into a
    parquet cache under `tables/_cache/`.
-   `scripts/09_paper_final.py` reads that cache and writes exactly the
    tables/figures used in the manuscript to `paper_final/`.
-   `scripts/run_all.py` runs both of the above in order.
-   `src/` contains the shared statistics (Scott-Knott, bootstrap, A12,
    Borda) and plotting utilities used by the scripts above.

## Prerequisites and Installation

Use `requirements.txt` and follow any runtime messages. The experiments were executed with Python 3.9.x.

## How to Run

Comment out the datasets and models you want to exclude. Otherwise, it
will run all experiments by default, as described in the paper.

To reproduce the experiments from the paper:

    python main.py --model baseline
    python main.py

Note: Results from the next execution will be saved in `/results` by default.
