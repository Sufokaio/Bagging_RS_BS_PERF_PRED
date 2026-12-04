# Data-Level and Feature-Level Diversity in Homogeneous Ensembles for Configurable Software Performance Prediction: An Empirical Study

This repository contains the source code, the data used, and the raw
results for each experiment from the corresponding paper.

## Documents

### /data

This folder contains the data used for all experiments. There is one CSV file for each subject system (eight in total). Each column represents a configuration option, and the last column is the performance value to be
predicted.

### /results_ensembles

This folder contains the results for every run of each experiment across all evaluation scenarios.

The format of the results is as follows:

One folder per dataset, and within each dataset folder, one folder per
sample size (five per dataset).

In each sample size subfolder, there are 6 files named
`{Model-Name}_single_metrics.json`. These files represent the results
of the single variants of the corresponding model type (6 model
types).

Each file has the following format:

A JSON file containing one list with one dict entry. The dict represents the best variant of the corresponding model with its corresponding hyperparameters (visible in the `"Params"` entry). The dict also contains the mean values across 30 runs for each evaluation metric (`Mean_MAE`,
`Mean_MRE`, `Mean_MBRE`, `Mean_MIBRE`). Additionally, `"Metrics"` and
`"Runs"` contain the evaluation metric values of each run and the raw
predictions of each run for each element in the corresponding test sets.

`rank1_params.json` contains the hyperparameters of the single variants, which are also used for the ensemble members.

Our experiments include 42 different combinations of ensemble variants for each model type: 3 diversification strategies (Bagging, Random Subspace and their combination), 3 combination rules (Mean, Median and Trimmed Mean), 2 different numbers of single learners (5 and 10) and 3 feature subset sizes (25%, 50% and 75%) for feature-based ensembles.

Similar to the single variants, we have:

-   `{Model-Name}_{DS}_F{fraction}_metrics.json`
-   `{Model-Name}_{DS}_F{fraction}_members.npz`

with `DS` representing the diversification strategy: Bagging (BG), Random Subspace (RS), and their combination (BS), and `fraction` representing the feature subset size (25, 50 or 75 for RS and BS, `all` for BG).

The `_metrics.json` files contain, for each number of single learners and combination rule (for example `N10_median`), the evaluation metric values of each run on the validation data (`"val"`) and on the test set (`"test"`).

The `_members.npz` files contain the validation and test predictions of the 10 members of every run, with their training rows and features. Due to their large size, separate download links are provided for each dataset in `results_ensembles/download_links.txt`. Download the archives and extract them in the root of the repository.

### /analysis_ensembles

This folder contains the outputs of the analysis:

-   `selection/` contains the ensemble settings selected on validation data.
-   `tables/` contains the values behind the tables, the Scott-Knott ranks and the diversity measures.
-   `paper_tables/tables/` contains the tables of the paper (`.csv` and `.tex`):

        Table 4  -> tab01_rq1_learner           Table 8  -> tab05_rq3_N
        Table 5  -> tab02_rq1_counts            Table 9  -> tab06_rq4_rule
        Table 6  -> tab03_rq1_learner_system    Table 10 -> tab07_rq5_fraction
        Table 7  -> tab04_rq1_counts_system     Table 11 -> tab08_rq6_diversity

### /DEEPPERF and /HINNPERF

These directories contain the implementations of both state-of-the-art
approaches, using their publicly available resources:
https://github.com/DeepPerf/DeepPerf and https://drive.google.com/drive/folders/1qxYzd5Om0HE1rK0syYQsTPhTQEBjghLh

### ML Techniques

Each ML technique has its own class based on the `Base` class in `base.py`. It contains the general logic described in the paper for
constructing the single variants.

### main.py

This file contains the general logic described in the paper for
evaluating the single variants.

### /ensembles

This folder contains the general logic described in the paper for the
ensembles:

-   `run_ensembles.py` trains the ensemble members and evaluates the
    ensemble variants.
-   `select.py` selects the ensemble settings on validation data.
-   `paper_analysis.py` runs the Scott-Knott tests.
-   `diversity.py` computes the diversity measures.
-   `paper_final.py` writes the tables of the paper.

### /analysis_paper and /results_original

`analysis_paper/src/` contains the shared statistics (Scott-Knott,
bootstrap, A12) and formatting utilities used by `/ensembles`. The other files
of these folders can be ignored as they are not in scope of the
corresponding paper.

## Prerequisites and Installation

Use `requirements.txt` and follow any runtime messages. The experiments were executed with Python 3.9.x.

## How to Run

To reproduce the tables of the paper from the results in `/results_ensembles`:

    python -m ensembles.select
    python -m ensembles.paper_analysis --force
    python -m ensembles.diversity
    python -m ensembles.paper_final --force

Note: `ensembles.diversity` uses the diversity measures in `/analysis_ensembles` by default. To compute them again from the `_members.npz` files, use `python -m ensembles.diversity --force`.

To reproduce the ensembles of the paper:

    python -m ensembles.run_ensembles --scenarios all --learners SVR,RT,KRR,KNN,RF,HINNPerf --workers 12

Note: Ensembles with existing `_metrics.json` and `_members.npz` files are skipped. The other ones are trained again, and their files in `/results_ensembles` are replaced.

To reproduce the single variants, comment out the datasets and models you want to exclude in `main.py`, and uncomment the ones you want to include:

    python main.py --model baseline
    python main.py

Note: Results from the next execution of `main.py` will be saved in `/results` by default.
