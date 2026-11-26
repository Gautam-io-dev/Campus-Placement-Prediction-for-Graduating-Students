# Campus-Placement Prediction for Graduating Students

**Author:** Gautam Mishra · **Roll No.:** 24020570012 · **Problem No.:** 19
**Course:** Machine Learning, B.Sc. (Hons.) Computer Science, Ramanujan College, University of Delhi

A leakage-free evaluation of classical machine-learning models for predicting campus placement (and the salary of
placed students) on the public Campus Recruitment dataset (215 students). The paper is
[`Gautam_Mishra_Campus_Placement_Journal_Revised.pdf`](Gautam_Mishra_Campus_Placement_Journal_Revised.pdf).

## What the code does

`campus_placement_experiments.py` produces **every number, table and figure in the paper**:

- Data audit with a SHA-256 check of the raw CSV.
- Salary is never used as a classifier input (it only exists for placed students, so it would leak the answer).
- Preprocessing inside a scikit-learn `Pipeline`: median imputation → 1st–99th percentile winsorisation →
  standardisation for numeric columns; most-frequent imputation → one-hot encoding for categorical columns.
  Optional PCA (95 % variance) is used in the ablation.
- Majority-class baseline + Logistic Regression, k-NN, Gaussian Naive Bayes and Decision Tree, each **tuned with
  `GridSearchCV`** (inner stratified 5-fold CV, scoring = F1).
- 80:20 stratified hold-out with **bootstrap 95 % confidence intervals** (2,000 resamples) for accuracy, F1 and
  ROC-AUC, plus a paired bootstrap of the F1 gain over the baseline.
- **Nested 5-fold cross-validation** reporting **mean ± sd** for every metric.
- Ablation of winsorisation and PCA.
- **Subgroup error audit** (gender, school boards, specialisation, work experience, degree type) on out-of-fold
  predictions.
- Conditional salary regression (placed students only): mean and median baselines, OLS and tuned Ridge, with MAE,
  RMSE and R² on hold-out and 5-fold CV.
- A check of the four pre-declared success criteria.

## How to run (from a fresh clone)

```bash
git clone https://github.com/Gautam-io-dev/Campus-Placement-Prediction-for-Graduating-Students.git
cd Campus-Placement-Prediction-for-Graduating-Students
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python campus_placement_experiments.py --data Placement_Data_Full_Class.csv --outdir results
```

The run takes about two minutes and writes everything to `results/`.

## The paper (LaTeX, Springer LNCS, written on Overleaf)

`paper/latex/` is the LaTeX source of the article in the Springer LNCS layout. To regenerate it from `results/`
(so every number in the paper matches the code):

```bash
python paper/build_latex.py
```

To compile it on Overleaf: zip the `paper/latex/` folder, then in Overleaf choose *New Project → Upload Project*,
select the zip, and compile with pdfLaTeX (`llncs.cls` is part of Overleaf's TeX Live). Locally:
`cd paper/latex && latexmk -pdf main.tex`.

## Repository layout

| Path | Contents |
|---|---|
| `Placement_Data_Full_Class.csv` | Raw dataset (215 × 15), committed unchanged. `download_data.sh` re-downloads it from Kaggle and checks its hash. |
| `campus_placement_experiments.py` | The full experiment pipeline. |
| `results/` | All generated tables (`*.csv`, `*.json`) and figures (`fig1`–`fig10`). |
| `paper/build_latex.py` | Generates the LaTeX source in `paper/latex/` (`main.tex` + `figures/`); every number is read from `results/`. |
| `paper/latex/` | Overleaf-ready LaTeX project (Springer LNCS). |
| `Gautam_Mishra_Campus_Placement_Journal_Revised.pdf` | The revised paper, compiled from `paper/latex/` on Overleaf. |

### Which file is which table / figure

| Paper | File in `results/` |
|---|---|
| Fig. 1 | `fig1_class_balance_missingness.png` |
| Fig. 2 | `fig2_numeric_distributions.png` |
| Fig. 3 | `fig3_correlation_train.png` (`correlation_train.csv`) |
| Fig. 4 | `fig4_pca_variance.png` (`pca_variance.json`) |
| Fig. 5 | `fig5_pipeline.png` |
| Fig. 6 | `fig6_roc_curves.png` |
| Fig. 7 | `fig7_confusion_matrices.png` |
| Fig. 8 | `fig8_cv_mean_sd.png` |
| Fig. 9 | `fig9_subgroup_recall.png` |
| Fig. 10 | `fig10_salary_cv.png` |
| Tables 3–4 | `holdout_metrics.csv` |
| Table 5 | `cv_metrics_mean_sd.csv`, `cv_fold_metrics.csv` |
| Table 6 | `ablation_results.csv` |
| Table 7 | `subgroup_results.csv`, `fairness_gaps.csv` |
| Table 8 | `salary_results.csv`, `salary_cv_folds.csv` |
| Table 9 | `success_criteria.json` |

`run_metadata.json` records the seed, package versions, data hash and the selected hyper-parameters.

## Data

Ben Roshan D, *Campus Recruitment* (Factors affecting campus placement), Kaggle,
<https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement>. Licence: **CC0: Public Domain**.
Accessed 17 November 2026. SHA-256 of the committed file:
`f4f6ad9e13313a7edd12a71d88adfcec3e5153bf45469199c44e6d47c5de4bd3`.
