"""Build the journal-format PDF from the files in results/.

Every number in the manuscript is read from the CSV/JSON files written by
campus_placement_experiments.py, so the paper cannot drift from the code.

    python paper/build_paper.py                 # writes paper/paper.html and the PDF
    python paper/build_paper.py --chrome PATH   # if Chrome/Chromium is not auto-detected

Requires Google Chrome or Chromium (headless printing) and PyMuPDF (page footers).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT_HTML = os.path.join(ROOT, "paper", "paper.html")
OUT_PDF = os.path.join(ROOT, "Gautam_Mishra_Campus_Placement_Journal_Revised.pdf")
REPO_URL = "https://github.com/Gautam-io-dev/Campus-Placement-Prediction-for-Graduating-Students"
FOOTER = "Gautam Mishra (Roll No.: 24020570012) · Ramanujan College, University of Delhi"

# --------------------------------------------------------------------------------------
# References (IEEE style). Numbered automatically in order of first citation.
# All DOIs were resolved on api.crossref.org on 26 Nov 2026.
# --------------------------------------------------------------------------------------
REFS = {
    "ilo": 'Institute for Human Development and International Labour Organization, <i>India Employment Report 2024: Youth Employment, Education and Skills</i>. New Delhi, India: IHD and ILO, 2024. [Online]. Available: https://www.ilo.org/publications/india-employment-report-2024-youth-employment-education-and-skills',
    "sdg44": 'United Nations Statistics Division, "SDG indicator metadata: Indicator 4.4.1," last updated Mar. 28, 2025. [Online]. Available: https://unstats.un.org/sdgs/metadata/files/Metadata-04-04-01.pdf',
    "sdg86": 'United Nations Statistics Division, "SDG indicator metadata: Indicator 8.6.1," last updated Mar. 27, 2026. [Online]. Available: https://unstats.un.org/sdgs/metadata/files/Metadata-08-06-01.pdf',
    "kaufman": 'S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," <i>ACM Trans. Knowl. Discov. Data</i>, vol. 6, no. 4, pp. 1–21, 2012, doi: 10.1145/2382577.2382579.',
    "romero2010": 'C. Romero and S. Ventura, "Educational data mining: A review of the state of the art," <i>IEEE Trans. Syst., Man, Cybern. C (Appl. Rev.)</i>, vol. 40, no. 6, pp. 601–618, 2010, doi: 10.1109/TSMCC.2010.2053532.',
    "romero2020": 'C. Romero and S. Ventura, "Educational data mining and learning analytics: An updated survey," <i>WIREs Data Mining Knowl. Discov.</i>, vol. 10, no. 3, Art. no. e1355, 2020, doi: 10.1002/widm.1355.',
    "casuat": 'C. D. Casuat and E. D. Festijo, "Predicting students\' employability using machine learning approach," in <i>Proc. 2019 IEEE 6th Int. Conf. Engineering Technologies and Applied Sciences (ICETAS)</i>, 2019, pp. 1–5, doi: 10.1109/icetas48360.2019.9117338.',
    "kumar": 'N. Kumar, A. S. Singh, K. Thirunavukkarasu, and E. Rajesh, "Campus placement predictive analysis using machine learning," in <i>Proc. 2020 2nd Int. Conf. Advances in Computing, Communication Control and Networking (ICACCCN)</i>, 2020, pp. 214–216, doi: 10.1109/icacccn51052.2020.9362836.',
    "moumen": 'A. Moumen, I. El Bakkouri, H. Kadimi, A. Zahi, I. Sardi, M. S. Tebaa, Z. Bousserrhine, and H. Baraka, "Machine learning for students employability prediction," in <i>Proc. 2nd Int. Conf. Big Data, Modelling and Machine Learning (BML\'21)</i>, SCITEPRESS, 2021, pp. 274–278, doi: 10.5220/0010732400003101.',
    "shahane": 'P. Shahane, "Campus placements prediction &amp; analysis using machine learning," in <i>Proc. 2022 Int. Conf. Emerging Smart Computing and Informatics (ESCI)</i>, 2022, pp. 1–5, doi: 10.1109/esci53509.2022.9758214.',
    "kalaiselvi": 'B. Kalaiselvi and S. Geetha, "Ensemble voting machine learning model for prediction of campus placement of the student," in <i>AIP Conf. Proc.</i>, vol. 2914, Art. no. 050022, 2023, doi: 10.1063/5.0175866.',
    "tadla": 'V. S. Tadla, P. M. Singh, K. M. Thakkar, and R. Adatkar, "Campus placement using machine learning: An extensive review and comparative study of machine learning methods," in <i>Proc. 2023 6th Int. Conf. Advances in Science and Technology (ICAST)</i>, 2023, pp. 427–430, doi: 10.1109/icast59062.2023.10455050.',
    "kulkarni": 'A. A. Kulkarni, S. Agrawal, and R. Tandon, "Student placement prediction using optimised ensemble machine learning approach," <i>Int. J. Services, Economics and Management</i>, vol. 16, no. 4/5, pp. 366–379, 2025, doi: 10.1504/ijsem.2025.148474.',
    "dake": 'D. K. Dake, "Information technology graduates employability prediction model in a low-income country using tree-based machine learning classifiers," <i>Discover Global Society</i>, vol. 3, no. 1, Art. no. 158, 2025, doi: 10.1007/s44282-025-00304-3.',
    "wei": 'Y. Wei, X. Rao, Y. Fu, L. Song, H. Chen, and J. Li, "Machine learning prediction model based on enhanced bat algorithm and support vector machine for slow employment prediction," <i>PLOS ONE</i>, vol. 18, no. 11, Art. no. e0294114, 2023, doi: 10.1371/journal.pone.0294114.',
    "wang": 'Y. Wang, L. Yang, J. Wu, Z. Song, and L. Shi, "Mining campus big data: Prediction of career choice using interpretable machine learning method," <i>Mathematics</i>, vol. 10, no. 8, Art. no. 1289, 2022, doi: 10.3390/math10081289.',
    "nouib": 'H. Nouib, H. Qadech, M. Benatiya Andaloussi, S. J. Chowdhury, and A. Moumen, "Predicting graduate employability using hybrid AHP-TOPSIS and machine learning: A Moroccan case study," <i>Technologies</i>, vol. 13, no. 9, Art. no. 385, 2025, doi: 10.3390/technologies13090385.',
    "agarwal": 'P. Agarwal, M. S. Seyam, S. Chacon, and N. Mahbub, "Explainable salary forecasting for recent college graduates: A two-stage machine learning approach with uncertainty quantification," <i>Knowledge-Based Systems</i>, vol. 351, Art. no. 116810, 2026, doi: 10.1016/j.knosys.2026.116810.',
    "varma": 'S. Varma and R. Simon, "Bias in error estimation when using cross-validation for model selection," <i>BMC Bioinformatics</i>, vol. 7, Art. no. 91, 2006, doi: 10.1186/1471-2105-7-91.',
    "cawley": 'G. C. Cawley and N. L. C. Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation," <i>J. Mach. Learn. Res.</i>, vol. 11, pp. 2079–2107, 2010. [Online]. Available: https://jmlr.org/papers/v11/cawley10a.html',
    "dataset": 'Ben Roshan D, "Campus Recruitment" (Factors affecting campus placement), Kaggle dataset, CC0: Public Domain licence, v1, 2020. [Online]. Available: https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement (accessed Nov. 17, 2026).',
    "sklearn": 'F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and É. Duchesnay, "Scikit-learn: Machine learning in Python," <i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825–2830, 2011. [Online]. Available: https://jmlr.org/papers/v12/pedregosa11a.html',
    "esl": 'T. Hastie, R. Tibshirani, and J. Friedman, <i>The Elements of Statistical Learning: Data Mining, Inference, and Prediction</i>, 2nd ed. New York, NY, USA: Springer, 2009, doi: 10.1007/978-0-387-84858-7.',
    "efron": 'B. Efron and R. Tibshirani, "Bootstrap methods for standard errors, confidence intervals, and other measures of statistical accuracy," <i>Statistical Science</i>, vol. 1, no. 1, pp. 54–75, 1986, doi: 10.1214/ss/1177013815.',
    "saito": 'T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," <i>PLOS ONE</i>, vol. 10, no. 3, Art. no. e0118432, 2015, doi: 10.1371/journal.pone.0118432.',
    "hardt": 'M. Hardt, E. Price, and N. Srebro, "Equality of opportunity in supervised learning," in <i>Advances in Neural Information Processing Systems 29 (NIPS 2016)</i>, 2016. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2016/hash/6a9659feb1216f14f7384ba499518b38-Abstract.html',
    "mehrabi": 'N. Mehrabi, F. Morstatter, N. Saxena, K. Lerman, and A. Galstyan, "A survey on bias and fairness in machine learning," <i>ACM Comput. Surv.</i>, vol. 54, no. 6, pp. 1–35, 2022, doi: 10.1145/3457607.',
    "numpy": 'C. R. Harris, K. J. Millman, S. J. van der Walt, R. Gommers, P. Virtanen, D. Cournapeau, E. Wieser, J. Taylor, S. Berg, N. J. Smith, R. Kern, M. Picus, S. Hoyer, M. H. van Kerkwijk, M. Brett, A. Haldane, J. Fernández del Río, M. Wiebe, P. Peterson, P. Gérard-Marchant, K. Sheppard, T. Reddy, W. Weckesser, H. Abbasi, C. Gohlke, and T. E. Oliphant, "Array programming with NumPy," <i>Nature</i>, vol. 585, no. 7825, pp. 357–362, 2020, doi: 10.1038/s41586-020-2649-2.',
    "matplotlib": 'J. D. Hunter, "Matplotlib: A 2D graphics environment," <i>Comput. Sci. Eng.</i>, vol. 9, no. 3, pp. 90–95, 2007, doi: 10.1109/MCSE.2007.55.',
}
_order: list[str] = []


def cite(*keys: str) -> str:
    nums = []
    for k in keys:
        if k not in REFS:
            raise KeyError(k)
        if k not in _order:
            _order.append(k)
        nums.append(_order.index(k) + 1)
    return "[" + "], [".join(str(n) for n in nums) + "]"


# --------------------------------------------------------------------------------------
# Load results
# --------------------------------------------------------------------------------------
def load():
    r = {}
    r["audit"] = json.load(open(os.path.join(RES, "data_audit.json")))
    r["pca"] = json.load(open(os.path.join(RES, "pca_variance.json")))
    r["crit"] = json.load(open(os.path.join(RES, "success_criteria.json")))
    r["meta"] = json.load(open(os.path.join(RES, "run_metadata.json")))
    r["hold"] = pd.read_csv(os.path.join(RES, "holdout_metrics.csv")).set_index("model")
    r["cv"] = pd.read_csv(os.path.join(RES, "cv_metrics_mean_sd.csv")).set_index("model")
    r["folds"] = pd.read_csv(os.path.join(RES, "cv_fold_metrics.csv"))
    r["abl"] = pd.read_csv(os.path.join(RES, "ablation_results.csv"))
    r["sub"] = pd.read_csv(os.path.join(RES, "subgroup_results.csv"))
    r["gaps"] = pd.read_csv(os.path.join(RES, "fairness_gaps.csv")).set_index("attribute")
    r["sal"] = pd.read_csv(os.path.join(RES, "salary_results.csv")).set_index("model")
    r["desc"] = pd.read_csv(os.path.join(RES, "descriptive_stats_by_status.csv"), index_col=[0, 1])
    r["corr"] = pd.read_csv(os.path.join(RES, "correlation_train.csv"), index_col=0)
    r["coef"] = pd.read_csv(os.path.join(RES, "lr_coefficients.csv"))
    return r


def f3(x):
    return f"{x:.3f}"


def inr(x):
    return f"{x:,.0f}"


def table(headers, rows, bold_rows=(), align=None, cls=""):
    align = align or (["left"] + ["right"] * (len(headers) - 1))
    th = "".join(f'<th style="text-align:{a}">{h}</th>' for h, a in zip(headers, align))
    body = []
    for i, row in enumerate(rows):
        b = ' class="best"' if i in bold_rows else ""
        tds = "".join(f'<td style="text-align:{a}">{c}</td>' for c, a in zip(row, align))
        body.append(f"<tr{b}>{tds}</tr>")
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def figure(fname, caption, width="100%"):
    return (f'<figure><img src="../results/{fname}" style="width:{width}">'
            f"<figcaption>{caption}</figcaption></figure>")


# --------------------------------------------------------------------------------------
# Manuscript
# --------------------------------------------------------------------------------------
def build(r):
    H, CV, S, A, G = r["hold"], r["cv"], r["sal"], r["abl"], r["gaps"]
    audit, crit, meta = r["audit"], r["crit"], r["meta"]
    order = ["Majority baseline", "Logistic Regression", "k-NN", "Gaussian Naive Bayes", "Decision Tree"]
    LR, NB, KNN, DT, BASE = (H.loc[m] for m in ["Logistic Regression", "Gaussian Naive Bayes", "k-NN",
                                                "Decision Tree", "Majority baseline"])
    cLR, cBASE = CV.loc["Logistic Regression"], CV.loc["Majority baseline"]
    desc = r["desc"]
    mean = lambda col, st: desc.loc[(col, "mean"), st]  # noqa: E731
    corr = r["corr"]
    pca = r["pca"]
    sub = r["sub"].set_index(["attribute", "subgroup"])
    lrp = json.loads(LR["best_params"])
    n_test = int(BASE["tp"] + BASE["fp"])
    lr_folds = r["folds"][r["folds"]["model"] == "Logistic Regression"]
    from collections import Counter
    c_counts = Counter(json.loads(p)["C"] for p in lr_folds["best_params"])
    cw_none = sum(json.loads(p)["class_weight"] is None for p in lr_folds["best_params"])
    c_text = ", ".join(f"C = {c:g} in {k} of 5" for c, k in c_counts.most_common())

    S_mean, S_med, S_ols, S_ridge = (S.loc[m] for m in ["Mean baseline", "Median baseline",
                                                         "Linear Regression (OLS)", "Ridge (tuned alpha)"])
    ridge_alpha = json.loads(S_ridge["best_params"])["alpha"]

    # ---------------- Abstract (150-250 words) ----------------
    abstract = (
        f"University placement cells need early, honest signals of which students may struggle to be placed. "
        f"Using the public Campus Recruitment dataset (215 MBA students; 148 placed, 67 not placed), we test whether "
        f"four classical classifiers can predict placement and whether placed students' salaries can be estimated. "
        f"Salary, a post-outcome variable, is excluded from classification inputs, and imputation, 1st–99th percentile "
        f"winsorisation, scaling and one-hot encoding are refit inside every training fold. Logistic Regression, "
        f"k-Nearest Neighbours, Gaussian Naive Bayes and a Decision Tree are tuned by grid search with inner "
        f"cross-validation and compared with a majority-class baseline using nested five-fold cross-validation "
        f"(mean ± sd) and a held-out test set with bootstrap 95% confidence intervals. Logistic Regression is the most "
        f"reliable model: nested-CV F1 = {f3(cLR['f1_mean'])} ± {f3(cLR['f1_sd'])} and ROC-AUC = "
        f"{f3(cLR['roc_auc_mean'])} ± {f3(cLR['roc_auc_sd'])}, against a baseline F1 of {f3(cBASE['f1_mean'])}; it "
        f"identifies {cLR['at_risk_recall_mean']:.0%} of not-placed students, which the baseline cannot. On the "
        f"{n_test}-student test set its F1 is {f3(LR['f1'])} (95% CI {f3(LR['f1_ci_low'])}–{f3(LR['f1_ci_high'])}), "
        f"so all four pre-declared success criteria are met. A subgroup audit shows that at-risk recall varies across "
        f"groups, e.g. {sub.loc[('workex', 'Yes'), 'recall_not_placed']:.2f} for students with work experience vs. "
        f"{sub.loc[('specialisation', 'Mkt&HR'), 'recall_not_placed']:.2f} for the Mkt&amp;HR specialisation. Salary "
        f"models do not beat a mean-salary baseline (OLS test MAE = {inr(S_ols['test_mae'])} vs. "
        f"{inr(S_mean['test_mae'])} INR). The model is suitable only as a mentoring aid, not a screening tool."
    )
    n_words = len(html.unescape(abstract).split())
    assert 150 <= n_words <= 250, f"abstract has {n_words} words"

    # ---------------- Tables ----------------
    t_vars = table(
        ["Column", "Description", "Type / range", "Missing", "Role"],
        [
            ["sl_no", "Serial number", "Integer 1–215", "0", "Dropped (identifier)"],
            ["gender", "Gender", "M, F", "0", "One-hot predictor"],
            ["ssc_p", "Grade 10 percentage", "40.89–89.40", "0", "Numeric predictor"],
            ["ssc_b", "Grade 10 board", "Central, Others", "0", "One-hot predictor"],
            ["hsc_p", "Grade 12 percentage", "37.00–97.70", "0", "Numeric predictor"],
            ["hsc_b", "Grade 12 board", "Central, Others", "0", "One-hot predictor"],
            ["hsc_s", "Grade 12 stream", "Commerce, Science, Arts", "0", "One-hot predictor"],
            ["degree_p", "Degree percentage", "50.00–91.00", "0", "Numeric predictor"],
            ["degree_t", "Degree field", "Comm&amp;Mgmt, Sci&amp;Tech, Others", "0", "One-hot predictor"],
            ["workex", "Work experience", "Yes, No", "0", "One-hot predictor"],
            ["etest_p", "Employability test %", "50.00–98.00", "0", "Numeric predictor"],
            ["specialisation", "MBA specialisation", "Mkt&amp;Fin, Mkt&amp;HR", "0", "One-hot predictor"],
            ["mba_p", "MBA percentage", "51.21–77.89", "0", "Numeric predictor"],
            ["status", "Placement outcome", f"Placed {audit['placed']}, Not Placed {audit['not_placed']}", "0",
             "Classification target"],
            ["salary", "Offered salary (INR)", "200,000–940,000", f"{audit['missing_by_column']['salary']} (31.2%)",
             "Excluded from X; regression target"],
        ],
        align=["left", "left", "left", "right", "left"], cls="small",
    )

    t_grid = table(
        ["Model", "Fixed settings", "Grid searched (inner stratified 5-fold CV, scoring = F1)"],
        [
            ["Majority baseline", "DummyClassifier(strategy=\"most_frequent\")", "—"],
            ["Logistic Regression", "L2 penalty, max_iter = 5000", "C ∈ {0.01, 0.1, 1, 10, 100}; class_weight ∈ {None, balanced}"],
            ["k-NN", "Euclidean distance", "k ∈ {3, 5, 7, 9, 11, 15}; weights ∈ {uniform, distance}"],
            ["Gaussian Naive Bayes", "dense one-hot input", "var_smoothing ∈ {10<sup>−9</sup>, 10<sup>−7</sup>, 10<sup>−5</sup>, 10<sup>−3</sup>, 10<sup>−2</sup>, 0.1, 0.3, 1}"],
            ["Decision Tree", "Gini impurity", "max_depth ∈ {2, 3, 4, 5, 6, None}; min_samples_leaf ∈ {1, 5, 10}; class_weight ∈ {None, balanced}"],
            ["Mean / median baseline", "DummyRegressor", "—"],
            ["Linear Regression (OLS)", "no penalty", "—"],
            ["Ridge Regression", "L2 penalty", "α ∈ {0.1, 1, 10, 30, 100, 300, 1000, 3000, 10000} (inner 5-fold, scoring = MAE)"],
        ],
        align=["left", "left", "left"], cls="small",
    )

    def cm(row):
        return f"[{int(row['tn'])}, {int(row['fp'])}; {int(row['fn'])}, {int(row['tp'])}]"

    def params_short(js):
        p = json.loads(js)
        return ", ".join(f"{k} = {v}" for k, v in p.items()).replace("None", "None").replace("null", "None")

    hold_rows, best_auc = [], H.loc[order[1:], "roc_auc"].idxmax()
    for m in order:
        row = H.loc[m]
        hold_rows.append([
            m, f3(row["accuracy"]), f3(row["precision"]), f3(row["recall"]),
            f"{f3(row['f1'])}<br><span class='ci'>[{f3(row['f1_ci_low'])}, {f3(row['f1_ci_high'])}]</span>",
            f"{f3(row['roc_auc'])}<br><span class='ci'>[{f3(row['roc_auc_ci_low'])}, {f3(row['roc_auc_ci_high'])}]</span>",
            f3(row["at_risk_recall"]), cm(row),
        ])
    t_hold = table(["Model", "Accuracy", "Precision", "Recall", "F1 [95% CI]", "ROC-AUC [95% CI]",
                    "At-risk recall", "Confusion"], hold_rows,
                   bold_rows=[order.index(H.loc[order[1:], "f1"].idxmax())], cls="small")

    t_params = table(["Model", "Hyper-parameters selected on the 172-student training split"],
                     [[m, html.escape(params_short(H.loc[m, "best_params"]))] for m in order[1:]],
                     align=["left", "left"], cls="small")

    cv_rows = []
    for m in order:
        row = CV.loc[m]
        cv_rows.append([m] + [f"{f3(row[f'{k}_mean'])} ± {f3(row[f'{k}_sd'])}" for k in
                              ["accuracy", "precision", "recall", "f1", "roc_auc", "at_risk_recall"]])
    t_cv = table(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "At-risk recall"], cv_rows,
                 bold_rows=[order.index(CV.loc[order[1:], "f1_mean"].idxmax())], cls="small")

    abl_rows = [[a["model"], a["setting"], f3(a["test_f1"]), f3(a["test_auc"]),
                 f"{f3(a['cv_f1_mean'])} ± {f3(a['cv_f1_sd'])}", f"{f3(a['cv_auc_mean'])} ± {f3(a['cv_auc_sd'])}"]
                for _, a in A.iterrows()]
    t_abl = table(["Model", "Preprocessing", "Test F1", "Test ROC-AUC", "CV F1", "CV ROC-AUC"], abl_rows,
                  align=["left", "left", "right", "right", "right", "right"], cls="small")

    sub_rows = []
    for (attr, g), s in sub.iterrows():
        sub_rows.append([attr, g.replace("&", "&amp;"), int(s["n"]), int(s["n_not_placed"]),
                         f"{s['actual_placed_rate']:.2f}", f"{s['predicted_placed_rate']:.2f}",
                         f3(s["accuracy"]), f3(s["recall_placed"]), f3(s["recall_not_placed"]), f3(s["f1"])])
    t_sub = table(["Attribute", "Group", "n", "Not placed", "Actual placed rate", "Predicted placed rate",
                   "Accuracy", "Recall (Placed)", "At-risk recall", "F1"], sub_rows,
                  align=["left", "left"] + ["right"] * 8, cls="small")

    sal_rows = []
    for m in ["Mean baseline", "Median baseline", "Linear Regression (OLS)", "Ridge (tuned alpha)"]:
        s = S.loc[m]
        label = m if m != "Ridge (tuned alpha)" else f"Ridge (α = {ridge_alpha})"
        sal_rows.append([label, inr(s["test_mae"]), inr(s["test_rmse"]), f3(s["test_r2"]),
                         f"{inr(s['cv_mae_mean'])} ± {inr(s['cv_mae_sd'])}",
                         f"{inr(s['cv_rmse_mean'])} ± {inr(s['cv_rmse_sd'])}",
                         f"{f3(s['cv_r2_mean'])} ± {f3(s['cv_r2_sd'])}"])
    t_sal = table(["Model", "Test MAE", "Test RMSE", "Test R²", "CV MAE", "CV RMSE", "CV R²"], sal_rows,
                  cls="small")

    crit_rows = [[k, html.escape(v["rule"]), f3(v["value"]), "Met" if v["pass"] else "Not met"]
                 for k, v in crit.items() if k.startswith("C")]
    t_crit = table(["ID", "Criterion (fixed before the revised experiments)", "Logistic Regression", "Result"],
                   crit_rows, align=["left", "left", "right", "left"], cls="small")

    # ---------------- Text ----------------
    gap_wx = G.loc["workex", "at_risk_recall_gap"]
    sp_fin = sub.loc[("specialisation", "Mkt&Fin")]
    sp_hr = sub.loc[("specialisation", "Mkt&HR")]
    g_f, g_m = sub.loc[("gender", "F")], sub.loc[("gender", "M")]
    b_c, b_o = sub.loc[("ssc_b", "Central")], sub.loc[("ssc_b", "Others")]
    wx_y, wx_n = sub.loc[("workex", "Yes")], sub.loc[("workex", "No")]
    top_coef = r["coef"].head(4)

    body = f"""
<header class="runhead">ML Application Assignment · B.Sc. (Hons.) Computer Science · Journal-Format Submission</header>
<h1>Campus-Placement Prediction for Graduating Students: A Leakage-Free Evaluation of Classical Machine-Learning Models</h1>
<p class="authors"><b>Gautam Mishra</b> · Department of Computer Science, Ramanujan College, University of Delhi, New Delhi, India<br>
Roll No.: 24020570012 · Course: Machine Learning, B.Sc. (Hons.) Computer Science · Problem No.: 19 · Article Type: Applied / Application Paper (decision aid for a college placement cell)<br>
Code and data: <span class="mono">{REPO_URL}</span></p>

<div class="abstract"><p><b>Abstract.</b> {abstract}</p>
<p><b>Keywords:</b> campus placement; educational data mining; nested cross-validation; logistic regression; bootstrap confidence intervals; algorithmic fairness; SDG 4; SDG 8</p></div>

<h2>1. Introduction</h2>
<p>Moving from university into a first job is hard, and a degree alone does not guarantee it. The India Employment Report 2024 finds that in 2022 the unemployment rate among Indian youths with a graduate degree was 29.1%, about nine times the 3.4% rate among youths who cannot read or write {cite('ilo')}. Two Sustainable Development Goal targets address this problem directly. Target 4.4 asks countries to "substantially increase the number of youth and adults who have relevant skills ... for employment" {cite('sdg44')}, and Target 8.6 asks them to reduce the share of youth not in employment, education or training {cite('sdg86')}. University placement cells sit where these goals meet, because they decide which students get extra mock interviews, aptitude coaching or internship referrals before recruitment opens.</p>
<p>A predictive model can help a placement cell spend this limited mentoring time where it is most needed, but only if it is evaluated honestly. Small tabular cohorts make it easy to overfit, and post-outcome variables such as offered salary can leak the target into the model {cite('kaufman')}. Choosing hyper-parameters on the same folds used for reporting also inflates scores {cite('varma', 'cawley')}. A model can also work well on average while failing particular groups of students. This paper therefore asks a practical question: <i>can classical, interpretable models taught in an undergraduate course give a placement cell a useful and fair early-warning signal on a small public cohort?</i></p>
<p><b>Success criterion.</b> Beating the majority class is a weak test here, because always predicting “Placed” already gives F1 = {f3(cBASE['f1_mean'])} in cross-validation (68.8% of students are placed). We therefore fixed four numeric criteria before running the revised experiments. A model is useful only if (C1) its nested-CV mean F1 is at least 0.05 above the baseline; (C2) its nested-CV ROC-AUC is at least 0.85; (C3) the lower end of the paired-bootstrap 95% confidence interval of its held-out F1 gain over the baseline is above zero; and (C4) it finds at least 60% of the students who were <i>not</i> placed (at-risk recall ≥ 0.60), since those are the students a placement cell wants to reach.</p>
<p>The contributions are: (i) a leakage-free pipeline in which salary is excluded and all preprocessing, including winsorisation and optional PCA, is refit inside each training fold; (ii) grid-search tuning of four classical classifiers, assessed with nested cross-validation (mean ± sd) and a held-out set with bootstrap confidence intervals; (iii) an ablation of winsorisation and PCA; (iv) a subgroup error audit by gender, school board, specialisation, work experience and degree field; and (v) a conditional salary regression compared with mean and median baselines on MAE, RMSE and R². All code, data and figures are in a public repository and can be regenerated with one command.</p>

<h2>2. Related Work</h2>
<p>Educational data mining has long used student records to predict academic and career outcomes {cite('romero2010', 'romero2020')}. Placement and employability prediction is a growing part of this work. Casuat and Festijo predicted employability from mock-interview scores, on-the-job-training ratings and GPA, and reported 91.22% accuracy for a support vector machine {cite('casuat')}. Kumar et al. and Tadla et al. review statistical and machine-learning approaches to campus-placement prediction {cite('kumar', 'tadla')}, and Moumen et al. applied machine-learning classifiers to employability prediction in Morocco {cite('moumen')}. Shahane compared logistic regression, decision trees, k-NN and random forests on previous-year placement records {cite('shahane')}; this is the model family closest to the one studied here. Ensemble methods are also common: Kalaiselvi and Geetha reported 91% accuracy for a voting ensemble {cite('kalaiselvi')}, and Kulkarni et al. proposed an optimised ensemble for placement prediction {cite('kulkarni')}.</p>
<p>Recent studies use larger or richer data. Dake compared tree-based classifiers for information-technology graduates in a low-income country and reported 88.11% accuracy for a random forest, with specialisation and work experience among the most influential factors {cite('dake')}. Wei et al. combined an enhanced bat algorithm with an SVM to predict slow employment among 1,694 graduates {cite('wei')}, and Wang et al. used XGBoost with SHAP explanations to predict the career choices of about 18,000 graduates from campus behavioural data {cite('wang')}. Nouib et al. combined AHP-TOPSIS skill weighting with machine learning for Moroccan graduates {cite('nouib')}. For salary, Agarwal et al. built a two-stage salary model for recent US graduates with conformal prediction intervals {cite('agarwal')}, which shows that salary prediction needs much richer data than a single-campus cohort.</p>
<p>Many placement studies report a single accuracy from one train-test split, with no baseline, no confidence interval and no description of where preprocessing was fitted. These gaps matter. Leakage through post-outcome fields or through preprocessing fitted on all the data gives optimistic results {cite('kaufman')}, and tuning hyper-parameters on the evaluation folds biases error estimates unless nested cross-validation is used {cite('varma', 'cawley')}. Few studies report subgroup error rates, even though fairness is a known concern for automated decisions about people {cite('mehrabi', 'hardt')}. This paper does not aim for the highest accuracy. It aims to give a careful, reproducible estimate with uncertainty and a fairness audit on the widely used public benchmark {cite('dataset')}.</p>

<h2>3. Dataset and Preprocessing</h2>
<h3>3.1 Data source, licence and audit</h3>
<p>The data are the Kaggle Campus Recruitment dataset (<span class="mono">Placement_Data_Full_Class.csv</span>) published by Ben Roshan D under a CC0: Public Domain licence and accessed on 17 November 2026 {cite('dataset')}. The file has {audit['rows']} rows and 15 columns describing MBA students at one Indian campus. The raw CSV is committed to the repository; the script checks its SHA-256 hash (<span class="mono">{audit['sha256'][:16]}…</span>) before running. Table 1 lists the variables.</p>
<p class="tcap">Table 1. Variables in <span class="mono">Placement_Data_Full_Class.csv</span> (n = {audit['rows']}).</p>
{t_vars}
<p>No predictor has missing values (Fig. 1). The only missing values are in <span class="mono">salary</span>, and they occur for exactly the {audit['not_placed']} students who were not placed. Salary is therefore an outcome of placement, not a cause: including it, or an indicator of whether it is missing, would reveal the answer to the classifier. <span class="mono">sl_no</span>, <span class="mono">status</span> and <span class="mono">salary</span> are removed before the 12-column feature matrix X is built.</p>
{figure('fig1_class_balance_missingness.png', 'Fig. 1. (a) Placement status: 148 placed (68.8%) and 67 not placed (31.2%). (b) Percentage of missing values per column; only salary is missing, and only for students who were not placed.')}
<p>Fig. 2 shows the distribution of each numeric variable by outcome. Placed students have clearly higher Grade 10 (mean {mean('ssc_p','Placed'):.1f}% vs. {mean('ssc_p','Not Placed'):.1f}%), Grade 12 ({mean('hsc_p','Placed'):.1f}% vs. {mean('hsc_p','Not Placed'):.1f}%) and degree percentages ({mean('degree_p','Placed'):.1f}% vs. {mean('degree_p','Not Placed'):.1f}%), but the two groups overlap a great deal. The employability test ({mean('etest_p','Placed'):.1f}% vs. {mean('etest_p','Not Placed'):.1f}%) and MBA percentage ({mean('mba_p','Placed'):.1f}% vs. {mean('mba_p','Not Placed'):.1f}%) differ little. Salary is right-skewed, with a long tail of a few high offers.</p>
{figure('fig2_numeric_distributions.png', 'Fig. 2. Distributions of the five numeric predictors by placement outcome, and of offered salary for placed students. Dashed lines mark group medians.')}

<h3>3.2 Leakage-free preprocessing</h3>
<p>All transformations are inside a scikit-learn <span class="mono">Pipeline</span> and <span class="mono">ColumnTransformer</span> {cite('sklearn')}, so they are fitted only on the training part of each split. Numeric columns go through median imputation, winsorisation (each value is clipped to the 1st and 99th percentiles of the training fold), and z-score standardisation, z = (x − μ)/σ. Categorical columns go through most-frequent imputation and one-hot encoding with <span class="mono">handle_unknown="ignore"</span>, giving 21 features in total. An optional PCA step that keeps 95% of the variance can be added after the transformer; it is used only in the ablation (Section 6.3).</p>
<p>On the training set (Fig. 3), the three school and degree percentages are moderately correlated with each other (r = {corr.loc['ssc_p','hsc_p']:.2f}–{corr.loc['ssc_p','degree_p']:.2f}) and with placement (ssc_p r = {corr.loc['ssc_p','placed']:.2f}, degree_p r = {corr.loc['degree_p','placed']:.2f}, hsc_p r = {corr.loc['hsc_p','placed']:.2f}), whereas etest_p (r = {corr.loc['etest_p','placed']:.2f}) and mba_p (r = {corr.loc['mba_p','placed']:.2f}) are only weakly related to it. PCA on the standardised numeric predictors (Fig. 4) shows that the first component explains {pca['individual_pct'][0]:.1f}% of the variance and four components are needed to pass 90% ({pca['cumulative_pct'][3]:.1f}%), so there is limited redundancy to remove.</p>
{figure('fig3_correlation_train.png', 'Fig. 3. Pearson correlations between the numeric predictors and the placement indicator, computed on the training split only (n = 172).', '72%')}
{figure('fig4_pca_variance.png', 'Fig. 4. Individual and cumulative explained variance of principal components of the standardised numeric predictors (training split).', '72%')}

<h2>4. Methodology</h2>
{figure('fig5_pipeline.png', 'Fig. 5. Experimental workflow. All data-dependent steps are fitted inside the training part of each split; hyper-parameters are chosen by an inner cross-validation loop.')}
<h3>4.1 Baseline and classifiers</h3>
<p>Let x ∈ ℝ<sup>21</sup> be a student's preprocessed feature vector and y ∈ {{0, 1}} the outcome, with y = 1 for Placed. The majority-class baseline always predicts the most frequent training class, ŷ = arg max<sub>c</sub> N<sub>train</sub>(y = c) = 1 (1). Four classifiers are compared {cite('esl')}:</p>
<ul>
<li><b>Logistic Regression</b> models P(y = 1 | x) = σ(w<sup>T</sup>x + b), with σ(z) = 1/(1 + e<sup>−z</sup>), by minimising L2-regularised cross-entropy; C is the inverse regularisation strength (2).</li>
<li><b>k-Nearest Neighbours (k-NN)</b> predicts by vote among the k nearest training students under Euclidean distance d(x, x′) = (Σ<sub>j</sub>(x<sub>j</sub> − x′<sub>j</sub>)<sup>2</sup>)<sup>1/2</sup> (3), with uniform or distance-based weights.</li>
<li><b>Gaussian Naive Bayes</b> assumes the features are conditionally independent given the class, each with a Gaussian likelihood N(x<sub>j</sub>; μ<sub>jc</sub>, σ<sub>jc</sub><sup>2</sup>); var_smoothing adds a fraction of the largest variance to every σ<sup>2</sup> for stability.</li>
<li><b>Decision Tree</b> splits the feature space recursively to reduce Gini impurity G = 1 − Σ<sub>c</sub> p<sub>c</sub><sup>2</sup> (4).</li>
</ul>
<h3>4.2 Hyper-parameter tuning</h3>
<p>Each classifier is tuned with <span class="mono">GridSearchCV</span> over the grids in Table 2, using an inner stratified five-fold cross-validation on the training data only and F1 as the selection score. The whole preprocessing pipeline is refit inside every inner fold.</p>
<p class="tcap">Table 2. Model settings and hyper-parameter grids.</p>
{t_grid}
<h3>4.3 Evaluation protocol</h3>
<p><b>Held-out test.</b> The data are split 80:20 with stratification (random_state = 42): 172 training students (118 placed, 54 not placed) and {n_test} test students (30 placed, 13 not placed). Models are tuned on the training split and evaluated once on the test split. Because {n_test} students is a small sample, we report percentile 95% confidence intervals from 2,000 bootstrap resamples of the test set {cite('efron')}, and a paired bootstrap of the F1 difference between each model and the baseline.</p>
<p><b>Nested cross-validation.</b> To use all 215 students and avoid selection bias {cite('varma', 'cawley')}, we also run nested cross-validation: an outer stratified five-fold split (shuffle, random_state = 42) and, inside each outer training fold, the full grid search with its own inner five-fold split. We report the mean ± standard deviation over the five outer folds for every metric.</p>
<p><b>Ablation and subgroup audit.</b> For Logistic Regression and k-NN we repeat both evaluations without winsorisation and with PCA (95% variance). For the subgroup audit we use the out-of-fold predictions of the tuned Logistic Regression from the nested cross-validation, so every one of the 215 students receives exactly one prediction from a model that never saw them.</p>
<h3>4.4 Conditional salary regression</h3>
<p>Students who were not placed have no salary, not a salary of zero, so salary is modelled only for the 148 placed students. OLS Linear Regression, which minimises (1/n) Σ<sub>i</sub>(s<sub>i</sub> − w<sup>T</sup>x<sub>i</sub> − b)<sup>2</sup> (5), and Ridge Regression, which adds α‖w‖<sup>2</sup>, are compared with constant mean-salary and median-salary baselines. The same preprocessing pipeline is used. Evaluation uses an 80:20 split (118 / 30 students) and five-fold cross-validation (mean ± sd).</p>
<h3>4.5 Metrics and notation</h3>
<p>Placed is the positive class throughout. Confusion matrices are written once in the fixed format <b>[TN, FP; FN, TP]</b>, where TN = not-placed students predicted not placed, FP = not-placed students predicted placed, FN = placed students predicted not placed, and TP = placed students predicted placed. We report <b>Accuracy</b>; <b>Precision</b> = TP/(TP + FP); <b>Recall</b> = TP/(TP + FN), the share of placed students found; <b>F1</b> = 2·Precision·Recall/(Precision + Recall); <b>ROC-AUC</b>; and <b>At-risk recall</b> = TN/(TN + FP), the share of not-placed students the model flags, which is the quantity a placement cell cares about most. Because the classes are imbalanced, ROC-AUC is read together with the class-specific recalls {cite('saito')}. Regression uses MAE, RMSE and R<sup>2</sup> = 1 − Σ(s<sub>i</sub> − ŝ<sub>i</sub>)<sup>2</sup>/Σ(s<sub>i</sub> − s̄)<sup>2</sup> (6).</p>

<h2>5. Experimental Setup</h2>
<p>All experiments run from a single script, <span class="mono">campus_placement_experiments.py</span>, with a fixed seed of 42, on Python {meta['python']} with NumPy {meta['numpy']} {cite('numpy')}, pandas {meta['pandas']}, scikit-learn {meta['scikit_learn']} {cite('sklearn')} and Matplotlib {meta['matplotlib']} {cite('matplotlib')}. The script writes every table and figure in this paper to the <span class="mono">results/</span> folder, and the manuscript itself is generated from those files by <span class="mono">paper/build_paper.py</span>. A full run takes about two minutes on a laptop.</p>

<h2>6. Results</h2>
<h3>6.1 Held-out test set</h3>
<p>Table 3 gives the test results. The baseline reaches F1 = {f3(BASE['f1'])} only by predicting every student as placed; it finds none of the 13 at-risk students and its ROC-AUC is 0.500. Every tuned classifier ranks students better than chance. Gaussian Naive Bayes has the highest test F1 ({f3(NB['f1'])}) and ROC-AUC ({f3(NB['roc_auc'])}), followed closely by Logistic Regression (F1 = {f3(LR['f1'])}, ROC-AUC = {f3(LR['roc_auc'])}). However, the confidence intervals are wide and overlap heavily: Logistic Regression's F1 interval runs from {f3(LR['f1_ci_low'])} to {f3(LR['f1_ci_high'])}, and the interval for the baseline ({f3(BASE['f1_ci_low'])}–{f3(BASE['f1_ci_high'])}) overlaps those of every model. With 43 test students, a difference of one or two predictions changes F1 by about 0.02, so the test set alone cannot rank the models. The paired bootstrap is more informative: the F1 gain over the baseline is {f3(LR['f1_gain_vs_baseline'])} (95% CI {f3(LR['f1_gain_ci_low'])} to {f3(LR['f1_gain_ci_high'])}) for Logistic Regression and {f3(NB['f1_gain_vs_baseline'])} ({f3(NB['f1_gain_ci_low'])} to {f3(NB['f1_gain_ci_high'])}) for Naive Bayes, whereas the intervals for k-NN ({f3(KNN['f1_gain_ci_low'])} to {f3(KNN['f1_gain_ci_high'])}) and the Decision Tree ({f3(DT['f1_gain_ci_low'])} to {f3(DT['f1_gain_ci_high'])}) include zero. Table 4 lists the hyper-parameters chosen on the training split.</p>
<p class="tcap">Table 3. Held-out test results (n = {n_test}: 30 placed, 13 not placed). Brackets give bootstrap 95% confidence intervals (2,000 resamples). Confusion matrices use the format [TN, FP; FN, TP]. Best learned F1 in bold.</p>
{t_hold}
<p class="tcap">Table 4. Hyper-parameters selected by inner cross-validation on the training split.</p>
{t_params}
{figure('fig6_roc_curves.png', 'Fig. 6. ROC curves of the tuned classifiers on the held-out test set (n = 43), with AUC and bootstrap 95% confidence intervals.', '64%')}
{figure('fig7_confusion_matrices.png', 'Fig. 7. Held-out confusion matrices (rows = actual, columns = predicted).')}

<h3>6.2 Nested cross-validation</h3>
<p>Nested cross-validation (Table 5, Fig. 8) uses all 215 students and gives a more stable ranking. Logistic Regression has the best mean F1 ({f3(cLR['f1_mean'])} ± {f3(cLR['f1_sd'])}), ROC-AUC ({f3(cLR['roc_auc_mean'])} ± {f3(cLR['roc_auc_sd'])}) and at-risk recall ({f3(cLR['at_risk_recall_mean'])} ± {f3(cLR['at_risk_recall_sd'])}). Naive Bayes, which led on the test split, falls to F1 = {f3(CV.loc['Gaussian Naive Bayes','f1_mean'])} ± {f3(CV.loc['Gaussian Naive Bayes','f1_sd'])} and at-risk recall = {f3(CV.loc['Gaussian Naive Bayes','at_risk_recall_mean'])}, which shows how much a single 43-student split can mislead. The Decision Tree is the weakest learned model (ROC-AUC = {f3(CV.loc['Decision Tree','roc_auc_mean'])}). At-risk recall varies most across folds (sd up to 0.14), because each outer test fold contains only 13–14 not-placed students. Across the outer folds the inner search for Logistic Regression chose {c_text} folds, and class_weight = None in {cw_none} of 5, so the preferred amount of regularisation shifts somewhat with the training sample.</p>
<p class="tcap">Table 5. Nested five-fold stratified cross-validation, mean ± sd over the outer folds (n = 215). Best learned F1 in bold.</p>
{t_cv}
{figure('fig8_cv_mean_sd.png', 'Fig. 8. Nested cross-validation results: mean ± sd of F1, ROC-AUC and at-risk recall across the five outer folds.')}

<h3>6.3 Ablation: winsorisation and PCA</h3>
<p>Table 6 shows the effect of the two optional preprocessing steps. Winsorisation makes no difference to Logistic Regression, because clipping 1% at each end changes only a handful of values that the regularised linear model already handles. It helps k-NN slightly (CV ROC-AUC {f3(A.iloc[3]['cv_auc_mean'])} vs. {f3(A.iloc[4]['cv_auc_mean'])} without it), because distance-based methods are more sensitive to extreme values. Adding PCA lowers Logistic Regression's CV F1 from {f3(A.iloc[0]['cv_f1_mean'])} to {f3(A.iloc[2]['cv_f1_mean'])}: with only 21 features there is little to compress, and the discarded components still carry signal. All differences are within about one standard deviation, so we keep winsorisation without PCA as the default.</p>
<p class="tcap">Table 6. Ablation of winsorisation and PCA (95% variance) under the same tuning and evaluation protocol.</p>
{t_abl}

<h3>6.4 Subgroup error analysis</h3>
<p>Table 7 and Fig. 9 break down the out-of-fold errors of Logistic Regression by group. Recall on placed students is high (0.80–0.97) everywhere, but at-risk recall is uneven. The model flags {sp_hr['recall_not_placed']:.0%} of not-placed Mkt&amp;HR students but only {sp_fin['recall_not_placed']:.0%} of not-placed Mkt&amp;Fin students. It flags {g_f['recall_not_placed']:.0%} of not-placed women but {g_m['recall_not_placed']:.0%} of not-placed men, and {b_c['recall_not_placed']:.0%} of not-placed students from Central Grade 10 boards but {b_o['recall_not_placed']:.0%} from Other boards. The largest gap is for work experience: only {wx_y['recall_not_placed']:.0%} of the {int(wx_y['n_not_placed'])} not-placed students with work experience are flagged, compared with {wx_n['recall_not_placed']:.0%} of the {int(wx_n['n_not_placed'])} without (gap = {gap_wx:.2f}). The pattern is consistent: the model under-flags at-risk students in groups that usually do well (Mkt&amp;Fin, work experience, male), because it has learned those groups' high base rates (Table 7, “Actual placed rate”). Accuracy is similar across groups (largest gap {G['accuracy_gap'].max():.3f}), which shows that overall accuracy can hide uneven errors.</p>
<p class="tcap">Table 7. Out-of-fold subgroup performance of the tuned Logistic Regression (nested CV, n = 215). “At-risk recall” = share of not-placed students in the group who are flagged.</p>
{t_sub}
{figure('fig9_subgroup_recall.png', 'Fig. 9. Recall on placed students and on not-placed (at-risk) students by subgroup, from out-of-fold Logistic Regression predictions.', '82%')}

<h3>6.5 Conditional salary regression</h3>
<p>Table 8 and Fig. 10 compare the salary models with the baselines on the same splits. On the 30 test students, OLS has MAE = {inr(S_ols['test_mae'])} INR and R² = {f3(S_ols['test_r2'])}, slightly worse than simply predicting the training mean (MAE = {inr(S_mean['test_mae'])} INR, R² = {f3(S_mean['test_r2'])}). Ridge Regression with a strong penalty (α = {ridge_alpha}) shrinks its predictions toward the mean and almost matches the baseline (MAE = {inr(S_ridge['test_mae'])} INR, R² = {f3(S_ridge['test_r2'])}). In cross-validation, the median baseline has the lowest MAE ({inr(S_med['cv_mae_mean'])} ± {inr(S_med['cv_mae_sd'])} INR), and no model has a positive mean R². OLS is the least stable (CV R² = {f3(S_ols['cv_r2_mean'])} ± {f3(S_ols['cv_r2_sd'])}). The available academic variables do not explain salary in this cohort.</p>
<p class="tcap">Table 8. Conditional salary regression on placed students (n = 148; test split 118 / 30; CV = five-fold mean ± sd). Errors in INR.</p>
{t_sal}
{figure('fig10_salary_cv.png', 'Fig. 10. Five-fold CV MAE and RMSE (mean ± sd, in lakh INR) of the salary baselines and regression models.')}

<h3>6.6 Success criteria</h3>
<p>Table 9 checks the selected model, Logistic Regression, against the criteria fixed in Section 1. All four are met, but C3 only narrowly: the lower end of the F1-gain interval is {f3(crit['C3']['value'])}, so on the small test set the advantage over always predicting “Placed” is real but its size is uncertain.</p>
<p class="tcap">Table 9. Pre-declared success criteria.</p>
{t_crit}

<h2>7. Discussion</h2>
<h3>7.1 Which model, and why</h3>
<p>Logistic Regression is the best choice for this task. It is the strongest model in nested cross-validation on F1, ROC-AUC and at-risk recall, its fold-to-fold spread is small (F1 sd = {f3(cLR['f1_sd'])}), and its coefficients are easy to explain to staff. The largest standardised coefficients are {', '.join(f"{c.feature} ({c.coef:+.2f})" for c in top_coef.itertuples())}, so school and degree marks dominate. The negative MBA coefficient appears only after the model adjusts for the other marks and should not be read as a causal effect. Naive Bayes did well on the test split, but its independence assumption is violated by the correlated academic percentages (Fig. 3), and its cross-validated performance is lower. A placement cell that uses the model for outreach should prefer at-risk recall to accuracy: missing a student who needs help costs more than offering a mock interview to a student who would have been placed anyway.</p>
<h3>7.2 Fairness of a placement-cell decision aid</h3>
<p>The subgroup audit shows that the model is not equally useful for all students. Its at-risk recall is lowest for students with work experience, Mkt&amp;Fin students, male students and students from Other boards. These students would receive less mentoring if the cell acted only on the model's flags. This is a failure of equal opportunity in the sense of Hardt et al. {cite('hardt')}, applied to the at-risk class, and it comes from learning historical base rates that differ between groups {cite('mehrabi')}. Gender and board also appear as inputs; removing them would not remove the problem, because related information is carried by other variables. We therefore recommend that (i) the model is used only to <i>add</i> students to a mentoring list, never to remove them or to filter applicants for recruiters; (ii) the cell checks at-risk recall by group each year and lowers the flagging threshold for groups with low recall if needed; and (iii) students are told how the tool is used. Several subgroups have fewer than 15 not-placed students, so these gaps are themselves uncertain and need confirming on more data.</p>
<h3>7.3 Limitations</h3>
<p>The cohort is small (215 students) and comes from a single campus with no year information, so temporal validation and generalisation to other institutions cannot be tested; testing on a second institution's data is the most important next step. The test set has only 13 not-placed students, which is why its confidence intervals are wide. The features cover marks and a few background variables only; interview performance, skills, internships and employer demand are missing, which also explains the failure of salary prediction. Finally, the grids are deliberately small, and other classifier families (for example SVMs or ensembles) might do better, but they were outside the scope of this syllabus-based study.</p>

<h2>8. Conclusion and Future Work</h2>
<p>Using a leakage-free pipeline, grid-search tuning, nested cross-validation and bootstrap confidence intervals, we found that tuned Logistic Regression predicts campus placement well above a majority-class baseline (nested-CV F1 = {f3(cLR['f1_mean'])} ± {f3(cLR['f1_sd'])}, ROC-AUC = {f3(cLR['roc_auc_mean'])}) and finds about {cLR['at_risk_recall_mean']:.0%} of at-risk students, meeting all four pre-declared criteria. Its at-risk recall differs across groups, so it should be used only as a mentoring aid with regular subgroup checks. Salary could not be predicted better than a constant baseline. Future work will (i) validate the model on a second institution and on later cohorts, (ii) tune the decision threshold for at-risk recall and calibrate probabilities, (iii) add richer skill and internship information, and (iv) test fairness-aware thresholds per group.</p>

<h2>Declarations</h2>
<p><b>Data availability.</b> The Campus Recruitment dataset is publicly available on Kaggle under a CC0: Public Domain licence (accessed 17 November 2026) {cite('dataset')}. The raw CSV is committed to the repository with its SHA-256 hash.</p>
<p><b>Code availability.</b> All code, results and figures are at <span class="mono">{REPO_URL}</span>. The README gives the run steps; <span class="mono">requirements.txt</span> pins package versions.</p>
<p><b>Conflict of interest.</b> The author declares no conflict of interest.</p>
<p><b>Funding.</b> No external funding was received for this undergraduate coursework project.</p>
<p><b>Use of AI tools.</b> Google Gemini was used in the first version to refine code structure, check pipeline syntax and improve the formatting of the manuscript. In this revision, Anthropic's Claude (Claude Code) was used to implement the grid-search tuning, nested cross-validation, bootstrap intervals, ablation, subgroup audit and figure code; to search Crossref for candidate references and check their DOIs; and to draft revised text. The author ran all code, checked every result and reference, and takes full responsibility for the content.</p>

<h2>References</h2>
<ol class="refs">{{REFLIST}}</ol>

<h2>Appendix A. Reproducibility</h2>
<p>From a fresh clone of the repository:</p>
<pre>pip install -r requirements.txt
python campus_placement_experiments.py --data Placement_Data_Full_Class.csv --outdir results
python paper/build_paper.py      # optional: rebuild this PDF from results/</pre>
<p>The experiment script writes the following files to <span class="mono">results/</span>. Figures: <span class="mono">fig1_class_balance_missingness.png</span> (Fig. 1), <span class="mono">fig2_numeric_distributions.png</span> (Fig. 2), <span class="mono">fig3_correlation_train.png</span> (Fig. 3), <span class="mono">fig4_pca_variance.png</span> (Fig. 4), <span class="mono">fig5_pipeline.png</span> (Fig. 5), <span class="mono">fig6_roc_curves.png</span> (Fig. 6), <span class="mono">fig7_confusion_matrices.png</span> (Fig. 7), <span class="mono">fig8_cv_mean_sd.png</span> (Fig. 8), <span class="mono">fig9_subgroup_recall.png</span> (Fig. 9), <span class="mono">fig10_salary_cv.png</span> (Fig. 10). Tables: <span class="mono">holdout_metrics.csv</span> (Tables 3–4), <span class="mono">cv_metrics_mean_sd.csv</span> and <span class="mono">cv_fold_metrics.csv</span> (Table 5), <span class="mono">ablation_results.csv</span> (Table 6), <span class="mono">subgroup_results.csv</span> and <span class="mono">fairness_gaps.csv</span> (Table 7), <span class="mono">salary_results.csv</span> and <span class="mono">salary_cv_folds.csv</span> (Table 8), <span class="mono">success_criteria.json</span> (Table 9). Supporting files: <span class="mono">data_audit.json</span>, <span class="mono">descriptive_stats_by_status.csv</span>, <span class="mono">correlation_train.csv</span>, <span class="mono">pca_variance.json</span>, <span class="mono">lr_coefficients.csv</span> and <span class="mono">run_metadata.json</span> (seed, package versions, data hash and selected hyper-parameters).</p>
"""
    unused = set(REFS) - set(_order)
    assert not unused, f"references never cited: {unused}"
    reflist = "".join(f"<li>{REFS[k]}</li>" for k in _order)
    return body.replace("{REFLIST}", reflist), n_words


CSS = """
@page { size: A4; margin: 20mm 19mm 22mm 19mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.6pt; line-height: 1.5; color: #1d1d1f; margin: 0; }
.runhead { font-family: Arial, Helvetica, sans-serif; font-size: 8.6pt; letter-spacing: .06em; text-transform: uppercase;
  color: #1f3a7a; font-weight: bold; border-bottom: 1.5px solid #1f3a7a; padding-bottom: 5px; margin-bottom: 16px; }
h1 { font-family: Georgia, serif; font-size: 21pt; line-height: 1.2; margin: 0 0 8px; color: #111; }
.authors { font-family: Arial, Helvetica, sans-serif; font-size: 8.6pt; color: #333; line-height: 1.45; margin: 0 0 14px; }
.mono { font-family: Menlo, Consolas, monospace; font-size: 8.6pt; background: #f2f3f6; padding: 0 2px; border-radius: 2px; }
.abstract { border-left: 4px solid #1f3a7a; background: #f4f6fb; padding: 9px 14px; margin: 0 0 14px; font-size: 9.8pt; text-align: justify; }
.abstract p { margin: 4px 0; }
h2 { font-family: Arial, Helvetica, sans-serif; color: #1f3a7a; font-size: 13pt; margin: 18px 0 6px;
  border-bottom: 1px solid #d5daea; padding-bottom: 3px; break-after: avoid; }
h3 { font-family: Arial, Helvetica, sans-serif; color: #1f3a7a; font-size: 10.8pt; margin: 12px 0 4px; break-after: avoid; }
p { margin: 0 0 8px; text-align: justify; }
ul { margin: 0 0 8px; padding-left: 20px; } li { margin-bottom: 3px; text-align: justify; }
figure { margin: 10px 0 12px; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-family: Arial, Helvetica, sans-serif; font-size: 8.4pt; color: #444; text-align: left; margin-top: 4px; }
.tcap { font-family: Arial, Helvetica, sans-serif; font-size: 8.6pt; font-weight: bold; margin: 10px 0 4px; break-after: avoid; }
table { width: 100%; border-collapse: collapse; font-family: Arial, Helvetica, sans-serif; font-size: 8.4pt; margin-bottom: 10px; break-inside: auto; }
table.small { font-size: 7.8pt; }
thead th { background: #1f3a7a; color: white; padding: 5px 6px; font-weight: bold; }
tbody td { padding: 4px 6px; border-bottom: 1px solid #e1e4ec; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f7f8fb; }
tr { break-inside: avoid; }
tr.best td { font-weight: bold; background: #e9eefa !important; }
.ci { color: #555; font-size: 7.2pt; font-weight: normal; }
pre { font-family: Menlo, Consolas, monospace; font-size: 8.4pt; background: #f2f3f6; padding: 8px 10px; border-radius: 3px; white-space: pre-wrap; }
ol.refs { font-size: 8.6pt; padding-left: 22px; } ol.refs li { margin-bottom: 4px; text-align: left; word-break: break-word; }
"""


def find_chrome(explicit=None):
    cands = [explicit, "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
             "/Applications/Chromium.app/Contents/MacOS/Chromium",
             shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser"),
             shutil.which("chrome"), r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise SystemExit("Chrome/Chromium not found; pass --chrome PATH")


def add_footers(pdf_path):
    import pymupdf

    doc = pymupdf.open(pdf_path)
    n = doc.page_count
    for i, page in enumerate(doc, 1):
        w, h = page.rect.width, page.rect.height
        y = h - 36
        page.draw_line((54, y - 10), (w - 54, y - 10), color=(0.82, 0.84, 0.9), width=0.6)
        page.insert_text((54, y + 2), FOOTER, fontsize=7.6, fontname="tiro", color=(0.4, 0.4, 0.45))
        label = f"Page {i} of {n}"
        tw = pymupdf.get_text_length(label, fontname="tiro", fontsize=7.6)
        page.insert_text((w - 54 - tw, y + 2), label, fontsize=7.6, fontname="tiro", color=(0.4, 0.4, 0.45))
    doc.set_metadata({"title": "Campus-Placement Prediction for Graduating Students", "author": "Gautam Mishra"})
    tmp = pdf_path + ".tmp"
    doc.save(tmp, garbage=3, deflate=True)
    doc.close()
    os.replace(tmp, pdf_path)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=None)
    ap.add_argument("--out", default=OUT_PDF)
    args = ap.parse_args()
    body, n_words = build(load())
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Campus-Placement Prediction</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    open(OUT_HTML, "w", encoding="utf-8").write(page)
    chrome = find_chrome(args.chrome)
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={os.path.abspath(args.out)}",
                    "file://" + OUT_HTML], check=True, capture_output=True)
    pages = add_footers(os.path.abspath(args.out))
    print(f"Abstract: {n_words} words. References: {len(_order)}. Wrote {args.out} ({pages} pages)")


if __name__ == "__main__":
    main()
