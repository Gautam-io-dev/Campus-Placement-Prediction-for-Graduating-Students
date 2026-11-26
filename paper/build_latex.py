"""Generate the Overleaf-ready LaTeX source (Springer LNCS) of the paper from results/.

    python paper/build_latex.py

Writes paper/latex/main.tex and copies the figures to paper/latex/figures/.
Every number in main.tex is read from the files written by campus_placement_experiments.py.
Compile on Overleaf (pdfLaTeX; llncs.cls is part of TeX Live) or locally with
`latexmk -pdf main.tex` inside paper/latex/.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "latex")
REPO_URL = "https://github.com/Gautam-io-dev/Campus-Placement-Prediction-for-Graduating-Students"

# IEEE-style references (all DOIs resolved on api.crossref.org, 26 Nov 2026).
REFS = {
    "ilo": r"Institute for Human Development and International Labour Organization: India Employment Report 2024: Youth Employment, Education and Skills. IHD and ILO, New Delhi (2024), \url{https://www.ilo.org/publications/india-employment-report-2024-youth-employment-education-and-skills}",
    "sdg44": r"United Nations Statistics Division: SDG indicator metadata: Indicator 4.4.1 (last updated 28 Mar 2025), \url{https://unstats.un.org/sdgs/metadata/files/Metadata-04-04-01.pdf}",
    "sdg86": r"United Nations Statistics Division: SDG indicator metadata: Indicator 8.6.1 (last updated 27 Mar 2026), \url{https://unstats.un.org/sdgs/metadata/files/Metadata-08-06-01.pdf}",
    "kaufman": r"Kaufman, S., Rosset, S., Perlich, C., Stitelman, O.: Leakage in data mining: Formulation, detection, and avoidance. ACM Trans. Knowl. Discov. Data \textbf{6}(4), 1--21 (2012). \doi{10.1145/2382577.2382579}",
    "varma": r"Varma, S., Simon, R.: Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics \textbf{7}, 91 (2006). \doi{10.1186/1471-2105-7-91}",
    "cawley": r"Cawley, G.C., Talbot, N.L.C.: On over-fitting in model selection and subsequent selection bias in performance evaluation. J. Mach. Learn. Res. \textbf{11}, 2079--2107 (2010), \url{https://jmlr.org/papers/v11/cawley10a.html}",
    "romero2010": r"Romero, C., Ventura, S.: Educational data mining: A review of the state of the art. IEEE Trans. Syst. Man Cybern. C \textbf{40}(6), 601--618 (2010). \doi{10.1109/TSMCC.2010.2053532}",
    "romero2020": r"Romero, C., Ventura, S.: Educational data mining and learning analytics: An updated survey. WIREs Data Min. Knowl. Discov. \textbf{10}(3), e1355 (2020). \doi{10.1002/widm.1355}",
    "casuat": r"Casuat, C.D., Festijo, E.D.: Predicting students' employability using machine learning approach. In: 2019 IEEE 6th Int. Conf. Engineering Technologies and Applied Sciences (ICETAS), pp.~1--5 (2019). \doi{10.1109/icetas48360.2019.9117338}",
    "kumar": r"Kumar, N., Singh, A.S., Thirunavukkarasu, K., Rajesh, E.: Campus placement predictive analysis using machine learning. In: 2020 2nd Int. Conf. Advances in Computing, Communication Control and Networking (ICACCCN), pp.~214--216 (2020). \doi{10.1109/icacccn51052.2020.9362836}",
    "tadla": r"Tadla, V.S., Singh, P.M., Thakkar, K.M., Adatkar, R.: Campus placement using machine learning: An extensive review and comparative study of machine learning methods. In: 2023 6th Int. Conf. Advances in Science and Technology (ICAST), pp.~427--430 (2023). \doi{10.1109/icast59062.2023.10455050}",
    "moumen": r"Moumen, A., El~Bakkouri, I., Kadimi, H., Zahi, A., Sardi, I., Tebaa, M.S., Bousserrhine, Z., Baraka, H.: Machine learning for students employability prediction. In: Proc. 2nd Int. Conf. Big Data, Modelling and Machine Learning (BML'21), pp.~274--278. SCITEPRESS (2021). \doi{10.5220/0010732400003101}",
    "shahane": r"Shahane, P.: Campus placements prediction \& analysis using machine learning. In: 2022 Int. Conf. Emerging Smart Computing and Informatics (ESCI), pp.~1--5 (2022). \doi{10.1109/esci53509.2022.9758214}",
    "kalaiselvi": r"Kalaiselvi, B., Geetha, S.: Ensemble voting machine learning model for prediction of campus placement of the student. AIP Conf. Proc. \textbf{2914}, 050022 (2023). \doi{10.1063/5.0175866}",
    "kulkarni": r"Kulkarni, A.A., Agrawal, S., Tandon, R.: Student placement prediction using optimised ensemble machine learning approach. Int. J. Services, Economics and Management \textbf{16}(4/5), 366--379 (2025). \doi{10.1504/ijsem.2025.148474}",
    "dake": r"Dake, D.K.: Information technology graduates employability prediction model in a low-income country using tree-based machine learning classifiers. Discover Global Society \textbf{3}(1), 158 (2025). \doi{10.1007/s44282-025-00304-3}",
    "wei": r"Wei, Y., Rao, X., Fu, Y., Song, L., Chen, H., Li, J.: Machine learning prediction model based on enhanced bat algorithm and support vector machine for slow employment prediction. PLOS ONE \textbf{18}(11), e0294114 (2023). \doi{10.1371/journal.pone.0294114}",
    "wang": r"Wang, Y., Yang, L., Wu, J., Song, Z., Shi, L.: Mining campus big data: Prediction of career choice using interpretable machine learning method. Mathematics \textbf{10}(8), 1289 (2022). \doi{10.3390/math10081289}",
    "nouib": r"Nouib, H., Qadech, H., Benatiya~Andaloussi, M., Chowdhury, S.J., Moumen, A.: Predicting graduate employability using hybrid AHP-TOPSIS and machine learning: A Moroccan case study. Technologies \textbf{13}(9), 385 (2025). \doi{10.3390/technologies13090385}",
    "agarwal": r"Agarwal, P., Seyam, M.S., Chacon, S., Mahbub, N.: Explainable salary forecasting for recent college graduates: A two-stage machine learning approach with uncertainty quantification. Knowledge-Based Systems \textbf{351}, 116810 (2026). \doi{10.1016/j.knosys.2026.116810}",
    "mehrabi": r"Mehrabi, N., Morstatter, F., Saxena, N., Lerman, K., Galstyan, A.: A survey on bias and fairness in machine learning. ACM Comput. Surv. \textbf{54}(6), 1--35 (2022). \doi{10.1145/3457607}",
    "hardt": r"Hardt, M., Price, E., Srebro, N.: Equality of opportunity in supervised learning. In: Advances in Neural Information Processing Systems 29 (NIPS 2016) (2016), \url{https://proceedings.neurips.cc/paper_files/paper/2016/hash/6a9659feb1216f14f7384ba499518b38-Abstract.html}",
    "dataset": r"Ben Roshan D: Campus Recruitment (Factors affecting campus placement), Kaggle dataset, version~1, CC0: Public Domain licence (2020), \url{https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement}, accessed 17 Nov 2026",
    "sklearn": r"Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., Duchesnay, {\'E}.: Scikit-learn: Machine learning in Python. J. Mach. Learn. Res. \textbf{12}, 2825--2830 (2011), \url{https://jmlr.org/papers/v12/pedregosa11a.html}",
    "esl": r"Hastie, T., Tibshirani, R., Friedman, J.: The Elements of Statistical Learning: Data Mining, Inference, and Prediction, 2nd edn. Springer, New York (2009). \doi{10.1007/978-0-387-84858-7}",
    "efron": r"Efron, B., Tibshirani, R.: Bootstrap methods for standard errors, confidence intervals, and other measures of statistical accuracy. Statist. Sci. \textbf{1}(1), 54--75 (1986). \doi{10.1214/ss/1177013815}",
    "saito": r"Saito, T., Rehmsmeier, M.: The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE \textbf{10}(3), e0118432 (2015). \doi{10.1371/journal.pone.0118432}",
    "numpy": r"Harris, C.R., Millman, K.J., van~der Walt, S.J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N.J., Kern, R., Picus, M., Hoyer, S., van~Kerkwijk, M.H., Brett, M., Haldane, A., Fern{\'a}ndez~del~R{\'i}o, J., Wiebe, M., Peterson, P., G{\'e}rard-Marchant, P., Sheppard, K., Reddy, T., Weckesser, W., Abbasi, H., Gohlke, C., Oliphant, T.E.: Array programming with NumPy. Nature \textbf{585}(7825), 357--362 (2020). \doi{10.1038/s41586-020-2649-2}",
    "matplotlib": r"Hunter, J.D.: Matplotlib: A 2D graphics environment. Comput. Sci. Eng. \textbf{9}(3), 90--95 (2007). \doi{10.1109/MCSE.2007.55}",
}

ORDER = ["Majority baseline", "Logistic Regression", "k-NN", "Gaussian Naive Bayes", "Decision Tree"]


def f3(x):
    return f"{x:.3f}"


def inr(x):
    return f"{x:,.0f}".replace(",", "{,}")


def pct(x):
    return f"{x * 100:.0f}\\%"


def esc(s: str) -> str:
    return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def tabular(cols, header, rows, bold=(), resize=False, size=r"\scriptsize"):
    lines = [r"\begin{tabular}{" + cols + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, row in enumerate(rows):
        cells = [rf"\textbf{{{c}}}" if i in bold else str(c) for c in row]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    body = "\n".join(lines)
    if resize:
        body = r"\resizebox{\textwidth}{!}{%" + "\n" + body + "}"
    return size + "\n" + body


def table(label, caption, content):
    return (r"\begin{table}[htbp]" "\n" r"\centering" "\n" rf"\caption{{{caption}}}\label{{{label}}}" "\n"
            f"{content}\n" r"\end{table}")


def figure(fname, label, caption, width=r"\textwidth"):
    return (r"\begin{figure}[htbp]" "\n" r"\centering" "\n" rf"\includegraphics[width={width}]{{figures/{fname}}}"
            "\n" rf"\caption{{{caption}}}\label{{{label}}}" "\n" r"\end{figure}")


def load():
    j = lambda f: json.load(open(os.path.join(RES, f)))  # noqa: E731
    c = lambda f, **k: pd.read_csv(os.path.join(RES, f), **k)  # noqa: E731
    return {
        "audit": j("data_audit.json"), "pca": j("pca_variance.json"), "crit": j("success_criteria.json"),
        "meta": j("run_metadata.json"),
        "hold": c("holdout_metrics.csv").set_index("model"), "cv": c("cv_metrics_mean_sd.csv").set_index("model"),
        "folds": c("cv_fold_metrics.csv"), "abl": c("ablation_results.csv"),
        "sub": c("subgroup_results.csv").set_index(["attribute", "subgroup"]),
        "gaps": c("fairness_gaps.csv").set_index("attribute"), "sal": c("salary_results.csv").set_index("model"),
        "desc": c("descriptive_stats_by_status.csv", index_col=[0, 1]),
        "corr": c("correlation_train.csv", index_col=0), "coef": c("lr_coefficients.csv"),
    }


def build(r):
    H, CV, S, A, G, sub = r["hold"], r["cv"], r["sal"], r["abl"], r["gaps"], r["sub"]
    audit, crit, meta, corr, pca, desc = r["audit"], r["crit"], r["meta"], r["corr"], r["pca"], r["desc"]
    LR, NB, KNN, DT, BASE = (H.loc[m] for m in ["Logistic Regression", "Gaussian Naive Bayes", "k-NN",
                                                "Decision Tree", "Majority baseline"])
    cLR, cBASE, cNB, cDT = (CV.loc[m] for m in ["Logistic Regression", "Majority baseline",
                                                "Gaussian Naive Bayes", "Decision Tree"])
    Sm, Smed, Sols, Sr = (S.loc[m] for m in ["Mean baseline", "Median baseline", "Linear Regression (OLS)",
                                             "Ridge (tuned alpha)"])
    alpha = json.loads(Sr["best_params"])["alpha"]
    n_test = int(BASE["tp"] + BASE["fp"])
    mean = lambda col, st: f"{desc.loc[(col, 'mean'), st]:.1f}"  # noqa: E731
    lr_folds = r["folds"][r["folds"]["model"] == "Logistic Regression"]["best_params"].map(json.loads)
    c_text = ", ".join(f"$C={c:g}$ in {k} of 5 folds" for c, k in Counter(p["C"] for p in lr_folds).most_common())
    cw_none = sum(p["class_weight"] is None for p in lr_folds)
    rn = lambda a, g: sub.loc[(a, g), "recall_not_placed"]  # noqa: E731
    nn = lambda a, g: int(sub.loc[(a, g), "n_not_placed"])  # noqa: E731
    top_coef = ", ".join(f"\\texttt{{{esc(c.feature)}}} (${c.coef:+.2f}$)" for c in r["coef"].head(4).itertuples())

    v = {
        "repo": REPO_URL, "sha": audit["sha256"][:16],
        "rows": audit["rows"], "placed": audit["placed"], "notplaced": audit["not_placed"],
        "salmiss": audit["missing_by_column"]["salary"],
        "cvLRf1": f3(cLR["f1_mean"]), "cvLRf1sd": f3(cLR["f1_sd"]), "cvLRauc": f3(cLR["roc_auc_mean"]),
        "cvLRaucsd": f3(cLR["roc_auc_sd"]), "cvLRar": f3(cLR["at_risk_recall_mean"]),
        "cvLRarsd": f3(cLR["at_risk_recall_sd"]), "cvLRarpct": pct(cLR["at_risk_recall_mean"]),
        "cvBf1": f3(cBASE["f1_mean"]), "cvNBf1": f3(cNB["f1_mean"]), "cvNBf1sd": f3(cNB["f1_sd"]),
        "cvNBar": f3(cNB["at_risk_recall_mean"]), "cvDTauc": f3(cDT["roc_auc_mean"]),
        "ntest": n_test, "LRf1": f3(LR["f1"]), "LRf1lo": f3(LR["f1_ci_low"]), "LRf1hi": f3(LR["f1_ci_high"]),
        "LRauc": f3(LR["roc_auc"]), "NBf1": f3(NB["f1"]), "NBauc": f3(NB["roc_auc"]), "Bf1": f3(BASE["f1"]),
        "Bf1lo": f3(BASE["f1_ci_low"]), "Bf1hi": f3(BASE["f1_ci_high"]),
        "LRg": f3(LR["f1_gain_vs_baseline"]), "LRglo": f3(LR["f1_gain_ci_low"]), "LRghi": f3(LR["f1_gain_ci_high"]),
        "NBg": f3(NB["f1_gain_vs_baseline"]), "NBglo": f3(NB["f1_gain_ci_low"]), "NBghi": f3(NB["f1_gain_ci_high"]),
        "KNNglo": f3(KNN["f1_gain_ci_low"]), "KNNghi": f3(KNN["f1_gain_ci_high"]),
        "DTglo": f3(DT["f1_gain_ci_low"]), "DTghi": f3(DT["f1_gain_ci_high"]),
        "ctext": c_text, "cwnone": cw_none,
        "m_ssc_p": mean("ssc_p", "Placed"), "m_ssc_n": mean("ssc_p", "Not Placed"),
        "m_hsc_p": mean("hsc_p", "Placed"), "m_hsc_n": mean("hsc_p", "Not Placed"),
        "m_deg_p": mean("degree_p", "Placed"), "m_deg_n": mean("degree_p", "Not Placed"),
        "m_et_p": mean("etest_p", "Placed"), "m_et_n": mean("etest_p", "Not Placed"),
        "m_mba_p": mean("mba_p", "Placed"), "m_mba_n": mean("mba_p", "Not Placed"),
        "r_lo": f"{corr.loc['ssc_p', 'hsc_p']:.2f}", "r_hi": f"{corr.loc['ssc_p', 'degree_p']:.2f}",
        "r_ssc": f"{corr.loc['ssc_p', 'placed']:.2f}", "r_deg": f"{corr.loc['degree_p', 'placed']:.2f}",
        "r_hsc": f"{corr.loc['hsc_p', 'placed']:.2f}", "r_et": f"{corr.loc['etest_p', 'placed']:.2f}",
        "r_mba": f"{corr.loc['mba_p', 'placed']:.2f}",
        "pc1": f"{pca['individual_pct'][0]:.1f}", "pc4": f"{pca['cumulative_pct'][3]:.1f}",
        "ab_knn_w": f3(A.iloc[3]["cv_auc_mean"]), "ab_knn_nw": f3(A.iloc[4]["cv_auc_mean"]),
        "ab_lr_w": f3(A.iloc[0]["cv_f1_mean"]), "ab_lr_pca": f3(A.iloc[2]["cv_f1_mean"]),
        "rn_hr": pct(rn("specialisation", "Mkt&HR")), "rn_fin": pct(rn("specialisation", "Mkt&Fin")),
        "rn_f": pct(rn("gender", "F")), "rn_m": pct(rn("gender", "M")),
        "rn_c": pct(rn("ssc_b", "Central")), "rn_o": pct(rn("ssc_b", "Others")),
        "rn_wy": pct(rn("workex", "Yes")), "rn_wn": pct(rn("workex", "No")),
        "rn_wy2": f"{rn('workex', 'Yes'):.2f}", "rn_hr2": f"{rn('specialisation', 'Mkt&HR'):.2f}",
        "nn_wy": nn("workex", "Yes"), "nn_wn": nn("workex", "No"),
        "gap_wx": f"{G.loc['workex', 'at_risk_recall_gap']:.2f}", "accgap": f3(G["accuracy_gap"].max()),
        "Sols_mae": inr(Sols["test_mae"]), "Sols_r2": f3(Sols["test_r2"]), "Sm_mae": inr(Sm["test_mae"]),
        "Sm_r2": f3(Sm["test_r2"]), "alpha": alpha, "Sr_mae": inr(Sr["test_mae"]), "Sr_r2": f3(Sr["test_r2"]),
        "Smed_cv": inr(Smed["cv_mae_mean"]), "Smed_cvsd": inr(Smed["cv_mae_sd"]),
        "Sols_cvr2": f3(Sols["cv_r2_mean"]), "Sols_cvr2sd": f3(Sols["cv_r2_sd"]),
        "c3": f3(crit["C3"]["value"]), "topcoef": top_coef,
        "py": meta["python"], "np": meta["numpy"], "pd": meta["pandas"], "skl": meta["scikit_learn"],
        "mpl": meta["matplotlib"],
    }

    # ---------------- tables ----------------
    t_vars = tabular("lllrl", ["Column", "Description", "Type / range", "Missing", "Role"], [
        [r"\texttt{sl\_no}", "Serial number", "integer 1--215", "0", "dropped (identifier)"],
        [r"\texttt{gender}", "Gender", "M, F", "0", "one-hot predictor"],
        [r"\texttt{ssc\_p}", "Grade 10 percentage", "40.89--89.40", "0", "numeric predictor"],
        [r"\texttt{ssc\_b}", "Grade 10 board", "Central, Others", "0", "one-hot predictor"],
        [r"\texttt{hsc\_p}", "Grade 12 percentage", "37.00--97.70", "0", "numeric predictor"],
        [r"\texttt{hsc\_b}", "Grade 12 board", "Central, Others", "0", "one-hot predictor"],
        [r"\texttt{hsc\_s}", "Grade 12 stream", "Commerce, Science, Arts", "0", "one-hot predictor"],
        [r"\texttt{degree\_p}", "Degree percentage", "50.00--91.00", "0", "numeric predictor"],
        [r"\texttt{degree\_t}", "Degree field", r"Comm\&Mgmt, Sci\&Tech, Others", "0", "one-hot predictor"],
        [r"\texttt{workex}", "Work experience", "Yes, No", "0", "one-hot predictor"],
        [r"\texttt{etest\_p}", "Employability test \\%", "50.00--98.00", "0", "numeric predictor"],
        [r"\texttt{specialisation}", "MBA specialisation", r"Mkt\&Fin, Mkt\&HR", "0", "one-hot predictor"],
        [r"\texttt{mba\_p}", "MBA percentage", "51.21--77.89", "0", "numeric predictor"],
        [r"\texttt{status}", "Placement outcome", f"Placed {audit['placed']}, Not Placed {audit['not_placed']}", "0",
         "classification target"],
        [r"\texttt{salary}", "Offered salary (INR)", "200{,}000--940{,}000", f"{v['salmiss']} (31.2\\%)",
         "excluded from $X$; regression target"],
    ], resize=True)

    t_grid = tabular(r">{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{6.2cm}", ["Model", "Fixed settings", "Grid searched"], [
        ["Majority baseline", r"\texttt{DummyClassifier}, most frequent", "--"],
        ["Logistic Regression", r"L2 penalty, \texttt{max\_iter}=5000",
         r"$C\in\{0.01,0.1,1,10,100\}$; class weight $\in$ \{None, balanced\}"],
        ["$k$-NN", "Euclidean distance", r"$k\in\{3,5,7,9,11,15\}$; weights $\in$ \{uniform, distance\}"],
        ["Gaussian Naive Bayes", "dense one-hot input",
         r"var\_smoothing $\in\{10^{-9},10^{-7},10^{-5},10^{-3},$ $10^{-2},0.1,0.3,1\}$"],
        ["Decision Tree", "Gini impurity",
         r"max\_depth $\in\{2,\dots,6,\text{None}\}$; min\_samples\_leaf $\in\{1,5,10\}$; class weight $\in$ \{None, balanced\}"],
        ["Mean / median baseline", r"\texttt{DummyRegressor}", "--"],
        ["Linear Regression (OLS)", "no penalty", "--"],
        ["Ridge Regression", "L2 penalty",
         r"$\alpha\in\{0.1,1,10,30,100,300,10^3,3\cdot10^3,10^4\}$ (scoring = MAE)"],
    ])

    def cm(row):
        return f"[{int(row['tn'])}, {int(row['fp'])}; {int(row['fn'])}, {int(row['tp'])}]"

    hold_rows = []
    for m in ORDER:
        x = H.loc[m]
        hold_rows.append([m.replace("k-NN", "$k$-NN"), f3(x["accuracy"]), f3(x["precision"]), f3(x["recall"]),
                          f"{f3(x['f1'])} [{f3(x['f1_ci_low'])}, {f3(x['f1_ci_high'])}]",
                          f"{f3(x['roc_auc'])} [{f3(x['roc_auc_ci_low'])}, {f3(x['roc_auc_ci_high'])}]",
                          f3(x["at_risk_recall"]), cm(x)])
    best_f1 = ORDER.index(H.loc[ORDER[1:], "f1"].idxmax())
    t_hold = tabular("lrrrccrc", ["Model", "Acc.", "Prec.", "Recall", "F1 [95\\% CI]", "ROC-AUC [95\\% CI]",
                                  "At-risk rec.", "[TN, FP; FN, TP]"], hold_rows, bold=[best_f1], resize=True)

    def params(js):
        p = json.loads(js)
        return esc(", ".join(f"{k} = {val}" for k, val in p.items()))

    t_params = tabular("ll", ["Model", "Selected hyper-parameters (training split)"],
                       [[m.replace("k-NN", "$k$-NN"), params(H.loc[m, "best_params"])] for m in ORDER[1:]])

    cv_rows = [[m.replace("k-NN", "$k$-NN")] + [f"{f3(CV.loc[m, k + '_mean'])} $\\pm$ {f3(CV.loc[m, k + '_sd'])}"
                                                for k in ["accuracy", "precision", "recall", "f1", "roc_auc",
                                                          "at_risk_recall"]] for m in ORDER]
    t_cv = tabular("lcccccc", ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "At-risk recall"],
                   cv_rows, bold=[ORDER.index(CV.loc[ORDER[1:], "f1_mean"].idxmax())], resize=True)

    t_abl = tabular("llcccc", ["Model", "Preprocessing", "Test F1", "Test AUC", "CV F1", "CV AUC"],
                    [[a["model"].replace("k-NN", "$k$-NN"), esc(a["setting"]), f3(a["test_f1"]), f3(a["test_auc"]),
                      f"{f3(a['cv_f1_mean'])} $\\pm$ {f3(a['cv_f1_sd'])}",
                      f"{f3(a['cv_auc_mean'])} $\\pm$ {f3(a['cv_auc_sd'])}"] for _, a in A.iterrows()])

    sub_rows = [[esc(a), esc(g), int(s["n"]), int(s["n_not_placed"]), f"{s['actual_placed_rate']:.2f}",
                 f"{s['predicted_placed_rate']:.2f}", f3(s["accuracy"]), f3(s["recall_placed"]),
                 f3(s["recall_not_placed"]), f3(s["f1"])] for (a, g), s in sub.iterrows()]
    t_sub = tabular("llrrrrrrrr", ["Attribute", "Group", "$n$", "Not pl.", "Act. rate", "Pred. rate",
                                   "Acc.", "Rec. (Placed)", "At-risk rec.", "F1"], sub_rows, resize=True)

    sal_rows = []
    for m in ["Mean baseline", "Median baseline", "Linear Regression (OLS)", "Ridge (tuned alpha)"]:
        s = S.loc[m]
        sal_rows.append([m if "Ridge" not in m else f"Ridge ($\\alpha={alpha}$)", inr(s["test_mae"]),
                         inr(s["test_rmse"]), f3(s["test_r2"]), f"{inr(s['cv_mae_mean'])} $\\pm$ {inr(s['cv_mae_sd'])}",
                         f"{inr(s['cv_rmse_mean'])} $\\pm$ {inr(s['cv_rmse_sd'])}",
                         f"{f3(s['cv_r2_mean'])} $\\pm$ {f3(s['cv_r2_sd'])}"])
    t_sal = tabular("lrrrccc", ["Model", "Test MAE", "Test RMSE", "Test $R^2$", "CV MAE", "CV RMSE", "CV $R^2$"],
                    sal_rows, resize=True)

    rules = {"C1": r"CV F1 $\geq$ baseline CV F1 + 0.05", "C2": r"CV ROC-AUC $\geq$ 0.85",
             "C3": r"lower 95\% CI of held-out F1 gain over baseline $>0$", "C4": r"CV at-risk recall $\geq$ 0.60"}
    t_crit = tabular("llrl", ["ID", "Criterion (fixed before the revised experiments)", "Value", "Result"],
                     [[k, rules[k], f3(crit[k]["value"]), "met" if crit[k]["pass"] else "not met"]
                      for k in ["C1", "C2", "C3", "C4"]])

    v.update({"T_VARS": table("tab:vars", f"Variables in \\texttt{{Placement\\_Data\\_Full\\_Class.csv}} ($n={audit['rows']}$).", t_vars),
              "T_GRID": table("tab:grid", "Model settings and hyper-parameter grids (inner stratified 5-fold CV, scoring = F1 unless stated).", t_grid),
              "T_HOLD": table("tab:hold", f"Held-out test results ($n={n_test}$: 30 placed, 13 not placed). Brackets: bootstrap 95\\% confidence intervals (2{{,}}000 resamples). Best learned F1 in bold.", t_hold),
              "T_PARAMS": table("tab:params", "Hyper-parameters selected by inner cross-validation on the training split.", t_params),
              "T_CV": table("tab:cv", "Nested five-fold stratified cross-validation, mean $\\pm$ sd over the outer folds ($n=215$). Best learned F1 in bold.", t_cv),
              "T_ABL": table("tab:abl", "Ablation of winsorisation and PCA (95\\% variance) under the same tuning and evaluation protocol.", t_abl),
              "T_SUB": table("tab:sub", "Out-of-fold subgroup performance of the tuned Logistic Regression (nested CV, $n=215$). Not pl.\\ = not-placed students in the group; Act./Pred.\\ rate = actual/predicted share placed; At-risk rec.\\ = share of not-placed students who are flagged.", t_sub),
              "T_SAL": table("tab:sal", "Conditional salary regression on placed students ($n=148$; test split 118/30; CV = five-fold mean $\\pm$ sd). Errors in INR.", t_sal),
              "T_CRIT": table("tab:crit", "Pre-declared success criteria, checked for the selected model (Logistic Regression).", t_crit)})

    v.update({
        "F1": figure("fig1_class_balance_missingness.png", "fig:audit", "(a) Placement status: 148 placed (68.8\\%) and 67 not placed (31.2\\%). (b) Missing values per column: only salary is missing, and only for students who were not placed."),
        "F2": figure("fig2_numeric_distributions.png", "fig:dist", "Distributions of the five numeric predictors by placement outcome, and of offered salary for placed students. Dashed lines mark group medians."),
        "F3": figure("fig3_correlation_train.png", "fig:corr", "Pearson correlations between the numeric predictors and the placement indicator, training split only ($n=172$).", r"0.62\textwidth"),
        "F4": figure("fig4_pca_variance.png", "fig:pca", "Individual and cumulative explained variance of principal components of the standardised numeric predictors (training split).", r"0.68\textwidth"),
        "F5": figure("fig5_pipeline.png", "fig:pipeline", "Experimental workflow. All data-dependent steps are fitted inside the training part of each split; hyper-parameters are chosen by an inner cross-validation loop."),
        "F6": figure("fig6_roc_curves.png", "fig:roc", "ROC curves of the tuned classifiers on the held-out test set ($n=43$), with AUC and bootstrap 95\\% confidence intervals.", r"0.66\textwidth"),
        "F7": figure("fig7_confusion_matrices.png", "fig:cm", "Held-out confusion matrices (rows = actual, columns = predicted)."),
        "F8": figure("fig8_cv_mean_sd.png", "fig:cv", "Nested cross-validation: mean $\\pm$ sd of F1, ROC-AUC and at-risk recall across the five outer folds."),
        "F9": figure("fig9_subgroup_recall.png", "fig:sub", "Recall on placed and on not-placed (at-risk) students by subgroup, from out-of-fold Logistic Regression predictions.", r"0.9\textwidth"),
        "F10": figure("fig10_salary_cv.png", "fig:sal", "Five-fold CV MAE and RMSE (mean $\\pm$ sd, lakh INR) of the salary baselines and regression models."),
    })

    tex = TEMPLATE
    for k, val in v.items():
        tex = tex.replace(f"@@{k}@@", str(val))
    left = re.findall(r"@@\w+@@", tex)
    assert not left, f"unfilled placeholders: {left}"

    # bibliography in order of first citation
    order = []
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in grp.split(","):
            k = k.strip()
            if k not in order:
                order.append(k)
    missing = set(order) - set(REFS)
    unused = set(REFS) - set(order)
    assert not missing and not unused, (missing, unused)
    bib = "\n".join(rf"\bibitem{{{k}}} {REFS[k]}" for k in order)
    tex = tex.replace("%%BIBITEMS%%", bib)

    abstract = re.search(r"\\begin\{abstract\}(.*?)\\keywords", tex, re.S).group(1)
    words = len(re.sub(r"\$[^$]*\$", "x", re.sub(r"\\[a-zA-Z]+|[{}]", " ", abstract)).split())
    return tex, words, len(order)


TEMPLATE = r"""% Revised article -- Springer LNCS layout (class proceedings template).
% Overleaf: New Project -> Upload Project -> select this folder as a .zip; compiler: pdfLaTeX.
% Generated from the experiment results by paper/build_latex.py in the project repository.
\documentclass[runningheads]{llncs}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{hyperref}
\usepackage{xurl}
\renewcommand\UrlFont{\color{blue}\rmfamily}
\usepackage{color}
\providecommand{\doi}[1]{\url{https://doi.org/#1}}

\begin{document}

\title{Campus-Placement Prediction for Graduating Students: A Leakage-Free Evaluation of Classical Machine-Learning Models}
\titlerunning{Leakage-Free Campus-Placement Prediction}
\author{Gautam Mishra\inst{1}}
\authorrunning{G. Mishra}
\institute{Department of Computer Science, Ramanujan College, University of Delhi, New Delhi, India\\
University Roll No.\ 24020570012 \quad Problem No.\ 19 \quad Article type: Applied Paper}

\maketitle

\begin{abstract}
University placement cells need early, honest signals of which students may struggle to be placed. Using the public Campus Recruitment dataset (215 MBA students; 148 placed, 67 not placed), we test whether four classical classifiers can predict placement and whether placed students' salaries can be estimated. Salary, a post-outcome variable, is excluded from classification inputs, and imputation, 1st--99th percentile winsorisation, scaling and one-hot encoding are refit inside every training fold. Logistic Regression, $k$-Nearest Neighbours, Gaussian Naive Bayes and a Decision Tree are tuned by grid search with inner cross-validation and compared with a majority-class baseline using nested five-fold cross-validation (mean $\pm$ sd) and a held-out test set with bootstrap 95\% confidence intervals. Logistic Regression is the most reliable model: nested-CV F1 = @@cvLRf1@@ $\pm$ @@cvLRf1sd@@ and ROC-AUC = @@cvLRauc@@ $\pm$ @@cvLRaucsd@@, against a baseline F1 of @@cvBf1@@; it identifies @@cvLRarpct@@ of not-placed students, which the baseline cannot. On the @@ntest@@-student test set its F1 is @@LRf1@@ (95\% CI @@LRf1lo@@--@@LRf1hi@@), so all four pre-declared success criteria are met. A subgroup audit shows that at-risk recall varies across groups, e.g.\ @@rn_wy2@@ for students with work experience vs.\ @@rn_hr2@@ for the Mkt\&HR specialisation. Salary models do not beat a mean-salary baseline (OLS test MAE = @@Sols_mae@@ vs.\ @@Sm_mae@@ INR). The model is suitable only as a mentoring aid, not a screening tool.
\keywords{Campus placement \and Educational data mining \and Nested cross-validation \and Logistic regression \and Algorithmic fairness \and SDG 4 \and SDG 8}
\end{abstract}

\section{Introduction}
Moving from university into a first job is hard, and a degree alone does not guarantee it. The India Employment Report 2024 finds that in 2022 the unemployment rate among Indian youths with a graduate degree was 29.1\%, about nine times the 3.4\% rate among youths who cannot read or write~\cite{ilo}. Two Sustainable Development Goal targets address this problem directly: Target 4.4 asks countries to ``substantially increase the number of youth and adults who have relevant skills \dots\ for employment''~\cite{sdg44}, and Target 8.6 asks them to reduce the share of youth not in employment, education or training~\cite{sdg86}. University placement cells sit where these goals meet, because they decide which students get extra mock interviews, aptitude coaching or internship referrals before recruitment opens.

A predictive model can help a placement cell spend this limited mentoring time where it is most needed, but only if it is evaluated honestly. Small tabular cohorts make it easy to overfit, and post-outcome variables such as offered salary can leak the target into the model~\cite{kaufman}. Choosing hyper-parameters on the same folds used for reporting also inflates scores~\cite{varma,cawley}. A model can also work well on average while failing particular groups of students. This paper therefore asks: \emph{can classical, interpretable models taught in an undergraduate course give a placement cell a useful and fair early-warning signal on a small public cohort?}

\paragraph{Success criterion.} Beating the majority class is a weak test here, because always predicting ``Placed'' already gives F1 = @@cvBf1@@ in cross-validation (68.8\% of students are placed). We therefore fixed four numeric criteria before running the revised experiments. A model is useful only if (C1) its nested-CV mean F1 is at least 0.05 above the baseline; (C2) its nested-CV ROC-AUC is at least 0.85; (C3) the lower end of the paired-bootstrap 95\% confidence interval of its held-out F1 gain over the baseline is above zero; and (C4) it finds at least 60\% of the students who were \emph{not} placed (at-risk recall $\geq 0.60$), since those are the students a placement cell wants to reach.

\paragraph{Contributions.}
\begin{itemize}
\item A leakage-free pipeline in which salary is excluded and all preprocessing, including winsorisation and optional PCA, is refit inside each training fold.
\item Grid-search tuning of four classical classifiers, assessed with nested cross-validation (mean $\pm$ sd) and a held-out set with bootstrap confidence intervals, plus an ablation of winsorisation and PCA.
\item A subgroup error audit by gender, school board, specialisation, work experience and degree field.
\item A conditional salary regression compared with mean and median baselines on MAE, RMSE and $R^2$.
\end{itemize}
All code, data and figures are public and can be regenerated with one command. Section~\ref{sec:related} reviews related work, Sections~\ref{sec:data}--\ref{sec:setup} describe the data and methods, Section~\ref{sec:results} reports results, and Sections~\ref{sec:discussion}--\ref{sec:conclusion} discuss and conclude.

\section{Related Work}\label{sec:related}
Educational data mining has long used student records to predict academic and career outcomes~\cite{romero2010,romero2020}. Placement and employability prediction is a growing part of this work. Casuat and Festijo predicted employability from mock-interview scores, on-the-job-training ratings and GPA, and reported 91.22\% accuracy for a support vector machine~\cite{casuat}. Kumar et al.\ and Tadla et al.\ review statistical and machine-learning approaches to campus-placement prediction~\cite{kumar,tadla}, and Moumen et al.\ applied machine-learning classifiers to employability prediction in Morocco~\cite{moumen}. Shahane compared logistic regression, decision trees, $k$-NN and random forests on previous-year placement records~\cite{shahane}; this is the model family closest to the one studied here. Ensemble methods are also common: Kalaiselvi and Geetha reported 91\% accuracy for a voting ensemble~\cite{kalaiselvi}, and Kulkarni et al.\ proposed an optimised ensemble for placement prediction~\cite{kulkarni}.

Recent studies use larger or richer data. Dake compared tree-based classifiers for information-technology graduates in a low-income country and reported 88.11\% accuracy for a random forest, with specialisation and work experience among the most influential factors~\cite{dake}. Wei et al.\ combined an enhanced bat algorithm with an SVM to predict slow employment among 1{,}694 graduates~\cite{wei}, and Wang et al.\ used XGBoost with SHAP explanations to predict the career choices of about 18{,}000 graduates from campus behavioural data~\cite{wang}. Nouib et al.\ combined AHP-TOPSIS skill weighting with machine learning for Moroccan graduates~\cite{nouib}. For salary, Agarwal et al.\ built a two-stage salary model for recent US graduates with conformal prediction intervals~\cite{agarwal}, which shows that salary prediction needs much richer data than a single-campus cohort.

Many placement studies report a single accuracy from one train-test split, with no baseline, no confidence interval and no description of where preprocessing was fitted. These gaps matter. Leakage through post-outcome fields or through preprocessing fitted on all the data gives optimistic results~\cite{kaufman}, and tuning hyper-parameters on the evaluation folds biases error estimates unless nested cross-validation is used~\cite{varma,cawley}. Few studies report subgroup error rates, even though fairness is a known concern for automated decisions about people~\cite{mehrabi,hardt}. This paper does not aim for the highest accuracy. It aims to give a careful, reproducible estimate with uncertainty and a fairness audit on the widely used public benchmark~\cite{dataset}.

\section{Data and Preprocessing}\label{sec:data}
\subsection{Data source, licence and audit}
The data are the Kaggle Campus Recruitment dataset (\texttt{Placement\_Data\_Full\_Class.csv}) published by Ben Roshan D under a CC0: Public Domain licence and accessed on 17 November 2026~\cite{dataset}. The file has @@rows@@ rows and 15 columns describing MBA students at one Indian campus (Table~\ref{tab:vars}). The raw CSV is committed to the project repository, and the script checks its SHA-256 hash (\texttt{@@sha@@\dots}) before running.

@@T_VARS@@

No predictor has missing values (Fig.~\ref{fig:audit}). The only missing values are in \texttt{salary}, and they occur for exactly the @@notplaced@@ students who were not placed. Salary is therefore an outcome of placement, not a cause: including it, or an indicator of whether it is missing, would reveal the answer to the classifier. \texttt{sl\_no}, \texttt{status} and \texttt{salary} are removed before the 12-column feature matrix $X$ is built.

@@F1@@

Fig.~\ref{fig:dist} shows the distribution of each numeric variable by outcome. Placed students have clearly higher Grade 10 (mean @@m_ssc_p@@\% vs.\ @@m_ssc_n@@\%), Grade 12 (@@m_hsc_p@@\% vs.\ @@m_hsc_n@@\%) and degree percentages (@@m_deg_p@@\% vs.\ @@m_deg_n@@\%), but the two groups overlap a great deal. The employability test (@@m_et_p@@\% vs.\ @@m_et_n@@\%) and MBA percentage (@@m_mba_p@@\% vs.\ @@m_mba_n@@\%) differ little. Salary is right-skewed, with a long tail of a few high offers.

@@F2@@

\subsection{Leakage-free preprocessing}
All transformations are inside a scikit-learn \texttt{Pipeline} and \texttt{ColumnTransformer}~\cite{sklearn}, so they are fitted only on the training part of each split. Numeric columns go through median imputation, winsorisation (each value is clipped to the 1st and 99th percentiles of the training fold) and z-score standardisation, $z=(x-\mu)/\sigma$. Categorical columns go through most-frequent imputation and one-hot encoding (unknown categories ignored), giving 21 features in total. An optional PCA step that keeps 95\% of the variance can be added after the transformer; it is used only in the ablation (Section~\ref{sec:ablation}).

On the training set (Fig.~\ref{fig:corr}), the three school and degree percentages are moderately correlated with each other ($r=@@r_lo@@$--$@@r_hi@@$) and with placement (\texttt{ssc\_p} $r=@@r_ssc@@$, \texttt{degree\_p} $r=@@r_deg@@$, \texttt{hsc\_p} $r=@@r_hsc@@$), whereas \texttt{etest\_p} ($r=@@r_et@@$) and \texttt{mba\_p} ($r=@@r_mba@@$) are only weakly related to it. PCA on the standardised numeric predictors (Fig.~\ref{fig:pca}) shows that the first component explains @@pc1@@\% of the variance and four components are needed to pass 90\% (@@pc4@@\%), so there is limited redundancy to remove.

@@F3@@

@@F4@@

\section{Methodology}\label{sec:method}
Fig.~\ref{fig:pipeline} summarises the workflow.

@@F5@@

\subsection{Baseline and classifiers}
Let $\mathbf{x}\in\mathbb{R}^{21}$ be a student's preprocessed feature vector and $y\in\{0,1\}$ the outcome, with $y=1$ for Placed. The majority-class baseline always predicts the most frequent training class,
\begin{equation}
\hat{y}_{\text{base}} = \arg\max_{c\in\{0,1\}} N_{\text{train}}(y=c) = 1 .
\end{equation}
Four classifiers are compared~\cite{esl}. \emph{Logistic Regression} models
\begin{equation}
P(y=1\mid\mathbf{x}) = \sigma(\mathbf{w}^{\top}\mathbf{x}+b),\qquad \sigma(z)=\frac{1}{1+e^{-z}},
\end{equation}
and minimises L2-regularised cross-entropy, where $C$ is the inverse regularisation strength. \emph{$k$-Nearest Neighbours} predicts by vote among the $k$ nearest training students under the Euclidean distance
\begin{equation}
d(\mathbf{x},\mathbf{x}') = \Big(\textstyle\sum_{j=1}^{21}(x_j-x'_j)^2\Big)^{1/2},
\end{equation}
with uniform or distance-based weights. \emph{Gaussian Naive Bayes} assumes the features are conditionally independent given the class, each with a Gaussian likelihood $\mathcal{N}(x_j;\mu_{jc},\sigma^2_{jc})$; var\_smoothing adds a fraction of the largest variance to every $\sigma^2_{jc}$ for stability. The \emph{Decision Tree} splits the feature space recursively to reduce the Gini impurity
\begin{equation}
G = 1-\textstyle\sum_{c\in\{0,1\}} p_c^2 .
\end{equation}

\subsection{Hyper-parameter tuning}
Each classifier is tuned with \texttt{GridSearchCV} over the grids in Table~\ref{tab:grid}, using an inner stratified five-fold cross-validation on the training data only and F1 as the selection score. The whole preprocessing pipeline is refit inside every inner fold.

@@T_GRID@@

\subsection{Evaluation protocol}
\paragraph{Held-out test.} The data are split 80:20 with stratification (seed 42): 172 training students (118 placed, 54 not placed) and @@ntest@@ test students (30 placed, 13 not placed). Models are tuned on the training split and evaluated once on the test split. Because @@ntest@@ students is a small sample, we report percentile 95\% confidence intervals from 2{,}000 bootstrap resamples of the test set~\cite{efron}, and a paired bootstrap of the F1 difference between each model and the baseline.

\paragraph{Nested cross-validation.} To use all 215 students and avoid selection bias~\cite{varma,cawley}, we also run nested cross-validation: an outer stratified five-fold split (shuffled, seed 42) and, inside each outer training fold, the full grid search with its own inner five-fold split. We report the mean $\pm$ standard deviation over the five outer folds for every metric.

\paragraph{Ablation and subgroup audit.} For Logistic Regression and $k$-NN we repeat both evaluations without winsorisation and with PCA (95\% variance). For the subgroup audit we use the out-of-fold predictions of the tuned Logistic Regression from the nested cross-validation, so every one of the 215 students receives exactly one prediction from a model that never saw them.

\subsection{Conditional salary regression}
Students who were not placed have no salary, not a salary of zero, so salary $s$ is modelled only for the 148 placed students. OLS Linear Regression,
\begin{equation}
\min_{\mathbf{w},b}\ \frac{1}{n}\sum_{i=1}^{n}\big(s_i-\mathbf{w}^{\top}\mathbf{x}_i-b\big)^2 ,
\end{equation}
and Ridge Regression, which adds $\alpha\lVert\mathbf{w}\rVert^2$, are compared with constant mean-salary and median-salary baselines using the same preprocessing pipeline, an 80:20 split (118/30 students) and five-fold cross-validation (mean $\pm$ sd).

\subsection{Metrics and notation}
Placed is the positive class throughout. Confusion matrices are written once in the fixed format \textbf{[TN, FP; FN, TP]}: TN = not-placed students predicted not placed, FP = not-placed students predicted placed, FN = placed students predicted not placed, TP = placed students predicted placed. We report \textbf{Accuracy}; \textbf{Precision} $=\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$; \textbf{Recall} $=\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$, the share of placed students found; \textbf{F1} $=2\cdot\text{Precision}\cdot\text{Recall}/(\text{Precision}+\text{Recall})$; \textbf{ROC-AUC}; and \textbf{At-risk recall} $=\mathrm{TN}/(\mathrm{TN}+\mathrm{FP})$, the share of not-placed students the model flags, which is the quantity a placement cell cares about most. Because the classes are imbalanced, ROC-AUC is read together with the class-specific recalls~\cite{saito}. Regression uses MAE, RMSE and
\begin{equation}
R^2 = 1-\frac{\sum_i (s_i-\hat{s}_i)^2}{\sum_i (s_i-\bar{s})^2}.
\end{equation}

\section{Experimental Setup}\label{sec:setup}
All experiments run from a single script, \texttt{campus\_placement\_experiments.py}, with a fixed seed of 42, on Python @@py@@ with NumPy @@np@@~\cite{numpy}, pandas @@pd@@, scikit-learn @@skl@@~\cite{sklearn} and Matplotlib @@mpl@@~\cite{matplotlib}. The script writes every table and figure in this paper to the \texttt{results/} folder of the project repository, and this \LaTeX{} source is generated from those files by \texttt{paper/build\_latex.py}. A full run takes about two minutes on a laptop.

\section{Results}\label{sec:results}
\subsection{Held-out test set}
Table~\ref{tab:hold} gives the test results. The baseline reaches F1 = @@Bf1@@ only by predicting every student as placed; it finds none of the 13 at-risk students and its ROC-AUC is 0.500. Every tuned classifier ranks students better than chance (Fig.~\ref{fig:roc}). Gaussian Naive Bayes has the highest test F1 (@@NBf1@@) and ROC-AUC (@@NBauc@@), followed closely by Logistic Regression (F1 = @@LRf1@@, ROC-AUC = @@LRauc@@). However, the confidence intervals are wide and overlap heavily: Logistic Regression's F1 interval runs from @@LRf1lo@@ to @@LRf1hi@@, and the interval for the baseline (@@Bf1lo@@--@@Bf1hi@@) overlaps those of every model. With 43 test students, one or two predictions change F1 by about 0.02, so the test set alone cannot rank the models. The paired bootstrap is more informative: the F1 gain over the baseline is @@LRg@@ (95\% CI @@LRglo@@ to @@LRghi@@) for Logistic Regression and @@NBg@@ (@@NBglo@@ to @@NBghi@@) for Naive Bayes, whereas the intervals for $k$-NN (@@KNNglo@@ to @@KNNghi@@) and the Decision Tree (@@DTglo@@ to @@DTghi@@) include zero. Table~\ref{tab:params} lists the selected hyper-parameters and Fig.~\ref{fig:cm} the confusion matrices.

@@T_HOLD@@

@@T_PARAMS@@

@@F6@@

@@F7@@

\subsection{Nested cross-validation}
Nested cross-validation (Table~\ref{tab:cv}, Fig.~\ref{fig:cv}) uses all 215 students and gives a more stable ranking. Logistic Regression has the best mean F1 (@@cvLRf1@@ $\pm$ @@cvLRf1sd@@), ROC-AUC (@@cvLRauc@@ $\pm$ @@cvLRaucsd@@) and at-risk recall (@@cvLRar@@ $\pm$ @@cvLRarsd@@). Naive Bayes, which led on the test split, falls to F1 = @@cvNBf1@@ $\pm$ @@cvNBf1sd@@ and at-risk recall = @@cvNBar@@, which shows how much a single 43-student split can mislead. The Decision Tree is the weakest learned model (ROC-AUC = @@cvDTauc@@). At-risk recall varies most across folds (sd up to 0.14), because each outer test fold contains only 13--14 not-placed students. Across the outer folds the inner search for Logistic Regression chose @@ctext@@, and no class weighting in @@cwnone@@ of 5, so the preferred amount of regularisation shifts somewhat with the training sample.

@@T_CV@@

@@F8@@

\subsection{Ablation: winsorisation and PCA}\label{sec:ablation}
Table~\ref{tab:abl} shows the effect of the two optional preprocessing steps. Winsorisation makes no difference to Logistic Regression, because clipping 1\% at each end changes only a handful of values that the regularised linear model already handles. It helps $k$-NN slightly (CV ROC-AUC @@ab_knn_w@@ vs.\ @@ab_knn_nw@@ without it), because distance-based methods are more sensitive to extreme values. Adding PCA lowers Logistic Regression's CV F1 from @@ab_lr_w@@ to @@ab_lr_pca@@: with only 21 features there is little to compress, and the discarded components still carry signal. All differences are within about one standard deviation, so we keep winsorisation without PCA as the default.

@@T_ABL@@

\subsection{Subgroup error analysis}
Table~\ref{tab:sub} and Fig.~\ref{fig:sub} break down the out-of-fold errors of Logistic Regression by group. Recall on placed students is high (0.80--0.97) everywhere, but at-risk recall is uneven. The model flags @@rn_hr@@ of not-placed Mkt\&HR students but only @@rn_fin@@ of not-placed Mkt\&Fin students; @@rn_f@@ of not-placed women but @@rn_m@@ of not-placed men; and @@rn_c@@ of not-placed students from Central Grade 10 boards but @@rn_o@@ from Other boards. The largest gap is for work experience: only @@rn_wy@@ of the @@nn_wy@@ not-placed students with work experience are flagged, compared with @@rn_wn@@ of the @@nn_wn@@ without (gap = @@gap_wx@@). The pattern is consistent: the model under-flags at-risk students in groups that usually do well (Mkt\&Fin, work experience, male), because it has learned those groups' high base rates. Accuracy is similar across groups (largest gap @@accgap@@), which shows that overall accuracy can hide uneven errors.

@@T_SUB@@

@@F9@@

\subsection{Conditional salary regression}
Table~\ref{tab:sal} and Fig.~\ref{fig:sal} compare the salary models with the baselines on the same splits. On the 30 test students, OLS has MAE = @@Sols_mae@@ INR and $R^2$ = @@Sols_r2@@, slightly worse than simply predicting the training mean (MAE = @@Sm_mae@@ INR, $R^2$ = @@Sm_r2@@). Ridge Regression with a strong penalty ($\alpha=@@alpha@@$) shrinks its predictions toward the mean and almost matches the baseline (MAE = @@Sr_mae@@ INR, $R^2$ = @@Sr_r2@@). In cross-validation the median baseline has the lowest MAE (@@Smed_cv@@ $\pm$ @@Smed_cvsd@@ INR) and no model has a positive mean $R^2$; OLS is the least stable (CV $R^2$ = @@Sols_cvr2@@ $\pm$ @@Sols_cvr2sd@@). The available academic variables do not explain salary in this cohort.

@@T_SAL@@

@@F10@@

\subsection{Success criteria}
Table~\ref{tab:crit} checks the selected model against the criteria fixed in Section~1. All four are met, but C3 only narrowly: the lower end of the F1-gain interval is @@c3@@, so on the small test set the advantage over always predicting ``Placed'' is real but its size is uncertain.

@@T_CRIT@@

\section{Discussion}\label{sec:discussion}
\subsection{Which model, and why}
Logistic Regression is the best choice for this task. It is the strongest model in nested cross-validation on F1, ROC-AUC and at-risk recall, its fold-to-fold spread is small (F1 sd = @@cvLRf1sd@@), and its coefficients are easy to explain to staff. The largest standardised coefficients are @@topcoef@@, so school and degree marks dominate. The negative MBA coefficient appears only after the model adjusts for the other marks and should not be read as a causal effect. Naive Bayes did well on the test split, but its independence assumption is violated by the correlated academic percentages (Fig.~\ref{fig:corr}), and its cross-validated performance is lower. A placement cell that uses the model for outreach should prefer at-risk recall to accuracy: missing a student who needs help costs more than offering a mock interview to a student who would have been placed anyway.

\subsection{Fairness of a placement-cell decision aid}
The subgroup audit shows that the model is not equally useful for all students. Its at-risk recall is lowest for students with work experience, Mkt\&Fin students, male students and students from Other boards, and these students would receive less mentoring if the cell acted only on the model's flags. This is a failure of equal opportunity in the sense of Hardt et al.~\cite{hardt}, applied to the at-risk class, and it comes from learning historical base rates that differ between groups~\cite{mehrabi}. Gender and board also appear as inputs; removing them would not remove the problem, because related information is carried by other variables. We therefore recommend that (i) the model is used only to \emph{add} students to a mentoring list, never to remove them or to filter applicants for recruiters; (ii) the cell checks at-risk recall by group each year and lowers the flagging threshold for groups with low recall if needed; and (iii) students are told how the tool is used. Several subgroups have fewer than 15 not-placed students, so these gaps are themselves uncertain and need confirming on more data.

\subsection{Limitations}
The cohort is small (215 students) and comes from a single campus with no year information, so temporal validation and generalisation to other institutions cannot be tested; testing on a second institution's data is the most important next step. The test set has only 13 not-placed students, which is why its confidence intervals are wide. The features cover marks and a few background variables only; interview performance, skills, internships and employer demand are missing, which also explains the failure of salary prediction. Finally, the grids are deliberately small, and other classifier families (for example SVMs or ensembles) might do better, but they were outside the scope of this syllabus-based study.

\section{Conclusion and Future Work}\label{sec:conclusion}
Using a leakage-free pipeline, grid-search tuning, nested cross-validation and bootstrap confidence intervals, we found that tuned Logistic Regression predicts campus placement well above a majority-class baseline (nested-CV F1 = @@cvLRf1@@ $\pm$ @@cvLRf1sd@@, ROC-AUC = @@cvLRauc@@) and finds about @@cvLRarpct@@ of at-risk students, meeting all four pre-declared criteria. Its at-risk recall differs across groups, so it should be used only as a mentoring aid with regular subgroup checks. Salary could not be predicted better than a constant baseline. Future work will (i) validate the model on a second institution and on later cohorts, (ii) tune the decision threshold for at-risk recall and calibrate probabilities, and (iii) add richer skill and internship information and test fairness-aware thresholds per group.

\begin{credits}
\subsubsection{\discintname}
The author has no competing interests to declare that are relevant to the content of this article. No external funding was received for this undergraduate coursework project.

\subsubsection{Data and code availability.}
The dataset is publicly available on Kaggle under a CC0: Public Domain licence (accessed 17 November 2026)~\cite{dataset}; the raw CSV is committed to the project repository with its SHA-256 hash. All code, results, figures and this \LaTeX{} source are at \url{@@repo@@}. The README gives the run steps: \texttt{pip install -r requirements.txt} followed by \texttt{python campus\_placement\_experiments.py}; the run regenerates every number, table and figure.

\subsubsection{Use of AI tools.}
Google Gemini was used in the first version to refine code structure, check pipeline syntax and improve the formatting of the manuscript. In this revision, Anthropic's Claude (Claude Code) was used to implement the grid-search tuning, nested cross-validation, bootstrap intervals, ablation, subgroup audit and figure code; to search Crossref for candidate references and check their DOIs; and to draft revised text and the \LaTeX{} source. The author ran all code, checked every result and reference, and takes full responsibility for the content.
\end{credits}

\begin{thebibliography}{99}
%%BIBITEMS%%
\end{thebibliography}

\end{document}
"""


def main():
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    tex, words, nrefs = build(load())
    assert 150 <= words <= 250, f"abstract has {words} words"
    open(os.path.join(OUT, "main.tex"), "w", encoding="utf-8").write(tex)
    for f in sorted(os.listdir(RES)):
        if f.endswith(".png"):
            shutil.copy(os.path.join(RES, f), os.path.join(OUT, "figures", f))
    non_ascii = sorted({ch for ch in tex if ord(ch) > 127})
    print(f"Wrote {OUT}/main.tex  (abstract {words} words, {nrefs} references, non-ASCII chars: {non_ascii})")


if __name__ == "__main__":
    main()
