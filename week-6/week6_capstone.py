"""
Week 6 — Final Data Science Capstone Project
YuvaIntern Data Analyst Internship in Hyderabad
Intern: Abhimanyu Mhatre

Problem: Classify breast masses as malignant vs benign from 30 morphometric
features computed from digitised fine-needle aspirate (FNA) images.

Data: Breast Cancer Wisconsin (Diagnostic), Wolberg et al. (1993),
UCI Machine Learning Repository, DOI 10.24432/C5DW2B (CC BY 4.0),
loaded via scikit-learn `load_breast_cancer` (569 rows, 30 features).

IMPORTANT: Educational capstone only. This is NOT a medical device and
must NOT be used for clinical diagnosis or patient care.

Run:  pip install pandas numpy matplotlib scikit-learn
      python week6_capstone.py
Outputs (relative to this file): data/breast_cancer_wisconsin.csv,
charts/*.png, results.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent
CHARTS, DATA = BASE / "charts", BASE / "data"
CHARTS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
RANDOM_STATE = 42
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10})
TEAL, CORAL, NAVY, GREY = "#0f766e", "#e11d48", "#1e3a5f", "#64748b"
COLORS = {"Logistic Regression": TEAL, "Random Forest": "#2563eb",
          "Gradient Boosting": "#7c3aed", "SVM (RBF)": CORAL}


def save(fig, name):
    fig.savefig(CHARTS / name); plt.close(fig); print("chart:", name)


def main():
    # ---------- 1. Load & define target (malignant = positive class = 1) ----------
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    # sklearn encodes 0=malignant, 1=benign; invert so malignant (the event we
    # must not miss) is the positive class for recall / false-negative analysis.
    y = (bunch.target == 0).astype(int).rename("malignant")
    df = X.copy(); df["diagnosis"] = np.where(y == 1, "malignant", "benign")
    df["malignant"] = y.values
    df.to_csv(DATA / "breast_cancer_wisconsin.csv", index=False)

    n, p = X.shape
    counts = y.value_counts().sort_index()  # 0 benign, 1 malignant
    print(f"Rows={n} features={p} benign={counts[0]} malignant={counts[1]}")
    print("Missing values:", int(X.isna().sum().sum()), "| duplicates:", int(df.duplicated().sum()))

    desc = X.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    class_means = df.groupby("diagnosis")[list(X.columns)].mean().T
    class_means["ratio_mal_ben"] = class_means["malignant"] / class_means["benign"]
    corr = X.corr()
    # strongest absolute feature pairs (excluding self)
    pairs = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
             .rename("r").reset_index().rename(columns={"level_0": "a", "level_1": "b"}))
    pairs["abs_r"] = pairs["r"].abs()
    top_pairs = pairs.sort_values("abs_r", ascending=False).head(10)
    corr_with_y = X.assign(malignant=y.values).corr()["malignant"].drop("malignant").sort_values(key=abs, ascending=False)

    # ---------- 2. EDA charts ----------
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar(["Benign", "Malignant"], [counts[0], counts[1]], color=[TEAL, CORAL])
    for i, v in enumerate([counts[0], counts[1]]):
        ax.text(i, v + 8, f"{v}\n({v/n:.1%})", ha="center", fontweight="bold")
    ax.set_ylim(0, counts[0] * 1.25); ax.set_ylabel("Cases")
    ax.set_title("Class balance — 569 FNA cases"); save(fig, "01_class_balance.png")

    top_ratio = class_means.sort_values("ratio_mal_ben", ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top_ratio.index[::-1], top_ratio["ratio_mal_ben"][::-1], color=CORAL)
    ax.axvline(1, color=NAVY, ls="--", lw=1); ax.set_xlabel("Mean in malignant / mean in benign")
    ax.set_title("Features most elevated in malignant masses (ratio of class means)")
    save(fig, "02_class_mean_ratios.png")

    feats4 = ["worst radius", "worst concave points", "mean concavity", "worst perimeter"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for ax, f in zip(axes.ravel(), feats4):
        for lab, c in [("benign", TEAL), ("malignant", CORAL)]:
            ax.hist(df.loc[df.diagnosis == lab, f], bins=28, alpha=.65, label=lab, color=c)
        ax.set_title(f); ax.legend(fontsize=8)
    fig.suptitle("Distributions of four discriminative features by diagnosis")
    save(fig, "03_feature_histograms.png")

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, f in zip(axes, ["mean radius", "mean texture", "mean smoothness"]):
        data = [df.loc[df.diagnosis == l, f] for l in ["benign", "malignant"]]
        bp = ax.boxplot(data, labels=["Benign", "Malignant"], patch_artist=True)
        bp["boxes"][0].set_facecolor("#99f6e4"); bp["boxes"][1].set_facecolor("#fecdd3")
        ax.set_title(f)
    fig.suptitle("Size separates classes; texture/smoothness overlap more")
    save(fig, "04_boxplots.png")

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(p), X.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(p), X.columns, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=.85, label="Pearson r")
    ax.set_title("Feature correlation matrix (30 morphometric features)")
    save(fig, "05_correlation_heatmap.png")

    scaler_all = StandardScaler().fit(X)
    pcs = PCA(n_components=2, random_state=RANDOM_STATE).fit(scaler_all.transform(X))
    Z = pcs.transform(scaler_all.transform(X))
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for lab, c, m in [(0, TEAL, "o"), (1, CORAL, "^")]:
        ax.scatter(Z[y == lab, 0], Z[y == lab, 1], s=22, alpha=.75, color=c, marker=m,
                   label="Benign" if lab == 0 else "Malignant")
    ax.set_xlabel(f"PC1 ({pcs.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pcs.explained_variance_ratio_[1]:.1%} variance)")
    ax.legend(); ax.set_title("PCA projection (scaled features) — strong but imperfect separation")
    save(fig, "06_pca_scatter.png")

    # ---------- 3. Split, pipelines, models ----------
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    print(f"Train={len(X_tr)} Test={len(X_te)} test malignant={int(y_te.sum())}")

    models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, C=1.0, random_state=RANDOM_STATE))]),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVM (RBF)": Pipeline([("scaler", StandardScaler()),
            ("clf", SVC(C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE))]),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
               "f1": "f1", "roc_auc": "roc_auc"}
    results, probs, preds = {}, {}, {}
    for name, model in models.items():
        cvr = cross_validate(model, X_tr, y_tr, cv=cv, scoring=scoring)
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_te)[:, 1]; pred = (prob >= 0.5).astype(int)
        probs[name], preds[name] = prob, pred
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        results[name] = {
            "cv": {k: {"mean": float(cvr[f"test_{k}"].mean()),
                       "std": float(cvr[f"test_{k}"].std())} for k in scoring},
            "test": {
                "accuracy": float(accuracy_score(y_te, pred)),
                "precision_malignant": float(precision_score(y_te, pred)),
                "recall_malignant_sensitivity": float(recall_score(y_te, pred)),
                "specificity_benign": float(tn / (tn + fp)),
                "f1_malignant": float(f1_score(y_te, pred)),
                "roc_auc": float(roc_auc_score(y_te, prob)),
                "average_precision": float(average_precision_score(y_te, prob)),
                "brier_score": float(brier_score_loss(y_te, prob)),
                "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
            },
        }
        t = results[name]["test"]
        print(f"{name:22s} acc={t['accuracy']:.4f} prec={t['precision_malignant']:.4f} "
              f"rec={t['recall_malignant_sensitivity']:.4f} F1={t['f1_malignant']:.4f} "
              f"AUC={t['roc_auc']:.4f} FN={fn} FP={fp}")

    best_name = max(results, key=lambda k: results[k]["test"]["f1_malignant"])
    # tie-break note recorded; also best by recall then AUC for discussion
    print("Best by test F1:", best_name)

    # ---------- 4. Evaluation charts ----------
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for name in models:
        fpr, tpr, _ = roc_curve(y_te, probs[name])
        ax.plot(fpr, tpr, color=COLORS[name], lw=2,
                label=f"{name} (AUC={results[name]['test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GREY); ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (malignant recall)"); ax.legend(fontsize=8)
    ax.set_title("ROC curves — held-out test set (n=114)"); save(fig, "07_roc_curves.png")

    fig, ax = plt.subplots(figsize=(7, 5.2))
    for name in models:
        prec, rec, _ = precision_recall_curve(y_te, probs[name])
        ax.plot(rec, prec, color=COLORS[name], lw=2,
                label=f"{name} (AP={results[name]['test']['average_precision']:.3f})")
    ax.axhline(y_te.mean(), ls="--", color=GREY, label=f"Prevalence ({y_te.mean():.2f})")
    ax.set_xlabel("Recall (malignant)"); ax.set_ylabel("Precision (malignant)")
    ax.legend(fontsize=8); ax.set_title("Precision–recall curves — test set")
    save(fig, "08_precision_recall_curves.png")

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7))
    for ax, name in zip(axes.ravel(), models):
        cm = confusion_matrix(y_te, preds[name])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        fontweight="bold", color="white" if cm[i, j] > cm.max()/2 else NAVY)
        ax.set_xticks([0, 1], ["Pred benign", "Pred malignant"], fontsize=8)
        ax.set_yticks([0, 1], ["True benign", "True malignant"], fontsize=8)
        ax.set_title(name, fontsize=10)
    fig.suptitle("Confusion matrices at 0.50 threshold (test n=114; FN = bottom-left)")
    save(fig, "09_confusion_matrices.png")

    metrics = ["accuracy", "precision_malignant", "recall_malignant_sensitivity", "f1_malignant", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    x = np.arange(len(labels)); w = 0.19
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, name in enumerate(models):
        vals = [results[name]["test"][m] for m in metrics]
        ax.bar(x + (i - 1.5) * w, vals, w, label=name, color=COLORS[name])
    ax.set_xticks(x, labels); ax.set_ylim(0.85, 1.005); ax.legend(fontsize=8, ncol=2)
    ax.set_title("Test metrics by model (y-axis truncated at 0.85 — read values in tables)")
    save(fig, "10_model_comparison.png")

    # CV F1 spread
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    cv_f1 = []
    for name, model in models.items():
        from sklearn.base import clone
        cv_f1.append(cross_validate(clone(model), X_tr, y_tr, cv=cv, scoring="f1")["test_score"])
    bp = ax.boxplot(cv_f1, labels=list(models), patch_artist=True)
    for patch, name in zip(bp["boxes"], models):
        patch.set_facecolor(COLORS[name]); patch.set_alpha(.55)
    ax.set_ylabel("F1 (malignant)"); plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    ax.set_title("5-fold stratified CV F1 on training set (n=455)")
    save(fig, "11_cv_f1_boxplot.png")

    # ---------- 5. Explainability ----------
    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(imp.head(15).index[::-1], imp.head(15).values[::-1], color="#2563eb")
    ax.set_xlabel("Impurity-based importance"); ax.set_title("Random Forest — top 15 feature importances")
    save(fig, "12_rf_feature_importance.png")

    perm = permutation_importance(models[best_name], X_te, y_te, n_repeats=20,
                                  random_state=RANDOM_STATE, scoring="f1")
    perm_s = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(perm_s.head(15).index[::-1], perm_s.head(15).values[::-1], color=TEAL)
    ax.set_xlabel("Mean drop in test F1 when feature is shuffled")
    ax.set_title(f"Permutation importance — {best_name} (test set, 20 repeats)")
    save(fig, "13_permutation_importance.png")

    lr = models["Logistic Regression"].named_steps["clf"]
    coef = pd.Series(lr.coef_[0], index=X.columns).sort_values(key=abs, ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(coef.index[::-1], coef.values[::-1],
            color=[CORAL if v > 0 else TEAL for v in coef.values[::-1]])
    ax.axvline(0, color=NAVY, lw=1); ax.set_xlabel("Standardised coefficient (log-odds of malignant)")
    ax.set_title("Logistic Regression — largest standardised coefficients")
    save(fig, "14_logistic_coefficients.png")

    # ---------- 6. Threshold + calibration (best model) ----------
    prob_best = probs[best_name]
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    sweep = []
    for th in thresholds:
        p_thr = (prob_best >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, p_thr).ravel()
        sweep.append({"threshold": float(th), "precision": float(precision_score(y_te, p_thr, zero_division=0)),
                      "recall": float(recall_score(y_te, p_thr, zero_division=0)),
                      "f1": float(f1_score(y_te, p_thr, zero_division=0)),
                      "fn": int(fn), "fp": int(fp)})
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(thresholds, [s["precision"] for s in sweep], "o-", label="Precision", color=TEAL)
    ax.plot(thresholds, [s["recall"] for s in sweep], "s-", label="Recall (malignant)", color=CORAL)
    ax.plot(thresholds, [s["f1"] for s in sweep], "^-", label="F1", color=NAVY)
    ax.axvline(0.5, ls="--", color=GREY); ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score"); ax.legend(); ax.set_title(f"Threshold trade-off — {best_name} (test set)")
    save(fig, "15_threshold_tradeoff.png")

    # calibration bins (quantile-ish fixed bins, small-n caveat in report)
    bins = np.linspace(0, 1, 6); bin_id = np.digitize(prob_best, bins) - 1
    cal = []
    for b in range(5):
        m = bin_id == b
        if m.sum():
            cal.append({"bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}", "n": int(m.sum()),
                        "mean_predicted": float(prob_best[m].mean()),
                        "observed_rate": float(y_te.values[m].mean())})
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="Perfect calibration")
    ax.plot([c["mean_predicted"] for c in cal], [c["observed_rate"] for c in cal],
            "o-", color=COLORS[best_name], label=best_name)
    for c in cal:
        ax.annotate(f"n={c['n']}", (c["mean_predicted"], c["observed_rate"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed malignant rate")
    ax.legend(); ax.set_title("Calibration check (5 bins, test n=114 — illustrative only)")
    save(fig, "16_calibration.png")

    # error cases for best model
    err = X_te.copy(); err["true"] = y_te.values; err["prob_malignant"] = prob_best
    err["pred"] = preds[best_name]
    errors = err[err.true != err.pred].copy()
    errors["error_type"] = np.where(errors.true == 1, "false_negative", "false_positive")
    print(errors[["true", "pred", "prob_malignant", "error_type"]].to_string())

    out = {
        "dataset": {"name": "Breast Cancer Wisconsin (Diagnostic)",
                    "source": "Wolberg et al. (1993), UCI ML Repository, DOI 10.24432/C5DW2B, CC BY 4.0, via sklearn load_breast_cancer",
                    "rows": int(n), "features": int(p), "benign": int(counts[0]),
                    "malignant": int(counts[1]), "missing": int(X.isna().sum().sum()),
                    "duplicates": int(df.duplicated().sum())},
        "split": {"train": int(len(X_tr)), "test": int(len(X_te)),
                  "test_malignant": int(y_te.sum()), "test_benign": int((1 - y_te).sum()),
                  "stratified": True, "random_state": RANDOM_STATE, "positive_class": "malignant"},
        "pca_variance_ratio": [float(v) for v in pcs.explained_variance_ratio_],
        "top_correlations_with_malignant": {k: float(v) for k, v in corr_with_y.head(10).items()},
        "top_feature_pairs": [{"a": r.a, "b": r.b, "r": float(r.r)} for r in top_pairs.itertuples()],
        "class_mean_ratios_top": {k: float(v) for k, v in top_ratio["ratio_mal_ben"].items()},
        "describe": {k: {m: float(desc.loc[k, m]) for m in desc.columns} for k in desc.index},
        "models": results, "best_by_test_f1": best_name,
        "rf_importance_top15": {k: float(v) for k, v in imp.head(15).items()},
        "permutation_importance_top15": {k: float(v) for k, v in perm_s.head(15).items()},
        "logistic_coefficients_top15": {k: float(v) for k, v in coef.items()},
        "threshold_sweep_best": sweep, "calibration_best": cal,
        "errors_best": [{"index": int(i), "true": int(r.true), "pred": int(r.pred),
                         "prob_malignant": float(r.prob_malignant), "error_type": r.error_type}
                        for i, r in errors.iterrows()],
    }
    (BASE / "results.json").write_text(json.dumps(out, indent=2))
    print("Wrote results.json, CSV, and", len(list(CHARTS.glob('*.png'))), "charts")
    return out


if __name__ == "__main__":
    main()
