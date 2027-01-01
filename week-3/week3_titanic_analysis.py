"""
Week 3 — Real-World Dataset Analysis Project
YuvaIntern Data Analyst Internship (Hyderabad)
Author: Abhimanyu Mhatre

Dataset: Titanic passenger data (891 rows) via seaborn.load_dataset('titanic').
Provenance: seaborn's bundled copy derives from the widely used Kaggle
'Titanic - Machine Learning from Disaster' training set, itself compiled
from historical passenger lists. This script loads the local CSV in data/
if present, otherwise downloads via seaborn and saves it.

Outputs: data/titanic_raw.csv, data/titanic_cleaned.csv, charts/*.png,
results.json. Run: python3 week3_titanic_analysis.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

BASE = Path(__file__).resolve().parent
DATA, CHARTS = BASE / "data", BASE / "charts"
DATA.mkdir(exist_ok=True); CHARTS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})


def load_data() -> pd.DataFrame:
    raw = DATA / "titanic_raw.csv"
    if raw.exists():
        df = pd.read_csv(raw)
        print(f"Loaded local {raw} {df.shape}")
    else:
        df = sns.load_dataset("titanic")
        df.to_csv(raw, index=False)
        print(f"Downloaded via seaborn, saved {raw} {df.shape}")
    return df


def save(fig, name):
    fig.savefig(CHARTS / name); plt.close(fig); print("chart:", name)


def rate_table(df, col):
    g = df.groupby(col, observed=True)["survived"].agg(["count", "sum", "mean"])
    g.columns = ["n", "survivors", "survival_rate"]
    return g


def main():
    df = load_data()
    results = {"dataset": "Titanic (seaborn load_dataset)", "rows": int(len(df)),
               "columns": list(df.columns), "overall_survival_rate": float(df.survived.mean()),
               "survivors": int(df.survived.sum()), "deaths": int((1 - df.survived).sum())}
    print(df.shape); print(df.dtypes); print(df.head())
    print(df.describe(include="all").T)

    # ---- Data quality audit ----
    missing = df.isna().sum()
    results["missing"] = {k: {"count": int(v), "pct": float(v / len(df) * 100)}
                          for k, v in missing.items()}
    results["duplicate_feature_rows"] = int(df.duplicated().sum())
    results["dtypes"] = {k: str(v) for k, v in df.dtypes.items()}
    for c in ["age", "fare", "sibsp", "parch"]:
        s = df[c].dropna(); q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
        results.setdefault("numeric_summary", {})[c] = {
            "mean": float(s.mean()), "median": float(s.median()), "std": float(s.std()),
            "min": float(s.min()), "max": float(s.max()), "q1": float(q1), "q3": float(q3),
            "skew": float(s.skew()), "iqr_outliers": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())}

    # ---- Cleaning / feature engineering (documented, reversible) ----
    clean = df.copy()
    # Age: median imputation overall + flag; also group-median variant kept for sensitivity
    clean["age_missing"] = clean["age"].isna().astype(int)
    age_median = clean["age"].median()
    clean["age"] = clean["age"].fillna(age_median)
    # Embarked: only 2 missing -> mode imputation
    clean["embarked"] = clean["embarked"].fillna(clean["embarked"].mode()[0])
    clean["embark_town"] = clean["embark_town"].fillna(clean["embark_town"].mode()[0])
    # Deck: 77% missing -> keep as 'Unknown', never impute a cabin deck
    clean["deck"] = clean["deck"].astype(object).fillna("Unknown")
    clean["family_size"] = clean["sibsp"] + clean["parch"] + 1
    clean["is_alone"] = (clean["family_size"] == 1).astype(int)
    clean["age_group"] = pd.cut(clean["age"], [0, 12, 18, 35, 60, 120],
                                labels=["Child (0-12)", "Teen (13-18)", "Young adult (19-35)",
                                        "Adult (36-60)", "Senior (60+)"])
    clean["fare_group"] = pd.qcut(clean["fare"], 4, labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"],
                                  duplicates="drop")
    clean["title_group"] = clean["who"]  # man / woman / child proxy already in source
    clean.to_csv(DATA / "titanic_cleaned.csv", index=False)
    results["cleaning"] = {"age_median_imputed": float(age_median),
                           "age_imputed_n": int(df.age.isna().sum()),
                           "embarked_imputed_n": int(df.embarked.isna().sum()),
                           "deck_unknown_n": int(df.deck.isna().sum()),
                           "cleaned_rows": int(len(clean)),
                           "cleaned_missing_total": int(clean.isna().sum().sum())}

    # ---- Group survival rates ----
    for col in ["pclass", "sex", "embarked", "who", "age_group", "fare_group", "family_size", "deck"]:
        t = rate_table(clean, col)
        results[f"survival_by_{col}"] = {str(k): {"n": int(r.n), "survivors": int(r.survivors),
                                         "rate": float(r.survival_rate)} for k, r in t.iterrows()}
        print(f"\nSurvival by {col}\n", t)
    # Cross-tabs
    ct = pd.crosstab(clean["pclass"], clean["sex"], values=clean["survived"], aggfunc="mean")
    results["survival_class_x_sex"] = {str(i): {str(c): float(ct.loc[i, c]) for c in ct.columns} for i in ct.index}
    results["corr_with_survived"] = {c: float(clean[c].corr(clean["survived"]))
                                     for c in ["pclass", "age", "sibsp", "parch", "fare", "family_size"]}
    corr = clean[["survived", "pclass", "age", "sibsp", "parch", "fare", "family_size"]].corr()
    results["correlation_matrix"] = {i: {c: float(corr.loc[i, c]) for c in corr.columns} for i in corr.index}

    # ---- Statistical tests ----
    tests = {}
    for col in ["sex", "pclass", "embarked", "who"]:
        table = pd.crosstab(clean[col], clean["survived"])
        chi2, p, dof, _ = stats.chi2_contingency(table)
        n = table.values.sum(); r, k = table.shape
        cramers_v = float(np.sqrt(chi2 / (n * (min(r, k) - 1))))
        tests[f"chi_square_{col}_vs_survived"] = {"chi2": float(chi2), "p_value": float(p),
                                                  "dof": int(dof), "cramers_v": cramers_v}
    for col in ["age", "fare", "family_size"]:
        a = clean.loc[clean.survived == 1, col]; b = clean.loc[clean.survived == 0, col]
        t, p = stats.ttest_ind(a, b, equal_var=False)
        u, pu = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled = np.sqrt(((len(a)-1)*a.var() + (len(b)-1)*b.var()) / (len(a)+len(b)-2))
        tests[f"welch_t_{col}_by_survival"] = {"t": float(t), "p_value": float(p),
            "mean_survived": float(a.mean()), "mean_died": float(b.mean()),
            "median_survived": float(a.median()), "median_died": float(b.median()),
            "cohens_d": float((a.mean()-b.mean())/pooled),
            "mannwhitney_u": float(u), "mannwhitney_p": float(pu)}
    results["statistical_tests"] = tests
    print(json.dumps(tests, indent=2))

    # Optional logistic-regression-style insight (interpretation aid, not the focus)
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        X = pd.get_dummies(clean[["pclass", "sex", "age", "fare", "family_size", "embarked"]],
                           columns=["sex", "embarked"], drop_first=True, dtype=float)
        y = clean["survived"]
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
        model.fit(X, y)
        coefs = dict(zip(X.columns, model[-1].coef_[0].round(3)))
        results["logistic_regression_optional"] = {
            "cv_accuracy_mean": float(scores.mean()), "cv_accuracy_std": float(scores.std()),
            "standardised_coefficients": {k: float(v) for k, v in coefs.items()},
            "note": "Interpretation aid only; Week 3 focus is EDA, not prediction."}
    except Exception as e:  # sklearn optional
        results["logistic_regression_optional"] = {"unavailable": str(e)}
    print(results["logistic_regression_optional"])

    # ---- Charts (>=10) ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.countplot(data=clean, x="survived", hue="survived", legend=False, ax=ax)
    ax.set_xticklabels(["Died (0)", "Survived (1)"]); ax.set_title("Overall survival outcome (n=891)")
    save(fig, "01_overall_survival.png")

    for i, (col, title) in enumerate([("pclass", "Survival rate by passenger class"),
            ("sex", "Survival rate by sex"), ("embarked", "Survival rate by port of embarkation"),
            ("age_group", "Survival rate by age group"), ("fare_group", "Survival rate by fare quartile"),
            ("family_size", "Survival rate by family size")], start=2):
        t = rate_table(clean, col).reset_index()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=t, x=col, y="survival_rate", hue=col, legend=False, ax=ax)
        ax.axhline(clean.survived.mean(), color="red", ls="--", label="Overall rate")
        for _, r in t.iterrows():
            ax.text(list(t[col]).index(r[col]), r.survival_rate + .015, f"{r.survival_rate:.1%}\nn={int(r.n)}", ha="center", fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_ylabel("Survival rate"); ax.set_title(title); ax.legend()
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        save(fig, f"{i:02d}_survival_by_{col}.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.histplot(data=df, x="age", hue="survived", bins=30, kde=True, ax=axes[0]); axes[0].set_title("Age distribution by survival")
    sns.histplot(data=clean, x="fare", hue="survived", bins=40, kde=True, ax=axes[1]); axes[1].set_title("Fare distribution by survival (raw scale)")
    save(fig, "08_age_fare_histograms.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(np.log1p(clean.fare), bins=30, kde=True, ax=ax)
    ax.set_xlabel("log(1 + fare)"); ax.set_title("Log-transformed fare — near-normal after transform")
    save(fig, "09_log_fare_histogram.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(data=clean, x="survived", y="age", hue="survived", legend=False, ax=axes[0]); axes[0].set_title("Age by survival (box plot)")
    sns.boxplot(data=clean, x="pclass", y="fare", hue="pclass", legend=False, ax=axes[1]); axes[1].set_ylim(0, 300); axes[1].set_title("Fare by class (box plot, capped at 300)")
    save(fig, "10_boxplots_age_fare.png")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.scatterplot(data=clean, x="age", y="fare", hue="survived", alpha=.6, ax=ax)
    ax.set_ylim(0, 300); ax.set_title("Age vs fare, coloured by survival")
    save(fig, "11_scatter_age_fare.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation heatmap (numeric variables)")
    save(fig, "12_correlation_heatmap.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(ct, annot=True, fmt=".1%", cmap="YlGnBu", ax=ax)
    ax.set_title("Survival rate: class x sex"); ax.set_ylabel("Passenger class")
    save(fig, "13_heatmap_class_sex.png")

    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    miss[miss > 0].plot(kind="bar", ax=ax, color="#c0392b")
    ax.set_ylabel("% missing"); ax.set_title("Missingness by column (only columns with gaps)")
    save(fig, "14_missingness.png")

    # Line chart: survival by single year of age (smoothed, n>=5)
    by_age = clean.groupby("age")["survived"].agg(["mean", "count"]).query("count>=5")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(by_age.index, by_age["mean"].rolling(5, center=True).mean(), marker="o", ms=3)
    ax.axhline(clean.survived.mean(), color="red", ls="--"); ax.set_xlabel("Age (years)")
    ax.set_ylabel("Survival rate (5-point rolling mean)"); ax.set_title("Survival by age — line chart")
    save(fig, "15_survival_by_age_line.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.violinplot(data=clean, x="pclass", y="age", hue="survived", split=True, ax=ax)
    ax.set_title("Age distribution by class and survival (violin)")
    save(fig, "16_violin_age_class_survival.png")

    (BASE / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print("\nWrote results.json, cleaned CSV and charts.")
    return results


if __name__ == "__main__":
    main()
