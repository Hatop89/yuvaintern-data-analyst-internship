"""
Week 1 — Data Science Fundamentals Assessment
Abhimanyu Mhatre | YuvaIntern Data Analyst Internship (Hyderabad)

Datasets
--------
1. Synthetic student-scores practice dataset (seed=42, clearly labelled synthetic).
   Generated in this file so every run reproduces identical numbers.
2. Iris dataset via scikit-learn (Fisher, 1936; UCI Machine Learning Repository).

Outputs (written next to this file)
-----------------------------------
data/student_scores_synthetic.csv, data/iris.csv
charts/*.png (8 charts)
results.json (every number quoted in the report)

Run:  python3 week1_fundamentals.py
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
CHARTS = BASE / "charts"
DATA.mkdir(exist_ok=True)
CHARTS.mkdir(exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)
plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, TEAL, AMBER, CORAL = "#1B3A5C", "#1F8A8C", "#E8A33D", "#D95D5D"


# ---------------------------------------------------------------- OOP basics
@dataclass
class Student:
    """A tiny domain object: attributes, a method, and a computed property."""
    student_id: int
    group: str
    study_hours: float
    scores: dict = field(default_factory=dict)

    @property
    def average(self) -> float:
        return float(np.mean(list(self.scores.values()))) if self.scores else float("nan")

    def grade(self) -> str:
        a = self.average
        return "A" if a >= 85 else "B" if a >= 70 else "C" if a >= 55 else "D"


def safe_divide(a: float, b: float) -> float:
    """Error-handling example: fail loudly and clearly, never silently."""
    try:
        return a / b
    except ZeroDivisionError as exc:
        raise ValueError("Denominator must not be zero") from exc


def describe(series: pd.Series) -> dict:
    """Descriptive statistics for one numeric series."""
    q1, med, q3 = series.quantile([0.25, 0.5, 0.75])
    return {
        "n": int(series.count()), "mean": round(float(series.mean()), 4),
        "median": round(float(med), 4), "mode": round(float(series.mode().iloc[0]), 4),
        "std_sample": round(float(series.std(ddof=1)), 4),
        "std_population": round(float(series.std(ddof=0)), 4),
        "variance_sample": round(float(series.var(ddof=1)), 4),
        "min": round(float(series.min()), 4), "max": round(float(series.max()), 4),
        "range": round(float(series.max() - series.min()), 4),
        "q1": round(float(q1), 4), "q3": round(float(q3), 4),
        "iqr": round(float(q3 - q1), 4),
        "skewness": round(float(series.skew()), 4),
        "kurtosis_excess": round(float(series.kurtosis()), 4),
        "cv_percent": round(float(series.std(ddof=1) / series.mean() * 100), 4),
    }


def mean_ci(series: pd.Series, confidence: float = 0.95) -> list:
    """t-based confidence interval for a mean."""
    n = len(series)
    sem = stats.sem(series)
    lo, hi = stats.t.interval(confidence, n - 1, loc=series.mean(), scale=sem)
    return [round(float(lo), 4), round(float(hi), 4)]


def cohens_d(a: pd.Series, b: pd.Series) -> float:
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                       / (len(a) + len(b) - 2))
    return round(float((a.mean() - b.mean()) / pooled), 4)


def main() -> dict:
    results: dict = {"seed": SEED}

    # ------------------------------------------------ synthetic student data
    n = 240
    group = rng.choice(["A", "B"], size=n, p=[0.5, 0.5])          # nominal
    study_hours = np.clip(rng.normal(6.0, 2.0, n), 0.5, 14)        # ratio
    attendance = np.clip(rng.normal(82, 10, n), 40, 100)            # ratio (%)
    # Group B received structured revision support: +4 marks on average.
    boost = np.where(group == "B", 4.0, 0.0)
    maths = np.clip(38 + 4.2 * study_hours + 0.18 * attendance + boost
                    + rng.normal(0, 7, n), 0, 100)
    science = np.clip(0.75 * maths + 12 + rng.normal(0, 6, n), 0, 100)
    english = np.clip(52 + 1.6 * study_hours + 0.15 * attendance
                      + rng.normal(0, 8, n), 0, 100)
    satisfaction = np.clip(np.round(2.6 + 0.18 * study_hours
                                    + rng.normal(0, 0.8, n)), 1, 5).astype(int)  # ordinal
    students = pd.DataFrame({
        "student_id": np.arange(1, n + 1), "group": group,
        "study_hours_per_week": study_hours.round(2),
        "attendance_percent": attendance.round(2),
        "maths": maths.round(2), "science": science.round(2),
        "english": english.round(2), "satisfaction_1_to_5": satisfaction,
    })
    students["average_score"] = students[["maths", "science", "english"]].mean(axis=1).round(2)
    students["grade"] = pd.cut(students["average_score"], [0, 55, 70, 85, 100],
                               labels=["D", "C", "B", "A"], include_lowest=True)
    students.to_csv(DATA / "student_scores_synthetic.csv", index=False)

    # OOP demonstration on the first five rows
    demo = [Student(int(r.student_id), r.group, float(r.study_hours_per_week),
                    {"maths": r.maths, "science": r.science, "english": r.english})
            for r in students.head(5).itertuples()]
    results["oop_demo"] = [{"id": s.student_id, "group": s.group,
                            "average": round(s.average, 2), "grade": s.grade()} for s in demo]
    results["error_handling_demo"] = {"safe_divide_10_by_4": safe_divide(10, 4)}

    numeric = ["study_hours_per_week", "attendance_percent", "maths",
               "science", "english", "average_score"]
    results["student_descriptives"] = {c: describe(students[c]) for c in numeric}
    results["student_mean_ci95"] = {c: mean_ci(students[c]) for c in numeric}
    results["grade_counts"] = {str(k): int(v) for k, v in
                               students["grade"].value_counts().sort_index().items()}
    results["group_counts"] = {str(k): int(v) for k, v in students["group"].value_counts().items()}
    results["satisfaction_counts"] = {str(k): int(v) for k, v in
                                      students["satisfaction_1_to_5"].value_counts().sort_index().items()}

    # Missing-value / data-quality audit (the dataset is clean by construction)
    results["data_quality"] = {
        "rows": int(len(students)), "columns": int(students.shape[1]),
        "missing_cells": int(students.isna().sum().sum()),
        "duplicate_student_ids": int(students["student_id"].duplicated().sum()),
        "maths_out_of_range": int((~students["maths"].between(0, 100)).sum()),
    }
    # IQR outlier rule on average_score
    q1, q3 = students["average_score"].quantile([0.25, 0.75]); iqr = q3 - q1
    out = students[(students["average_score"] < q1 - 1.5 * iqr) |
                   (students["average_score"] > q3 + 1.5 * iqr)]
    results["outliers_average_score_iqr"] = {
        "lower_fence": round(float(q1 - 1.5 * iqr), 4),
        "upper_fence": round(float(q3 + 1.5 * iqr), 4), "count": int(len(out))}

    # ------------------------------------------------------- correlations
    corr_cols = ["study_hours_per_week", "attendance_percent", "maths", "science", "english"]
    pearson = students[corr_cols].corr(method="pearson").round(4)
    spearman = students[corr_cols].corr(method="spearman").round(4)
    results["pearson_correlation"] = {r: {c: float(pearson.loc[r, c]) for c in corr_cols}
                                      for r in corr_cols}
    results["spearman_correlation"] = {r: {c: float(spearman.loc[r, c]) for c in corr_cols}
                                       for r in corr_cols}
    r, p = stats.pearsonr(students["study_hours_per_week"], students["maths"])
    results["study_hours_vs_maths"] = {"pearson_r": round(float(r), 4),
                                       "r_squared": round(float(r ** 2), 4),
                                       "p_value": float(p)}
    # Simple linear regression by hand-checked library call (maths ~ study hours)
    reg = stats.linregress(students["study_hours_per_week"], students["maths"])
    results["regression_maths_on_study_hours"] = {
        "slope": round(float(reg.slope), 4), "intercept": round(float(reg.intercept), 4),
        "r_value": round(float(reg.rvalue), 4), "p_value": float(reg.pvalue),
        "std_err_slope": round(float(reg.stderr), 4)}

    # ------------------------------------------- hypothesis tests: A vs B
    a = students.loc[students.group == "A", "maths"]
    b = students.loc[students.group == "B", "maths"]
    welch = stats.ttest_ind(b, a, equal_var=False)
    student_t = stats.ttest_ind(b, a, equal_var=True)
    mw = stats.mannwhitneyu(b, a, alternative="two-sided")
    results["group_maths_comparison"] = {
        "group_A": {"n": int(len(a)), "mean": round(float(a.mean()), 4),
                    "std": round(float(a.std(ddof=1)), 4), "ci95": mean_ci(a)},
        "group_B": {"n": int(len(b)), "mean": round(float(b.mean()), 4),
                    "std": round(float(b.std(ddof=1)), 4), "ci95": mean_ci(b)},
        "mean_difference_B_minus_A": round(float(b.mean() - a.mean()), 4),
        "welch_t": round(float(welch.statistic), 4), "welch_p": float(welch.pvalue),
        "student_t": round(float(student_t.statistic), 4), "student_p": float(student_t.pvalue),
        "mann_whitney_U": float(mw.statistic), "mann_whitney_p": float(mw.pvalue),
        "cohens_d": cohens_d(b, a),
        "levene_p_equal_variance": float(stats.levene(a, b).pvalue),
    }
    # One-sample test: is mean maths different from a benchmark of 70?
    one = stats.ttest_1samp(students["maths"], 70)
    results["one_sample_maths_vs_70"] = {"t": round(float(one.statistic), 4),
                                         "p_value": float(one.pvalue)}
    # Chi-square: grade distribution independent of group?
    table = pd.crosstab(students["group"], students["grade"])
    chi2, chi_p, dof, _ = stats.chi2_contingency(table)
    results["chi_square_grade_by_group"] = {
        "table": {str(r): {str(c): int(table.loc[r, c]) for c in table.columns}
                  for r in table.index},
        "chi2": round(float(chi2), 4), "dof": int(dof), "p_value": float(chi_p)}
    # ANOVA: maths across satisfaction levels (illustrative grouping)
    groups = [g["maths"].values for _, g in students.groupby("satisfaction_1_to_5")]
    f_stat, f_p = stats.f_oneway(*groups)
    results["anova_maths_by_satisfaction"] = {"F": round(float(f_stat), 4),
                                              "p_value": float(f_p),
                                              "k_groups": len(groups)}

    # ------------------------------------------ normality & distributions
    shapiro = stats.shapiro(students["maths"])
    dagostino = stats.normaltest(students["maths"])
    results["normality_maths"] = {
        "shapiro_W": round(float(shapiro.statistic), 4), "shapiro_p": float(shapiro.pvalue),
        "dagostino_statistic": round(float(dagostino.statistic), 4),
        "dagostino_p": float(dagostino.pvalue)}
    mu, sigma = students["maths"].mean(), students["maths"].std(ddof=1)
    results["normal_model_maths"] = {
        "mu": round(float(mu), 4), "sigma": round(float(sigma), 4),
        "p_score_above_85": round(float(1 - stats.norm.cdf(85, mu, sigma)), 4),
        "p_score_below_55": round(float(stats.norm.cdf(55, mu, sigma)), 4),
        "empirical_share_above_85": round(float((students["maths"] > 85).mean()), 4),
        "empirical_share_below_55": round(float((students["maths"] < 55).mean()), 4),
        "z_of_90": round(float((90 - mu) / sigma), 4)}
    # Binomial / Poisson worked probabilities
    results["probability_examples"] = {
        "binomial_p_at_least_8_of_10_pass_if_p_pass_0.8":
            round(float(1 - stats.binom.cdf(7, 10, 0.8)), 4),
        "poisson_p_exactly_3_queries_per_hour_lambda_2.5":
            round(float(stats.poisson.pmf(3, 2.5)), 4),
        "poisson_p_more_than_5_lambda_2.5":
            round(float(1 - stats.poisson.cdf(5, 2.5)), 4)}
    # Bayes worked example: a screening test (prevalence 1%, sens 99%, spec 95%)
    prev, sens, spec = 0.01, 0.99, 0.95
    ppv = sens * prev / (sens * prev + (1 - spec) * (1 - prev))
    results["bayes_screening_example"] = {
        "prevalence": prev, "sensitivity": sens, "specificity": spec,
        "p_disease_given_positive": round(float(ppv), 4)}

    # ------------------------------------------- sampling & the CLT demo
    # Population: a deliberately skewed (exponential) population.
    population = rng.exponential(scale=10.0, size=200_000)
    clt = {}
    for sample_n in (2, 5, 30, 100):
        means = np.array([rng.choice(population, size=sample_n, replace=False).mean()
                          for _ in range(2000)])
        clt[str(sample_n)] = {
            "mean_of_sample_means": round(float(means.mean()), 4),
            "std_of_sample_means": round(float(means.std(ddof=1)), 4),
            "theoretical_sem": round(float(population.std(ddof=0) / math.sqrt(sample_n)), 4),
            "skewness_of_sample_means": round(float(stats.skew(means)), 4)}
    results["clt_demo"] = {"population_mean": round(float(population.mean()), 4),
                           "population_std": round(float(population.std(ddof=0)), 4),
                           "population_skewness": round(float(stats.skew(population)), 4),
                           "by_sample_size": clt}
    # Bootstrap CI for mean maths (non-parametric cross-check of the t interval)
    boot = np.array([rng.choice(students["maths"].values, size=len(students),
                                 replace=True).mean() for _ in range(5000)])
    results["bootstrap_mean_maths"] = {
        "bootstrap_mean": round(float(boot.mean()), 4),
        "bootstrap_se": round(float(boot.std(ddof=1)), 4),
        "percentile_ci95": [round(float(np.percentile(boot, 2.5)), 4),
                            round(float(np.percentile(boot, 97.5)), 4)],
        "t_ci95": mean_ci(students["maths"])}

    # ------------------------------------------------------------- Iris
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    idf = iris.frame.copy()
    idf.columns = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm",
                   "petal_width_cm", "species_code"]
    idf["species"] = [iris.target_names[c] for c in idf["species_code"]]
    idf.to_csv(DATA / "iris.csv", index=False)
    iris_cols = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]
    results["iris"] = {
        "source": "Fisher (1936); UCI Machine Learning Repository, via scikit-learn load_iris",
        "n": int(len(idf)),
        "species_counts": {str(k): int(v) for k, v in idf["species"].value_counts().items()},
        "overall_descriptives": {c: describe(idf[c]) for c in iris_cols},
        "species_means": {sp: {c: round(float(g[c].mean()), 4) for c in iris_cols}
                          for sp, g in idf.groupby("species")},
        "species_std": {sp: {c: round(float(g[c].std(ddof=1)), 4) for c in iris_cols}
                        for sp, g in idf.groupby("species")},
    }
    icorr = idf[iris_cols].corr().round(4)
    results["iris"]["pearson_correlation"] = {r: {c: float(icorr.loc[r, c]) for c in iris_cols}
                                              for r in iris_cols}
    setosa = idf.loc[idf.species == "setosa", "petal_length_cm"]
    versicolor = idf.loc[idf.species == "versicolor", "petal_length_cm"]
    t_iris = stats.ttest_ind(versicolor, setosa, equal_var=False)
    results["iris"]["petal_length_setosa_vs_versicolor"] = {
        "setosa_mean": round(float(setosa.mean()), 4),
        "versicolor_mean": round(float(versicolor.mean()), 4),
        "welch_t": round(float(t_iris.statistic), 4), "p_value": float(t_iris.pvalue),
        "cohens_d": cohens_d(versicolor, setosa)}
    f_iris = stats.f_oneway(*[g["petal_length_cm"].values for _, g in idf.groupby("species")])
    results["iris"]["anova_petal_length_by_species"] = {
        "F": round(float(f_iris.statistic), 4), "p_value": float(f_iris.pvalue)}

    make_charts(students, idf, population, results)
    (BASE / "results.json").write_text(json.dumps(results, indent=2))
    return results


def make_charts(students: pd.DataFrame, idf: pd.DataFrame,
                population: np.ndarray, results: dict) -> None:
    # 1 — distribution of maths scores with fitted normal curve
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = students["maths"]
    ax.hist(x, bins=18, density=True, color=TEAL, alpha=0.75, edgecolor="white",
            label="Maths scores (synthetic, n=240)")
    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, x.mean(), x.std(ddof=1)), color=NAVY, lw=2,
            label=f"Normal fit (mean={x.mean():.1f}, sd={x.std(ddof=1):.1f})")
    ax.axvline(x.mean(), color=CORAL, ls="--", label="Mean")
    ax.axvline(x.median(), color=AMBER, ls=":", lw=2, label="Median")
    ax.set(xlabel="Maths score (0-100)", ylabel="Density",
           title="Figure 1. Distribution of maths scores with normal overlay")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(CHARTS / "fig01_maths_distribution.png"); plt.close(fig)

    # 2 — boxplots by group
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    data = [students.loc[students.group == g, "maths"] for g in ("A", "B")]
    bp = ax.boxplot(data, labels=["Group A", "Group B"], patch_artist=True)
    for patch, c in zip(bp["boxes"], [TEAL, AMBER]):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    ax.set(ylabel="Maths score", title="Figure 2. Maths scores by group (box plot)")
    fig.tight_layout(); fig.savefig(CHARTS / "fig02_maths_by_group_boxplot.png"); plt.close(fig)

    # 3 — scatter + regression line
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.scatter(students["study_hours_per_week"], students["maths"],
               s=22, alpha=0.65, color=TEAL, edgecolor="white", linewidth=0.4)
    reg = results["regression_maths_on_study_hours"]
    xs = np.linspace(students["study_hours_per_week"].min(),
                     students["study_hours_per_week"].max(), 50)
    ax.plot(xs, reg["intercept"] + reg["slope"] * xs, color=NAVY, lw=2,
            label=f"Fit: maths = {reg['intercept']:.1f} + {reg['slope']:.2f} x hours "
                  f"(r={reg['r_value']:.2f})")
    ax.set(xlabel="Study hours per week", ylabel="Maths score",
           title="Figure 3. Study hours vs maths score")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(CHARTS / "fig03_study_hours_scatter.png"); plt.close(fig)

    # 4 — correlation heatmap
    cols = ["study_hours_per_week", "attendance_percent", "maths", "science", "english"]
    corr = students[cols].corr()
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    im = ax.imshow(corr, cmap="RdYlBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), [c.replace("_", "\n") for c in cols], fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.85, label="Pearson r")
    ax.set_title("Figure 4. Pearson correlation matrix (student data)")
    fig.tight_layout(); fig.savefig(CHARTS / "fig04_correlation_heatmap.png"); plt.close(fig)

    # 5 — CLT demonstration
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
    for ax, sample_n in zip(axes.flat, (2, 5, 30, 100)):
        means = np.array([rng.choice(population, size=sample_n, replace=False).mean()
                          for _ in range(2000)])
        ax.hist(means, bins=30, color=TEAL, alpha=0.8, edgecolor="white")
        ax.set_title(f"Sample size n = {sample_n}", fontsize=10)
        ax.set_xlabel("Sample mean", fontsize=9)
    fig.suptitle("Figure 5. Central Limit Theorem: sampling distribution of the mean\n"
                 "(skewed exponential population, 2,000 samples each)", fontsize=11)
    fig.tight_layout(); fig.savefig(CHARTS / "fig05_clt_demo.png"); plt.close(fig)

    # 6 — Iris scatter by species
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for sp, c in zip(("setosa", "versicolor", "virginica"), (TEAL, AMBER, CORAL)):
        g = idf[idf.species == sp]
        ax.scatter(g["petal_length_cm"], g["petal_width_cm"], s=34, alpha=0.8,
                   color=c, edgecolor="white", linewidth=0.5, label=sp)
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)",
           title="Figure 6. Iris: petal length vs petal width by species")
    ax.legend(); fig.tight_layout(); fig.savefig(CHARTS / "fig06_iris_scatter.png"); plt.close(fig)

    # 7 — subject score distributions (violin)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    parts = ax.violinplot([students[c] for c in ("maths", "science", "english")],
                          showmeans=True, showmedians=True)
    for body, c in zip(parts["bodies"], (TEAL, AMBER, CORAL)):
        body.set_facecolor(c); body.set_alpha(0.65)
    ax.set_xticks([1, 2, 3], ["Maths", "Science", "English"])
    ax.set(ylabel="Score (0-100)", title="Figure 7. Score distributions by subject (violin plot)")
    fig.tight_layout(); fig.savefig(CHARTS / "fig07_subject_violins.png"); plt.close(fig)

    # 8 — grade counts by group
    table = pd.crosstab(students["group"], students["grade"])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    table.plot(kind="bar", ax=ax, color=[CORAL, AMBER, TEAL, NAVY], edgecolor="white")
    ax.set(xlabel="Group", ylabel="Number of students",
           title="Figure 8. Grade distribution by group")
    ax.legend(title="Grade"); plt.setp(ax.get_xticklabels(), rotation=0)
    fig.tight_layout(); fig.savefig(CHARTS / "fig08_grades_by_group.png"); plt.close(fig)


if __name__ == "__main__":
    out = main()
    g = out["group_maths_comparison"]
    print("Week 1 fundamentals — key results")
    print(f"  Students (synthetic, seed {SEED}): {out['data_quality']['rows']}")
    print(f"  Maths mean {out['student_descriptives']['maths']['mean']:.2f}, "
          f"median {out['student_descriptives']['maths']['median']:.2f}, "
          f"sd {out['student_descriptives']['maths']['std_sample']:.2f}")
    print(f"  Study hours vs maths: r = {out['study_hours_vs_maths']['pearson_r']:.3f}")
    print(f"  Group B - A maths difference: {g['mean_difference_B_minus_A']:.2f} "
          f"(Welch p = {g['welch_p']:.4g}, Cohen's d = {g['cohens_d']:.3f})")
    print(f"  Iris petal length ANOVA F = {out['iris']['anova_petal_length_by_species']['F']:.1f}")
    print("  Wrote data/*.csv, charts/*.png and results.json")
