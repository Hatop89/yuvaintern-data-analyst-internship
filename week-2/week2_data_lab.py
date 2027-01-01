"""
Week 2 — Hands-On Data Lab Implementation
YuvaIntern Data Analyst Internship (Hyderabad)
Author: Abhimanyu Mhatre

Dataset: Tips (244 restaurant bills), via seaborn load_dataset('tips').
Original source cited by seaborn: Bryant & Smith (1995), Practical Data
Analysis: Case Studies in Business Statistics. The CSV saved beside this
script (tips.csv) lets the lab run offline; if it is absent the script
falls back to seaborn's loader.

Run:  python3 week2_data_lab.py
Outputs: tips.csv, charts/*.png, results.json, console summary.
"""
import json
import os
import sys
import platform

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
CHARTS = os.path.join(BASE, "charts")
CSV_PATH = os.path.join(BASE, "tips.csv")
os.makedirs(CHARTS, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150,
                     "axes.titlesize": 12, "axes.labelsize": 10})


def load_tips() -> pd.DataFrame:
    """Load local CSV if present (offline), else seaborn, then cache CSV."""
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        print(f"Loaded local CSV: {CSV_PATH} shape={df.shape}")
    else:
        df = sns.load_dataset("tips")
        df.to_csv(CSV_PATH, index=False)
        print(f"Loaded via seaborn and cached to {CSV_PATH} shape={df.shape}")
    for col in ["sex", "smoker", "day", "time"]:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def save(fig, name):
    path = os.path.join(CHARTS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("chart:", path)
    return name


def main():
    print("=" * 72)
    print("WEEK 2 DATA LAB — environment")
    print("Python:", sys.version.split()[0], "| platform:", platform.platform())
    for mod in [pd, np, sns, matplotlib]:
        print(f"  {mod.__name__}: {mod.__version__}")
    import scipy
    print(f"  scipy: {scipy.__version__}")

    df = load_tips()
    results = {"dataset": "Tips via seaborn load_dataset('tips'); Bryant & Smith (1995)",
               "rows": int(len(df)), "columns": list(df.columns)}

    # ---------- 1. Inspection & cleaning ----------
    print("\n--- Inspection ---")
    print(df.head().to_string())
    print(df.dtypes.to_string())
    print("missing per column:\n", df.isna().sum().to_string())
    print("duplicated rows:", int(df.duplicated().sum()))
    clean = df.copy()
    clean = clean.drop_duplicates()
    # range / validity checks an analyst would run on POS data
    invalid = clean[(clean.total_bill <= 0) | (clean.tip < 0) | (clean["size"] < 1)]
    print("invalid-range rows:", len(invalid))
    clean["tip_pct"] = clean["tip"] / clean["total_bill"] * 100
    clean["bill_per_person"] = clean["total_bill"] / clean["size"]
    clean["tip_per_person"] = clean["tip"] / clean["size"]
    # string / category normalisation demo (idempotent on this dataset)
    for c in ["sex", "smoker", "day", "time"]:
        clean[c] = clean[c].astype(str).str.strip().str.title().astype("category")
    # day ordering for sensible plots/tables
    clean["day"] = pd.Categorical(clean["day"], categories=["Thur", "Fri", "Sat", "Sun"], ordered=True)
    results["clean_rows"] = int(len(clean))
    results["missing_total"] = int(df.isna().sum().sum())
    results["duplicates"] = int(df.duplicated().sum())
    results["invalid_range_rows"] = int(len(invalid))

    # ---------- 2. Descriptive analysis ----------
    desc = clean[["total_bill", "tip", "size", "tip_pct", "bill_per_person"]].describe()
    print("\n--- Describe ---\n", desc.round(3).to_string())
    results["describe"] = {c: {k: round(float(v), 4) for k, v in desc[c].items()} for c in desc.columns}
    results["means"] = {c: round(float(clean[c].mean()), 4) for c in ["total_bill", "tip", "tip_pct", "size"]}
    results["medians"] = {c: round(float(clean[c].median()), 4) for c in ["total_bill", "tip", "tip_pct"]}
    results["std"] = {c: round(float(clean[c].std()), 4) for c in ["total_bill", "tip", "tip_pct"]}
    results["skew"] = {c: round(float(clean[c].skew()), 4) for c in ["total_bill", "tip", "tip_pct"]}
    # IQR outliers (flag, do not silently delete)
    q1, q3 = clean["total_bill"].quantile([0.25, 0.75])
    iqr = q3 - q1
    out = clean[(clean.total_bill < q1 - 1.5 * iqr) | (clean.total_bill > q3 + 1.5 * iqr)]
    results["total_bill_iqr"] = {"q1": round(float(q1), 2), "q3": round(float(q3), 2),
                                 "iqr": round(float(iqr), 2), "outlier_rows": int(len(out)),
                                 "max_bill": round(float(clean.total_bill.max()), 2)}
    print("IQR outliers (total_bill):", len(out), "max bill:", clean.total_bill.max())

    # ---------- 3. pandas manipulation exercises ----------
    print("\n--- Filtering ---")
    dinner_big = clean[(clean.time == "Dinner") & (clean.total_bill > 30)]
    print(f"Dinner & bill>30: {len(dinner_big)} rows, mean tip {dinner_big.tip.mean():.2f}")
    results["dinner_bill_gt30"] = {"n": int(len(dinner_big)),
                                   "mean_tip": round(float(dinner_big.tip.mean()), 4),
                                   "mean_tip_pct": round(float(dinner_big.tip_pct.mean()), 4)}

    print("\n--- GroupBy: day ---")
    by_day = clean.groupby("day", observed=True).agg(
        n=("total_bill", "size"), mean_bill=("total_bill", "mean"),
        mean_tip=("tip", "mean"), mean_tip_pct=("tip_pct", "mean"),
        revenue=("total_bill", "sum")).round(3)
    print(by_day.to_string())
    results["by_day"] = {str(k): {c: round(float(v), 4) for c, v in row.items()}
                         for k, row in by_day.iterrows()}

    print("\n--- GroupBy: time / smoker / sex ---")
    for col in ["time", "smoker", "sex"]:
        g = clean.groupby(col, observed=True).agg(
            n=("tip", "size"), mean_bill=("total_bill", "mean"),
            mean_tip=("tip", "mean"), mean_tip_pct=("tip_pct", "mean")).round(3)
        print(g.to_string())
        results[f"by_{col}"] = {str(k): {c: round(float(v), 4) for c, v in row.items()}
                                for k, row in g.iterrows()}

    print("\n--- Pivot: mean tip_pct, day x time ---")
    pivot = clean.pivot_table(index="day", columns="time", values="tip_pct",
                              aggfunc="mean", observed=True).round(3)
    print(pivot.to_string())
    results["pivot_tip_pct_day_time"] = {
        str(i): {str(c): (None if pd.isna(pivot.loc[i, c]) else round(float(pivot.loc[i, c]), 4))
                  for c in pivot.columns} for i in pivot.index}
    counts_pivot = clean.pivot_table(index="day", columns="time", values="tip",
                                     aggfunc="count", observed=True, fill_value=0)
    print("counts pivot:\n", counts_pivot.to_string())
    results["pivot_counts_day_time"] = {str(i): {str(c): int(counts_pivot.loc[i, c])
                                                 for c in counts_pivot.columns} for i in counts_pivot.index}

    print("\n--- Apply / map: tip generosity band ---")
    def band(p):
        return "Low (<10%)" if p < 10 else ("Standard (10-20%)" if p <= 20 else "Generous (>20%)")
    clean["tip_band"] = clean["tip_pct"].apply(band)
    band_counts = clean["tip_band"].value_counts()
    print(band_counts.to_string())
    results["tip_band_counts"] = {str(k): int(v) for k, v in band_counts.items()}
    # map demo: weekend flag
    clean["is_weekend"] = clean["day"].astype(str).map(
        {"Thur": False, "Fri": False, "Sat": True, "Sun": True})
    wk = clean.groupby("is_weekend").agg(n=("tip", "size"), mean_bill=("total_bill", "mean"),
                                         mean_tip_pct=("tip_pct", "mean")).round(3)
    print(wk.to_string())
    results["by_weekend"] = {str(k): {c: round(float(v), 4) for c, v in row.items()}
                             for k, row in wk.iterrows()}

    print("\n--- Merge demo: join day-level benchmarks back to rows ---")
    bench = by_day[["mean_bill", "mean_tip_pct"]].rename(
        columns={"mean_bill": "day_mean_bill", "mean_tip_pct": "day_mean_tip_pct"}).reset_index()
    merged = clean.merge(bench, on="day", how="left", validate="many_to_one")
    merged["bill_vs_day_mean"] = merged["total_bill"] - merged["day_mean_bill"]
    print(merged[["day", "total_bill", "day_mean_bill", "bill_vs_day_mean"]].head().to_string())
    print("merged shape:", merged.shape, "| unmatched:", int(merged.day_mean_bill.isna().sum()))
    results["merge"] = {"rows": int(len(merged)), "unmatched": int(merged.day_mean_bill.isna().sum())}

    print("\n--- Datetime demo (synthetic service dates anchored to day labels) ---")
    # Tips has no calendar date; this exercise shows the datetime toolkit on a
    # clearly-labelled synthetic column so the skill transfers to real POS logs.
    anchor = {"Thur": "2026-12-03", "Fri": "2026-12-04", "Sat": "2026-12-05", "Sun": "2026-12-06"}
    demo = clean.copy()
    demo["service_date"] = pd.to_datetime(demo["day"].astype(str).map(anchor))
    demo["weekday_name"] = demo["service_date"].dt.day_name()
    demo["is_weekend_dt"] = demo["service_date"].dt.weekday >= 5
    print(demo[["day", "service_date", "weekday_name"]].drop_duplicates().to_string())
    results["datetime_demo"] = "synthetic anchor dates 2026-12-03..06 mapped from day labels; not in source data"

    print("\n--- Sorting / nlargest ---")
    top = clean.nlargest(5, "total_bill")[["total_bill", "tip", "tip_pct", "day", "time", "size"]]
    print(top.round(2).to_string())
    results["top5_bills"] = top.round(3).astype(str).to_dict("records")

    # ---------- 4. NumPy exercises ----------
    print("\n--- NumPy ---")
    bills = clean["total_bill"].to_numpy(dtype=float)
    tips = clean["tip"].to_numpy(dtype=float)
    print(f"mean bill {bills.mean():.4f} median {np.median(bills):.4f} std(pop) {bills.std():.4f} "
          f"std(sample, ddof=1) {bills.std(ddof=1):.4f}")
    print("percentiles bill [10,25,50,75,90]:", np.percentile(bills, [10, 25, 50, 75, 90]).round(2))
    mask = bills > 30
    print(f"boolean mask bill>30: {mask.sum()} rows ({mask.mean()*100:.1f}%), mean tip {tips[mask].mean():.3f} "
          f"vs rest {tips[~mask].mean():.3f}")
    # vectorised tip_pct recomputation + broadcasting demo
    tip_pct_np = tips / bills * 100
    print("max |pandas tip_pct - numpy tip_pct| =", float(np.abs(clean.tip_pct.to_numpy() - tip_pct_np).max()))
    # standardisation (z-scores) and a small matrix exercise
    z = (bills - bills.mean()) / bills.std(ddof=1)
    print(f"z-scores: mean {z.mean():.2e}, std {z.std(ddof=1):.4f}, max {z.max():.3f}")
    X = np.column_stack([bills, tips, clean["size"].to_numpy(dtype=float)])
    print("design matrix X shape:", X.shape)
    print("correlation matrix (bill, tip, size):\n", np.corrcoef(X, rowvar=False).round(4))
    # least squares tip ~ bill via numpy (matches scipy linregress slope)
    A = np.column_stack([np.ones_like(bills), bills])
    coef, *_ = np.linalg.lstsq(A, tips, rcond=None)
    print(f"numpy lstsq tip = {coef[0]:.4f} + {coef[1]:.4f} * bill")
    rng = np.random.default_rng(42)
    boot = [rng.choice(tips, size=len(tips), replace=True).mean() for _ in range(2000)]
    ci = np.percentile(boot, [2.5, 97.5])
    print(f"bootstrap 95% CI for mean tip: [{ci[0]:.3f}, {ci[1]:.3f}] (seed 42, 2000 resamples)")
    results["numpy"] = {
        "bill_percentiles_10_25_50_75_90": [round(float(x), 4) for x in np.percentile(bills, [10, 25, 50, 75, 90])],
        "bill_gt30_n": int(mask.sum()), "bill_gt30_pct": round(float(mask.mean() * 100), 2),
        "mean_tip_bill_gt30": round(float(tips[mask].mean()), 4),
        "mean_tip_bill_le30": round(float(tips[~mask].mean()), 4),
        "z_max_bill": round(float(z.max()), 4),
        "corr_matrix_bill_tip_size": np.corrcoef(X, rowvar=False).round(4).tolist(),
        "lstsq_intercept": round(float(coef[0]), 4), "lstsq_slope": round(float(coef[1]), 4),
        "bootstrap_mean_tip_ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
    }

    # ---------- 5. Statistics ----------
    print("\n--- Statistics ---")
    r, p_r = stats.pearsonr(clean.total_bill, clean.tip)
    rho, p_rho = stats.spearmanr(clean.total_bill, clean.tip)
    lr = stats.linregress(clean.total_bill, clean.tip)
    print(f"Pearson r(bill,tip)={r:.4f} p={p_r:.3e}; Spearman rho={rho:.4f} p={p_rho:.3e}")
    print(f"OLS tip = {lr.intercept:.4f} + {lr.slope:.4f}*bill, R^2={lr.rvalue**2:.4f}, p={lr.pvalue:.3e}")
    results["correlation"] = {"pearson_r": round(float(r), 4), "pearson_p": float(p_r),
                              "spearman_rho": round(float(rho), 4), "spearman_p": float(p_rho)}
    results["regression_tip_on_bill"] = {
        "intercept": round(float(lr.intercept), 4), "slope": round(float(lr.slope), 4),
        "r_squared": round(float(lr.rvalue ** 2), 4), "p_value": float(lr.pvalue),
        "slope_stderr": round(float(lr.stderr), 4)}
    # tip_pct vs bill (does generosity fall as bills rise?)
    r2, p2 = stats.pearsonr(clean.total_bill, clean.tip_pct)
    print(f"Pearson r(bill, tip_pct)={r2:.4f} p={p2:.3e}")
    results["correlation_bill_tip_pct"] = {"pearson_r": round(float(r2), 4), "p": float(p2)}

    def welch(a, b, label):
        t, p = stats.ttest_ind(a, b, equal_var=False)
        # Cohen's d with pooled SD
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        d = (a.mean() - b.mean()) / sp
        print(f"{label}: n=({len(a)},{len(b)}) means=({a.mean():.4f},{b.mean():.4f}) "
              f"Welch t={t:.4f} p={p:.4f} Cohen d={d:.4f}")
        return {"n_a": int(len(a)), "n_b": int(len(b)), "mean_a": round(float(a.mean()), 4),
                "mean_b": round(float(b.mean()), 4), "t": round(float(t), 4),
                "p": round(float(p), 6), "cohens_d": round(float(d), 4)}

    results["ttest_tip_smoker_yes_vs_no"] = welch(
        clean.loc[clean.smoker == "Yes", "tip"], clean.loc[clean.smoker == "No", "tip"],
        "tip: smoker Yes vs No")
    results["ttest_tip_pct_smoker_yes_vs_no"] = welch(
        clean.loc[clean.smoker == "Yes", "tip_pct"], clean.loc[clean.smoker == "No", "tip_pct"],
        "tip_pct: smoker Yes vs No")
    results["ttest_tip_dinner_vs_lunch"] = welch(
        clean.loc[clean.time == "Dinner", "tip"], clean.loc[clean.time == "Lunch", "tip"],
        "tip: Dinner vs Lunch")
    results["ttest_tip_pct_dinner_vs_lunch"] = welch(
        clean.loc[clean.time == "Dinner", "tip_pct"], clean.loc[clean.time == "Lunch", "tip_pct"],
        "tip_pct: Dinner vs Lunch")
    # normality check (Shapiro on tip_pct) + non-parametric companion
    w, p_w = stats.shapiro(clean.tip_pct)
    u, p_u = stats.mannwhitneyu(clean.loc[clean.smoker == "Yes", "tip_pct"],
                                clean.loc[clean.smoker == "No", "tip_pct"], alternative="two-sided")
    print(f"Shapiro-Wilk tip_pct W={w:.4f} p={p_w:.3e}; Mann-Whitney smoker tip_pct U={u:.1f} p={p_u:.4f}")
    results["shapiro_tip_pct"] = {"W": round(float(w), 4), "p": float(p_w)}
    results["mannwhitney_tip_pct_smoker"] = {"U": float(u), "p": round(float(p_u), 6)}

    # ---------- 6. Visualisation gallery ----------
    charts = []
    # 1 histogram total_bill
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(clean, x="total_bill", bins=24, kde=True, ax=ax, color="#2c7fb8")
    ax.axvline(clean.total_bill.mean(), color="#d7301f", ls="--", label=f"Mean ${clean.total_bill.mean():.2f}")
    ax.axvline(clean.total_bill.median(), color="#1a9850", ls=":", label=f"Median ${clean.total_bill.median():.2f}")
    ax.set_title("Distribution of total bill (n=243 cleaned)"); ax.set_xlabel("Total bill ($)"); ax.legend()
    charts.append(save(fig, "01_hist_total_bill.png"))
    # 2 histogram tip_pct
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(clean, x="tip_pct", bins=24, kde=True, ax=ax, color="#756bb1")
    ax.axvline(15, color="#d7301f", ls="--", label="15% reference")
    ax.axvline(clean.tip_pct.mean(), color="#1a9850", ls=":", label=f"Mean {clean.tip_pct.mean():.1f}%")
    ax.set_title("Distribution of tip percentage"); ax.set_xlabel("Tip (% of bill)"); ax.legend()
    charts.append(save(fig, "02_hist_tip_pct.png"))
    # 3 bar mean tip_pct by day with counts annotated
    fig, ax = plt.subplots(figsize=(8, 4.8))
    order = ["Thur", "Fri", "Sat", "Sun"]
    sns.barplot(data=clean, x="day", y="tip_pct", order=order, errorbar=("ci", 95), ax=ax, color="#41b6c4")
    for i, d in enumerate(order):
        n = int((clean.day.astype(str) == d).sum())
        ax.text(i, ax.patches[i].get_height() + 0.4, f"n={n}", ha="center", fontsize=9)
    ax.set_title("Mean tip % by day (95% CI)"); ax.set_ylabel("Mean tip (%)"); ax.set_xlabel("Day")
    charts.append(save(fig, "03_bar_tip_pct_by_day.png"))
    # 4 box tip by time/smoker
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=clean, x="time", y="tip", hue="smoker", ax=ax)
    ax.set_title("Tip ($) by time of day and smoker status"); ax.set_ylabel("Tip ($)")
    charts.append(save(fig, "04_box_tip_time_smoker.png"))
    # 5 violin tip_pct by day
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.violinplot(data=clean, x="day", y="tip_pct", order=order, inner="quartile", ax=ax, color="#a6dba0")
    ax.set_title("Tip % distribution by day (violin + quartiles)"); ax.set_ylabel("Tip (%)")
    charts.append(save(fig, "05_violin_tip_pct_day.png"))
    # 6 scatter bill vs tip + regression, hue time
    fig, ax = plt.subplots(figsize=(8, 5.2))
    sns.scatterplot(data=clean, x="total_bill", y="tip", hue="time", alpha=0.75, ax=ax)
    xs = np.linspace(clean.total_bill.min(), clean.total_bill.max(), 100)
    ax.plot(xs, lr.intercept + lr.slope * xs, color="#d7301f", lw=2,
            label=f"OLS: tip = {lr.intercept:.2f} + {lr.slope:.3f}·bill (R²={lr.rvalue**2:.2f})")
    ax.set_title("Tip vs total bill with OLS regression line")
    ax.set_xlabel("Total bill ($)"); ax.set_ylabel("Tip ($)"); ax.legend(fontsize=9)
    charts.append(save(fig, "06_scatter_bill_tip_regression.png"))
    # 7 line: mean bill & tip by party size
    by_size = clean.groupby("size").agg(mean_bill=("total_bill", "mean"),
                                        mean_tip=("tip", "mean"), n=("tip", "size")).reset_index()
    print("\nby size:\n", by_size.round(3).to_string())
    results["by_size"] = {str(int(r["size"])): {"n": int(r["n"]), "mean_bill": round(float(r["mean_bill"]), 4),
                                                "mean_tip": round(float(r["mean_tip"]), 4)}
                          for _, r in by_size.iterrows()}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(by_size["size"], by_size["mean_bill"], marker="o", label="Mean bill ($)")
    ax.plot(by_size["size"], by_size["mean_tip"], marker="s", label="Mean tip ($)")
    for _, r in by_size.iterrows():
        ax.annotate(f"n={int(r['n'])}", (r["size"], r["mean_bill"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.set_title("Mean bill and tip by party size"); ax.set_xlabel("Party size"); ax.set_ylabel("$"); ax.legend()
    charts.append(save(fig, "07_line_by_party_size.png"))
    # 8 heatmap pivot tip_pct day x time
    fig, ax = plt.subplots(figsize=(7, 4.6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": "Mean tip (%)"})
    ax.set_title("Mean tip % — day × time (blank = no service in sample)")
    charts.append(save(fig, "08_heatmap_tip_pct_day_time.png"))
    # 9 correlation heatmap numeric
    corr = clean[["total_bill", "tip", "size", "tip_pct", "bill_per_person"]].corr()
    print("\ncorr:\n", corr.round(3).to_string())
    results["corr_matrix"] = {c: {r: round(float(corr.loc[r, c]), 4) for r in corr.index} for c in corr.columns}
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation matrix (numeric variables)")
    charts.append(save(fig, "09_heatmap_correlation.png"))
    # 10 pairplot-style (seaborn pairplot, hue=time)
    g = sns.pairplot(clean[["total_bill", "tip", "size", "tip_pct", "time"]],
                     hue="time", diag_kind="kde", plot_kws={"alpha": 0.6, "s": 28}, height=2.2)
    g.figure.suptitle("Pairplot: numeric variables by time of day", y=1.02)
    charts.append(save(g.figure, "10_pairplot.png"))
    # 11 bar revenue share by day
    fig, ax = plt.subplots(figsize=(8, 4.8))
    rev = by_day.reset_index()
    sns.barplot(data=rev, x="day", y="revenue", order=order, ax=ax, color="#fe9929")
    for i, d in enumerate(order):
        v = float(rev.loc[rev.day.astype(str) == d, "revenue"].iloc[0])
        ax.text(i, v + 40, f"${v:,.0f}", ha="center", fontsize=9)
    ax.set_title("Total billed revenue by day (sample)"); ax.set_ylabel("Revenue ($)")
    charts.append(save(fig, "11_bar_revenue_by_day.png"))
    # 12 count plot day x time
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.countplot(data=clean, x="day", hue="time", order=order, ax=ax)
    ax.set_title("Number of bills by day and time"); ax.set_ylabel("Bills")
    charts.append(save(fig, "12_count_day_time.png"))

    results["charts"] = charts
    results["environment"] = {"python": sys.version.split()[0], "pandas": pd.__version__,
                              "numpy": np.__version__, "seaborn": sns.__version__,
                              "matplotlib": matplotlib.__version__}
    with open(os.path.join(BASE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nWrote results.json with", len(charts), "charts.")
    print(json.dumps({k: results[k] for k in ["means", "correlation", "regression_tip_on_bill"]}, indent=2))
    return results


if __name__ == "__main__":
    main()
