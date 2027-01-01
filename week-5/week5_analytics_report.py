"""
Week 5 - Analytics Report & Insights Documentation
YuvaIntern Data Analyst Internship (Hyderabad) - Abhimanyu Mhatre

Jewellery retailer pricing analytics on the Diamonds dataset
(seaborn load_dataset('diamonds'), originally from ggplot2; 53,940 rows).

KPIs in results.json are computed on the FULL dataset when seaborn data is
available. A 5,000-row sample (seed 42) is saved to data/ for the repository.
If the full dataset cannot be downloaded, the script falls back to the local
sample CSV and records that scope explicitly in results.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

BASE = Path(__file__).resolve().parent
CHARTS = BASE / "charts"
DATA = BASE / "data"
CHARTS.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
                     "axes.titlesize": 12, "axes.titleweight": "bold"})
PALETTE = "viridis"
NAVY, TEAL, GOLD, CORAL = "#12355B", "#0E7C7B", "#C9A227", "#D95D39"


def load_data():
    """Prefer full seaborn dataset; fall back to saved sample."""
    try:
        df = sns.load_dataset("diamonds")
        scope = "full"
    except Exception as exc:  # offline fallback
        print(f"Seaborn download failed ({exc}); using local sample")
        df = pd.read_csv(DATA / "diamonds_sample_5000.csv")
        scope = "sample"
    return df, scope


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / name, bbox_inches="tight")
    plt.close(fig)
    print("chart:", name)


def group_table(df, col):
    g = df.groupby(col, observed=True).agg(
        count=("price", "size"), avg_price=("price", "mean"),
        median_price=("price", "median"), avg_carat=("carat", "mean"),
        avg_price_per_carat=("price_per_carat", "mean"),
        revenue_proxy=("price", "sum")).reset_index()
    g["share_pct"] = 100 * g["count"] / len(df)
    g["revenue_share_pct"] = 100 * g["revenue_proxy"] / df["price"].sum()
    return g


def main():
    df, scope = load_data()
    print(f"Loaded {len(df):,} rows ({scope} scope)")
    original_columns = int(df.shape[1])
    df = df.copy()
    df["price_per_carat"] = df["price"] / df["carat"]
    df["log_price"] = np.log(df["price"])
    df["log_carat"] = np.log(df["carat"])
    df["volume_proxy"] = df["x"] * df["y"] * df["z"]

    # --- save repository sample (seed 42) ---
    sample = df.drop(columns=["log_price", "log_carat", "volume_proxy"]).sample(
        n=min(5000, len(df)), random_state=42).sort_index()
    sample.to_csv(DATA / "diamonds_sample_5000.csv", index=False)
    print("sample saved:", len(sample))

    # --- data quality ---
    quality = {
        "rows": int(len(df)), "columns": original_columns,
        "missing_total": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "zero_dimension_rows": int(((df[["x", "y", "z"]] == 0).any(axis=1)).sum()),
        "price_min": float(df.price.min()), "price_max": float(df.price.max()),
        "carat_min": float(df.carat.min()), "carat_max": float(df.carat.max()),
    }

    # --- headline KPIs (full dataset when available) ---
    premium = df[df.price >= 10000]
    large = df[df.carat >= 1.0]
    kpis = {
        "scope": scope, "n": int(len(df)),
        "avg_price_usd": round(float(df.price.mean()), 2),
        "median_price_usd": float(df.price.median()),
        "price_std_usd": round(float(df.price.std()), 2),
        "price_p25_usd": float(df.price.quantile(.25)),
        "price_p75_usd": float(df.price.quantile(.75)),
        "price_p90_usd": float(df.price.quantile(.90)),
        "avg_carat": round(float(df.carat.mean()), 4),
        "median_carat": float(df.carat.median()),
        "avg_price_per_carat_usd": round(float(df.price_per_carat.mean()), 2),
        "median_price_per_carat_usd": round(float(df.price_per_carat.median()), 2),
        "revenue_proxy_usd": int(df.price.sum()),
        "premium_ge_10000_count": int(len(premium)),
        "premium_ge_10000_share_pct": round(100 * len(premium) / len(df), 2),
        "premium_revenue_share_pct": round(100 * premium.price.sum() / df.price.sum(), 2),
        "carat_ge_1_count": int(len(large)),
        "carat_ge_1_share_pct": round(100 * len(large) / len(df), 2),
        "carat_ge_1_avg_price_usd": round(float(large.price.mean()), 2),
        "corr_carat_price": round(float(df.carat.corr(df.price)), 4),
        "corr_logcarat_logprice": round(float(df.log_carat.corr(df.log_price)), 4),
    }

    cut_t, color_t, clarity_t = (group_table(df, c) for c in ["cut", "color", "clarity"])
    for name, t in [("cut", cut_t), ("color", color_t), ("clarity", clarity_t)]:
        t.to_csv(DATA / f"kpi_by_{name}.csv", index=False)

    # price bands
    bins = [0, 1000, 2500, 5000, 10000, 15000, np.inf]
    labels = ["<$1k", "$1-2.5k", "$2.5-5k", "$5-10k", "$10-15k", ">$15k"]
    df["price_band"] = pd.cut(df.price, bins=bins, labels=labels)
    band_t = group_table(df, "price_band")
    band_t.to_csv(DATA / "kpi_by_price_band.csv", index=False)

    # carat bins
    df["carat_bin"] = pd.cut(df.carat, [0, .3, .5, .7, 1, 1.5, 2, 10],
                             labels=["<0.3", "0.3-0.5", "0.5-0.7", "0.7-1.0", "1.0-1.5", "1.5-2.0", ">2.0"])
    carat_t = group_table(df, "carat_bin")
    carat_t.to_csv(DATA / "kpi_by_carat_bin.csv", index=False)

    # --- regression: log(price) ---
    features_num = ["log_carat", "depth", "table", "x", "y", "z"]
    features_cat = ["cut", "color", "clarity"]
    X, y = df[features_num + features_cat], df["log_price"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer([("num", "passthrough", features_num),
                             ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), features_cat)])
    model = Pipeline([("pre", pre), ("reg", Ridge(alpha=1.0))])
    model.fit(Xtr, ytr)
    pred_log = model.predict(Xte)
    pred = np.exp(pred_log); actual = np.exp(yte)
    metrics = {
        "model": "Ridge(alpha=1.0) on log(price); numeric log_carat/depth/table/x/y/z + one-hot cut/color/clarity",
        "train_n": int(len(Xtr)), "test_n": int(len(Xte)),
        "r2_log_price": round(float(r2_score(yte, pred_log)), 4),
        "mae_usd": round(float(mean_absolute_error(actual, pred)), 2),
        "rmse_usd": round(float(np.sqrt(mean_squared_error(actual, pred))), 2),
        "mape_pct": round(float(100 * np.mean(np.abs(actual - pred) / actual)), 2),
        "median_abs_pct_error": round(float(100 * np.median(np.abs(actual - pred) / actual)), 2),
    }
    # carat-only baseline
    base_model = LinearRegression().fit(Xtr[["log_carat"]], ytr)
    bp = base_model.predict(Xte[["log_carat"]])
    metrics["baseline_logcarat_only_r2"] = round(float(r2_score(yte, bp)), 4)
    metrics["baseline_mape_pct"] = round(float(100 * np.mean(np.abs(actual - np.exp(bp)) / actual)), 2)

    # coefficients
    ohe = model.named_steps["pre"].named_transformers_["cat"]
    names = features_num + list(ohe.get_feature_names_out(features_cat))
    coefs = pd.Series(model.named_steps["reg"].coef_, index=names).sort_values()
    coefs.to_csv(DATA / "regression_coefficients.csv", header=["coef_log_price"])

    # ================= CHARTS =================
    # 1 price distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df.price, bins=60, color=NAVY, alpha=.85)
    ax.axvline(df.price.median(), color=CORAL, lw=2, label=f"Median ${df.price.median():,.0f}")
    ax.axvline(df.price.mean(), color=GOLD, lw=2, label=f"Mean ${df.price.mean():,.0f}")
    ax.set(title="Figure 1. Diamond price distribution (full dataset, n=53,940)",
           xlabel="Price (USD)", ylabel="Count"); ax.legend(); save(fig, "01_price_distribution.png")

    # 2 carat vs price
    s = df.sample(4000, random_state=42)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=s, x="carat", y="price", hue="cut", alpha=.45, s=18, ax=ax, palette=PALETTE)
    ax.set(title="Figure 2. Carat weight vs price by cut (4,000-row sample for legibility)",
           xlabel="Carat", ylabel="Price (USD)"); save(fig, "02_carat_vs_price.png")

    # 3-5 group avg price
    for i, (t, col, title) in enumerate([(cut_t, "cut", "cut"), (color_t, "color", "colour"),
                                        (clarity_t, "clarity", "clarity")], start=3):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=t, x=col, y="avg_price", hue=col, legend=False, palette=PALETTE, ax=ax)
        for p, v in zip(ax.patches, t.avg_price):
            ax.annotate(f"${v:,.0f}", (p.get_x() + p.get_width()/2, v), ha="center", va="bottom", fontsize=8)
        ax.set(title=f"Figure {i}. Average price by {title} (full dataset)",
               xlabel=title.title(), ylabel="Average price (USD)")
        save(fig, f"0{i}_avg_price_by_{col}.png")

    # 6 mix share
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].pie(cut_t.share_pct, labels=cut_t.cut, autopct="%1.1f%%", colors=sns.color_palette(PALETTE, len(cut_t)))
    axes[0].set_title("Mix by cut")
    sns.barplot(data=clarity_t, x="clarity", y="share_pct", hue="clarity", legend=False, palette=PALETTE, ax=axes[1])
    axes[1].set(title="Mix by clarity", xlabel="Clarity", ylabel="Share of stones (%)")
    fig.suptitle("Figure 6. Assortment mix by cut and clarity (full dataset)", fontweight="bold")
    save(fig, "06_assortment_mix.png")

    # 7 price per carat by carat bin
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(carat_t.carat_bin.astype(str), carat_t.avg_price_per_carat, marker="o", color=TEAL, lw=2.5)
    ax2 = ax.twinx(); ax2.bar(carat_t.carat_bin.astype(str), carat_t.avg_price, alpha=.25, color=GOLD)
    ax.set(title="Figure 7. Price per carat rises with size (full dataset)",
           xlabel="Carat band", ylabel="Avg price per carat (USD)")
    ax2.set_ylabel("Avg price (USD, bars)"); save(fig, "07_price_per_carat_by_size.png")

    # 8 boxplot log price by cut
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x="cut", y="price", hue="cut", legend=False, palette=PALETTE, ax=ax, showfliers=False)
    ax.set_yscale("log"); ax.set(title="Figure 8. Price spread by cut, log scale (full dataset)",
                                 xlabel="Cut", ylabel="Price (USD, log scale)")
    save(fig, "08_price_box_by_cut.png")

    # 9 heatmap clarity x color avg price
    pivot = df.pivot_table(index="clarity", columns="color", values="price", aggfunc="mean", observed=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax)
    ax.set(title="Figure 9. Average price heatmap: clarity x colour (USD, full dataset)")
    save(fig, "09_heatmap_clarity_color.png")

    # 10 correlation
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(df[["carat", "depth", "table", "price", "x", "y", "z", "price_per_carat"]].corr(),
                annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Figure 10. Numeric correlations (full dataset)"); save(fig, "10_correlations.png")

    # 11 regression diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].scatter(actual, pred, s=6, alpha=.3, color=NAVY)
    lim = [0, 20000]; axes[0].plot(lim, lim, color=CORAL, lw=2)
    axes[0].set(title=f"Actual vs predicted (R2 log = {metrics['r2_log_price']:.3f})",
                xlabel="Actual price (USD)", ylabel="Predicted price (USD)", xlim=lim, ylim=lim)
    resid = yte.values - pred_log
    axes[1].hist(resid, bins=50, color=TEAL, alpha=.85)
    axes[1].axvline(0, color=CORAL, lw=2)
    axes[1].set(title="Residuals on log(price)", xlabel="Residual", ylabel="Count")
    fig.suptitle("Figure 11. Log-price regression diagnostics (20% hold-out)", fontweight="bold")
    save(fig, "11_regression_diagnostics.png")

    # 12 coefficients
    top = pd.concat([coefs.head(8), coefs.tail(8)])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = [CORAL if v < 0 else TEAL for v in top.values]
    ax.barh(top.index, top.values, color=colors)
    ax.axvline(0, color="black", lw=1)
    ax.set(title="Figure 12. Largest log-price coefficients (vs reference categories)",
           xlabel="Coefficient on log(price)")
    save(fig, "12_coefficients.png")

    # 13 revenue concentration by price band
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(band_t))
    ax.bar(x - .2, band_t.share_pct, .4, label="Share of stones", color=NAVY)
    ax.bar(x + .2, band_t.revenue_share_pct, .4, label="Share of revenue proxy", color=GOLD)
    ax.set_xticks(x, band_t.price_band.astype(str))
    ax.set(title="Figure 13. Revenue concentration by price band (full dataset)",
           xlabel="Price band", ylabel="Share (%)"); ax.legend()
    save(fig, "13_revenue_concentration.png")

    # 14 dashboard mock (KPI dashboard page figure)
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(3, 4, height_ratios=[.55, 1, 1], hspace=.55, wspace=.35)
    fig.suptitle("Jewellery Pricing Analytics Dashboard  |  Diamonds (full dataset, n=53,940)  |  Week 5 mock",
                 fontsize=15, fontweight="bold", color=NAVY)
    cards = [(f"${kpis['avg_price_usd']:,.0f}", "Avg price"), (f"${kpis['median_price_usd']:,.0f}", "Median price"),
             (f"${kpis['median_price_per_carat_usd']:,.0f}", "Median $/carat"),
             (f"{kpis['premium_revenue_share_pct']:.1f}%", "Revenue from $10k+ stones")]
    for j, (val, lab) in enumerate(cards):
        ax = fig.add_subplot(gs[0, j]); ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=NAVY if j % 2 == 0 else TEAL, edgecolor="none"))
        ax.text(.5, .62, val, ha="center", va="center", color="white", fontsize=17, fontweight="bold")
        ax.text(.5, .28, lab, ha="center", va="center", color="white", fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax = fig.add_subplot(gs[1, :2]); ax.hist(df.price, bins=45, color=NAVY, alpha=.85)
    ax.set(title="Price distribution", xlabel="USD", ylabel="Count")
    ax = fig.add_subplot(gs[1, 2:]); sns.barplot(data=cut_t, x="cut", y="avg_price", hue="cut",
                                                 legend=False, palette=PALETTE, ax=ax)
    ax.set(title="Avg price by cut", xlabel="", ylabel="USD")
    ax = fig.add_subplot(gs[2, :2])
    ax.plot(carat_t.carat_bin.astype(str), carat_t.avg_price_per_carat, marker="o", color=TEAL, lw=2.5)
    ax.set(title="Avg $/carat by size band", xlabel="Carat band", ylabel="USD/carat")
    ax = fig.add_subplot(gs[2, 2:])
    ax.bar(band_t.price_band.astype(str), band_t.revenue_share_pct, color=GOLD)
    ax.set(title="Revenue-proxy share by price band", xlabel="", ylabel="%")
    fig.savefig(CHARTS / "14_kpi_dashboard_mock.png", bbox_inches="tight"); plt.close(fig)
    print("chart: 14_kpi_dashboard_mock.png")

    # 15 impact / effort matrix
    recs = [("Price guidance\nby segment", 9, 4), ("Premium assortment\nfocus", 8, 5),
            ("Cut education\nin store", 6, 3), ("Dashboard &\nweekly KPI review", 8, 3),
            ("Transparent\n$/carat labelling", 7, 4), ("Slow-mix\nrange review", 6, 6),
            ("Dynamic promo\ntesting", 7, 8), ("Synthetic vs mined\nrange clarity", 5, 5)]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for label, impact, effort in recs:
        ax.scatter(effort, impact, s=170, color=TEAL, edgecolor=NAVY)
        ax.annotate(label, (effort, impact), fontsize=8, ha="center", va="bottom", xytext=(0, 8),
                    textcoords="offset points")
    ax.axhline(6.5, color=CORAL, ls="--"); ax.axvline(5.5, color=CORAL, ls="--")
    ax.set(xlim=(0, 10), ylim=(3, 10.5), xlabel="Implementation effort (1=low, 10=high)",
           ylabel="Expected business impact (1=low, 10=high)",
           title="Figure 15. Recommendation impact-effort matrix (author judgement, evidence-linked)")
    ax.grid(alpha=.25); save(fig, "15_impact_effort_matrix.png")

    results = {"dataset": "seaborn diamonds (ggplot2 provenance)", "quality": quality,
               "kpis": kpis, "regression": metrics,
               "by_cut": cut_t.round(2).to_dict("records"),
               "by_color": color_t.round(2).to_dict("records"),
               "by_clarity": clarity_t.round(2).to_dict("records"),
               "by_price_band": band_t.round(2).to_dict("records"),
               "by_carat_bin": carat_t.round(2).to_dict("records"),
               "top_coefficients": {k: round(float(v), 4) for k, v in coefs.tail(8).items()},
               "bottom_coefficients": {k: round(float(v), 4) for k, v in coefs.head(8).items()}}
    (BASE / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps({"kpis": kpis, "regression": metrics, "quality": quality}, indent=2))


if __name__ == "__main__":
    main()
