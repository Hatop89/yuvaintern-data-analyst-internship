"""
YuvaIntern Week 4 - Data Science Tool Mastery Project (expanded)
Author: Abhimanyu Mhatre | Data Analyst Internship in Hyderabad (YuvaIntern)

Evolved from the original analysis.py. Demonstrates, hands-on:
  Python, pandas, NumPy, matplotlib, seaborn, SQL (sqlite3, 8 queries incl.
  CTEs, window functions, CASE segmentation and a JOIN), Excel workbook
  creation with openpyxl (formatted sheets + pivot-style tables), simple
  forecasting (moving average + linear trend), correlation, Pareto,
  discount, cohort-style monthly and segmentation analysis.

IMPORTANT: SYNTHETIC PRACTICE DATA. The dataset is generated deterministically
with a fixed random seed (42) for learning/portfolio purposes. It is NOT real
company data, and no finding here describes a real business.

Run:  python week4_tool_mastery.py
Outputs (next to this file): data/*.csv, charts/*.png, results.json,
retail_sales_workbook.xlsx
"""
import json, sqlite3
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE = Path(__file__).resolve().parent
CHARTS, DATA = BASE / "charts", BASE / "data"
SEED, N_ORDERS = 42, 1200
COLORS = ["#2563eb", "#16a34a", "#f59e0b", "#9333ea", "#dc2626", "#64748b"]

# ---------------------------------------------------------------- generation
def generate_practice_data(n=N_ORDERS, seed=SEED):
    """Deterministic synthetic retail orders (identical to original Week 4)."""
    rng = np.random.default_rng(seed)
    categories = {
        "Electronics": (["Headphones", "Smartwatch", "Laptop Stand", "Bluetooth Speaker"], 2500, 9000),
        "Fashion": (["T-Shirt", "Sneakers", "Jacket", "Backpack"], 600, 3500),
        "Home & Kitchen": (["Mixer Grinder", "Air Fryer", "Dinner Set", "Table Lamp"], 900, 6000),
        "Sports": (["Yoga Mat", "Dumbbell Set", "Cricket Bat", "Cycling Helmet"], 500, 4000),
        "Books": (["Data Science Book", "Novel", "Exam Guide", "Comic Collection"], 250, 1200),
    }
    start = pd.Timestamp("2026-01-01")
    dates = start + pd.to_timedelta(rng.integers(0, 365, size=n), unit="D")
    cat_names = list(categories)
    chosen = rng.choice(cat_names, size=n, p=[0.28, 0.24, 0.20, 0.16, 0.12])
    products, prices = [], []
    for cat in chosen:
        items, low, high = categories[cat]
        products.append(rng.choice(items)); prices.append(round(float(rng.uniform(low, high)), 2))
    # NOTE: draw order preserved exactly from original analysis.py so seed-42
    # numbers reproduce (1,195 orders, INR 10,831,075.41).
    quantity = rng.integers(1, 6, size=n)
    discount_pct = rng.choice([0,5,10,15,20], size=n, p=[0.35,0.25,0.20,0.12,0.08])
    df = pd.DataFrame({
        "order_id": [f"ORD{10001+i}" for i in range(n)], "order_date": dates,
        "region": rng.choice(["North","South","East","West","Central"], size=n, p=[0.26,0.28,0.16,0.20,0.10]),
        "category": chosen, "product": products,
        "channel": rng.choice(["Online","Store"], size=n, p=[0.62,0.38]),
        "payment_method": rng.choice(["UPI","Card","Cash","Net Banking"], size=n, p=[0.48,0.30,0.12,0.10]),
        "quantity": quantity, "unit_price_inr": prices, "discount_pct": discount_pct,
    })
    df["revenue_inr"] = (df.quantity * df.unit_price_inr * (1 - df.discount_pct/100)).round(2)
    # deliberate quality issues: 12 missing regions, 5 zero-quantity, 8 duplicates
    df.loc[rng.choice(df.index, 12, replace=False), "region"] = np.nan
    df.loc[rng.choice(df.index, 5, replace=False), "quantity"] = 0
    return pd.concat([df, df.sample(8, random_state=seed)], ignore_index=True)

def clean_data(df):
    rep = {"rows_before": int(len(df))}
    df = df.drop_duplicates(subset="order_id").copy()
    rep["duplicates_removed"] = rep["rows_before"] - len(df)
    rep["missing_region_filled"] = int(df.region.isna().sum())
    df["region"] = df.region.fillna("Unknown")
    bad = df.quantity <= 0
    rep["invalid_quantity_removed"] = int(bad.sum()); df = df[~bad].copy()
    df["order_date"] = pd.to_datetime(df.order_date)
    df["month"] = df.order_date.dt.to_period("M").astype(str)
    df["gross_inr"] = (df.quantity * df.unit_price_inr).round(2)
    df["discount_value_inr"] = (df.gross_inr - df.revenue_inr).round(2)
    df = df.sort_values("order_date").reset_index(drop=True)
    rep["rows_after"] = int(len(df)); return df, rep

# ---------------------------------------------------------------- KPIs
def compute_kpis(df):
    monthly = df.groupby("month").revenue_inr.sum()
    cat = df.groupby("category").revenue_inr.sum().sort_values(ascending=False)
    reg = df.groupby("region").revenue_inr.sum().sort_values(ascending=False)
    chan = df.groupby("channel").revenue_inr.sum(); pay = df.groupby("payment_method").revenue_inr.sum().sort_values(ascending=False)
    return {
        "total_orders": int(len(df)), "total_revenue_inr": round(float(df.revenue_inr.sum()),2),
        "avg_order_value_inr": round(float(df.revenue_inr.mean()),2),
        "median_order_value_inr": round(float(df.revenue_inr.median()),2),
        "std_order_value_inr": round(float(df.revenue_inr.std()),2),
        "total_units_sold": int(df.quantity.sum()),
        "date_min": str(df.order_date.min().date()), "date_max": str(df.order_date.max().date()),
        "top_category": str(cat.index[0]), "top_category_revenue_inr": round(float(cat.iloc[0]),2),
        "top_category_share_pct": round(float(cat.iloc[0]/cat.sum()*100),1),
        "top_region": str(reg.index[0]), "top_region_revenue_inr": round(float(reg.iloc[0]),2),
        "top_region_share_pct": round(float(reg.iloc[0]/reg.sum()*100),1),
        "online_share_pct": round(float(chan.get("Online",0)/chan.sum()*100),1),
        "top_payment": str(pay.index[0]), "top_payment_share_pct": round(float(pay.iloc[0]/pay.sum()*100),1),
        "discounted_orders_pct": round(float((df.discount_pct>0).mean()*100),1),
        "avg_discount_pct": round(float(df.discount_pct.mean()),1),
        "total_discount_value_inr": round(float(df.discount_value_inr.sum()),2),
        "best_month": str(monthly.idxmax()), "best_month_revenue_inr": round(float(monthly.max()),2),
        "worst_month": str(monthly.idxmin()), "worst_month_revenue_inr": round(float(monthly.min()),2),
        "category_revenue_inr": {k: round(float(v),2) for k,v in cat.items()},
        "region_revenue_inr": {k: round(float(v),2) for k,v in reg.items()},
        "monthly_revenue_inr": {k: round(float(v),2) for k,v in monthly.items()},
        "channel_revenue_inr": {k: round(float(v),2) for k,v in chan.items()},
        "payment_revenue_inr": {k: round(float(v),2) for k,v in pay.items()},
    }

def summary(df, key):
    t = (df.groupby(key).agg(orders=("order_id","count"), units=("quantity","sum"),
         revenue_inr=("revenue_inr","sum"), avg_order_value_inr=("revenue_inr","mean"))
         .round(2).sort_values("revenue_inr", ascending=False).reset_index())
    t["revenue_share_pct"] = (t.revenue_inr/t.revenue_inr.sum()*100).round(1); return t

# ---------------------------------------------------------------- new analyses
def monthly_growth(df):
    m = df.groupby("month").agg(orders=("order_id","count"), units=("quantity","sum"),
        revenue_inr=("revenue_inr","sum"), avg_order_value_inr=("revenue_inr","mean")).round(2).reset_index()
    m["mom_growth_pct"] = (m.revenue_inr.pct_change()*100).round(2)
    m["cumulative_revenue_inr"] = m.revenue_inr.cumsum().round(2)
    m["revenue_ma3_inr"] = m.revenue_inr.rolling(3).mean().round(2)
    m["orders_mom_pct"] = (m.orders.pct_change()*100).round(2)
    return m

def cohort_matrix(df):
    """Month x category revenue 'cohort-style' matrix. NOTE: no customer_id in
    synthetic data, so true retention cohorts are impossible; this shows how
    each month's revenue mix evolves instead - disclosed in the report."""
    piv = df.pivot_table(index="month", columns="category", values="revenue_inr",
                         aggfunc="sum", fill_value=0).round(2)
    share = (piv.div(piv.sum(axis=1), axis=0)*100).round(1)
    return piv, share

def discount_analysis(df):
    d = df.groupby("discount_pct").agg(orders=("order_id","count"), units=("quantity","sum"),
        revenue_inr=("revenue_inr","sum"), avg_order_value_inr=("revenue_inr","mean"),
        avg_quantity=("quantity","mean"), avg_unit_price_inr=("unit_price_inr","mean"),
        discount_value_inr=("discount_value_inr","sum")).round(2).reset_index()
    d["order_share_pct"] = (d.orders/d.orders.sum()*100).round(1)
    d["revenue_share_pct"] = (d.revenue_inr/d.revenue_inr.sum()*100).round(1)
    by_cat = df.pivot_table(index="category", columns="discount_pct", values="order_id",
                            aggfunc="count", fill_value=0)
    return d, by_cat

def pareto(df):
    p = (df.groupby(["product","category"]).agg(orders=("order_id","count"), units=("quantity","sum"),
         revenue_inr=("revenue_inr","sum")).round(2).sort_values("revenue_inr",ascending=False).reset_index())
    p["revenue_share_pct"] = (p.revenue_inr/p.revenue_inr.sum()*100).round(2)
    p["cumulative_share_pct"] = (p.revenue_inr.cumsum()/p.revenue_inr.sum()*100).round(2)
    p["rank"] = range(1, len(p)+1)
    n80 = int((p.cumulative_share_pct <= 80).sum()) + 1
    return p, {"products_total": int(len(p)), "products_to_80pct_revenue": n80,
               "top4_share_pct": round(float(p.head(4).revenue_share_pct.sum()),1),
               "top_product": str(p.iloc[0]['product'])}

def segmentation(df):
    df = df.copy()
    df["value_segment"] = pd.cut(df.revenue_inr, [-1,3000,7000,12000,np.inf],
                                 labels=["Budget (<3k)","Core (3-7k)","Premium (7-12k)","High-value (>12k)"])
    seg = df.groupby("value_segment", observed=True).agg(orders=("order_id","count"),
        revenue_inr=("revenue_inr","sum"), avg_order_value_inr=("revenue_inr","mean"),
        avg_discount_pct=("discount_pct","mean")).round(2).reset_index()
    seg["order_share_pct"] = (seg.orders/seg.orders.sum()*100).round(1)
    seg["revenue_share_pct"] = (seg.revenue_inr/seg.revenue_inr.sum()*100).round(1)
    chan_cat = df.pivot_table(index="category", columns="channel", values="revenue_inr",
                              aggfunc="sum", fill_value=0).round(2)
    chan_cat["online_share_pct"] = (chan_cat.Online/(chan_cat.Online+chan_cat.Store)*100).round(1)
    region_chan = df.pivot_table(index="region", columns="channel", values="order_id",
                                 aggfunc="count", fill_value=0)
    return seg.astype({"value_segment": str}), chan_cat.reset_index(), region_chan

def correlations(df):
    cols = ["quantity","unit_price_inr","discount_pct","revenue_inr","gross_inr","discount_value_inr"]
    return df[cols].corr(numeric_only=True).round(3)

def forecast(monthly):
    """3-month-ahead: trailing 3m moving average + OLS linear trend (NumPy
    polyfit; cross-checked with sklearn LinearRegression when importable).
    Caveat: 12 synthetic months, no seasonality - illustrative only."""
    y = monthly.revenue_inr.values.astype(float); x = np.arange(1, len(y)+1)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope*x + intercept
    ss_res, ss_tot = float(((y-fitted)**2).sum()), float(((y-y.mean())**2).sum())
    r2 = 1 - ss_res/ss_tot
    ma3 = float(y[-3:].mean())
    future_x = np.arange(len(y)+1, len(y)+4)
    trend_fc = slope*future_x + intercept
    months = pd.period_range(monthly.month.iloc[-1], periods=4, freq="M")[1:].astype(str)
    out = {"slope_inr_per_month": round(float(slope),2), "intercept_inr": round(float(intercept),2),
           "r_squared": round(float(r2),4), "ma3_forecast_inr": round(ma3,2),
           "forecast_months": list(months),
           "linear_trend_forecast_inr": [round(float(v),2) for v in trend_fc],
           "mape_in_sample_pct": round(float(np.mean(np.abs((y-fitted)/y))*100),2)}
    try:
        from sklearn.linear_model import LinearRegression
        m = LinearRegression().fit(x.reshape(-1,1), y)
        out["sklearn_slope_inr_per_month"] = round(float(m.coef_[0]),2)
        out["sklearn_r_squared"] = round(float(m.score(x.reshape(-1,1), y)),4)
    except Exception as e:  # sklearn optional
        out["sklearn_note"] = f"not run ({type(e).__name__})"
    return out

# ---------------------------------------------------------------- SQL (8 queries)
SQL_QUERIES = {
 "Q1 Top 5 products by revenue": """SELECT product, category, COUNT(*) AS orders, SUM(quantity) AS units,
   ROUND(SUM(revenue_inr),2) AS revenue_inr FROM sales GROUP BY product, category
   ORDER BY revenue_inr DESC LIMIT 5;""",
 "Q2 Revenue by channel and payment method": """SELECT channel, payment_method, COUNT(*) AS orders,
   ROUND(SUM(revenue_inr),2) AS revenue_inr FROM sales GROUP BY channel, payment_method
   ORDER BY revenue_inr DESC;""",
 "Q3 Average order value by discount band": """SELECT discount_pct, COUNT(*) AS orders,
   ROUND(AVG(revenue_inr),2) AS avg_order_value_inr, ROUND(AVG(quantity),2) AS avg_quantity
   FROM sales GROUP BY discount_pct ORDER BY discount_pct;""",
 "Q4 Monthly revenue with cumulative total (window function)": """WITH monthly AS (
   SELECT month, COUNT(*) AS orders, ROUND(SUM(revenue_inr),2) AS revenue_inr
   FROM sales GROUP BY month) SELECT month, orders, revenue_inr,
   ROUND(SUM(revenue_inr) OVER (ORDER BY month),2) AS cumulative_revenue_inr,
   RANK() OVER (ORDER BY revenue_inr DESC) AS revenue_rank FROM monthly ORDER BY month;""",
 "Q5 Category share with CTE": """WITH cat AS (SELECT category, ROUND(SUM(revenue_inr),2) AS revenue_inr
   FROM sales GROUP BY category), total AS (SELECT SUM(revenue_inr) AS grand FROM cat)
   SELECT category, revenue_inr, ROUND(100.0*revenue_inr/(SELECT grand FROM total),1) AS share_pct
   FROM cat ORDER BY revenue_inr DESC;""",
 "Q6 Order value segments (CASE)": """SELECT CASE WHEN revenue_inr < 3000 THEN 'Budget (<3k)'
   WHEN revenue_inr < 7000 THEN 'Core (3-7k)' WHEN revenue_inr < 12000 THEN 'Premium (7-12k)'
   ELSE 'High-value (>12k)' END AS value_segment, COUNT(*) AS orders,
   ROUND(SUM(revenue_inr),2) AS revenue_inr, ROUND(AVG(discount_pct),2) AS avg_discount_pct
   FROM sales GROUP BY value_segment ORDER BY revenue_inr DESC;""",
 "Q7 Regions beating overall AOV (HAVING + subquery)": """SELECT region, COUNT(*) AS orders,
   ROUND(AVG(revenue_inr),2) AS avg_order_value_inr FROM sales GROUP BY region
   HAVING AVG(revenue_inr) > (SELECT AVG(revenue_inr) FROM sales) ORDER BY avg_order_value_inr DESC;""",
 "Q8 Product ranking within category (JOIN + RANK)": """SELECT s.category, s.product,
   ROUND(SUM(s.revenue_inr),2) AS revenue_inr,
   RANK() OVER (PARTITION BY s.category ORDER BY SUM(s.revenue_inr) DESC) AS rank_in_category,
   d.price_band FROM sales s JOIN dim_category d ON d.category = s.category
   GROUP BY s.category, s.product, d.price_band ORDER BY s.category, rank_in_category;""",
}

def run_sql(df):
    conn = sqlite3.connect(":memory:")
    s = df.copy(); s["order_date"] = s.order_date.dt.strftime("%Y-%m-%d")
    s.to_sql("sales", conn, index=False, if_exists="replace")
    pd.DataFrame({"category":["Electronics","Home & Kitchen","Fashion","Sports","Books"],
                  "price_band":["High","Mid-High","Mid","Mid","Low"]}).to_sql(
                  "dim_category", conn, index=False, if_exists="replace")
    out = {name: pd.read_sql_query(q, conn) for name, q in SQL_QUERIES.items()}
    conn.close(); return out

# ---------------------------------------------------------------- Excel workbook
def write_workbook(tables):
    """Formatted .xlsx via openpyxl: one sheet per table, bold header, filters,
    frozen panes, number formats, auto width, plus a README sheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    wb = Workbook(); wb.remove(wb.active)
    hdr_fill, hdr_font = PatternFill("solid", fgColor="2563EB"), Font(bold=True, color="FFFFFF")
    ws = wb.create_sheet("README")
    for i, line in enumerate([
        "Week 4 - Data Science Tool Mastery (Abhimanyu Mhatre, YuvaIntern)",
        "SYNTHETIC PRACTICE DATA (seed 42) - not real company data.",
        "Sheets: KPI summary, category/region/month summaries, pivots, discount,",
        "Pareto, segmentation, correlation. Generated by week4_tool_mastery.py",
        "with openpyxl; values match results.json."], 1):
        ws.cell(row=i, column=1, value=line)
    ws.column_dimensions["A"].width = 95
    for name, table in tables.items():
        ws = wb.create_sheet(name[:31])
        t = table.reset_index() if table.index.name else table
        for j, col in enumerate(t.columns, 1):
            c = ws.cell(row=1, column=j, value=str(col)); c.fill, c.font = hdr_fill, hdr_font
            c.alignment = Alignment(horizontal="center")
        for i, row in enumerate(t.itertuples(index=False), 2):
            for j, v in enumerate(row, 1):
                c = ws.cell(row=i, column=j, value=v)
                if isinstance(v, float): c.number_format = '#,##0.00'
        ws.freeze_panes = "A2"; ws.auto_filter.ref = ws.dimensions
        for j, col in enumerate(t.columns, 1):
            ws.column_dimensions[get_column_letter(j)].width = max(14, min(30, len(str(col))+4))
    path = BASE / "retail_sales_workbook.xlsx"; wb.save(path); return path

# ---------------------------------------------------------------- charts (10)
def make_charts(df, kpis, monthly, pareto_df, corr, cohort_share, fc, seg):
    CHARTS.mkdir(exist_ok=True); sns.set_theme(style="whitegrid")
    plt.rcParams.update({"figure.dpi":150, "axes.titlesize":12, "axes.labelsize":10})
    def save(fig, name): fig.tight_layout(); fig.savefig(CHARTS/name); plt.close(fig)
    # 1 monthly trend + MA3
    fig, ax = plt.subplots(figsize=(8,4.2))
    ax.plot(monthly.month, monthly.revenue_inr/1e5, marker="o", color=COLORS[0], label="Monthly revenue")
    ax.plot(monthly.month, monthly.revenue_ma3_inr/1e5, marker="s", color=COLORS[2], label="3-month moving average")
    ax.set_title("Monthly Revenue Trend with 3-Month Moving Average (Synthetic, 2026)")
    ax.set_ylabel("Revenue (lakh INR)"); ax.legend(); plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save(fig, "chart1_monthly_revenue.png")
    # 2 category
    cat = pd.Series(kpis["category_revenue_inr"]); fig, ax = plt.subplots(figsize=(8,4.2))
    bars = ax.bar(cat.index, cat.values/1e5, color=COLORS[:len(cat)])
    for b,v in zip(bars, cat.values): ax.text(b.get_x()+b.get_width()/2, b.get_height()+.15, f"{v/1e5:.1f}", ha="center", fontsize=9)
    ax.set_title("Revenue by Product Category"); ax.set_ylabel("Revenue (lakh INR)")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right"); save(fig, "chart2_revenue_by_category.png")
    # 3 region
    reg = pd.Series(kpis["region_revenue_inr"]); fig, ax = plt.subplots(figsize=(8,4.2))
    bars = ax.barh(reg.index[::-1], reg.values[::-1]/1e5, color=COLORS[1])
    for b,v in zip(bars, reg.values[::-1]): ax.text(b.get_width()+.15, b.get_y()+b.get_height()/2, f"{v/1e5:.1f}", va="center", fontsize=9)
    ax.set_title("Revenue by Region"); ax.set_xlabel("Revenue (lakh INR)"); save(fig, "chart3_revenue_by_region.png")
    # 4 payment pie
    pay = df.payment_method.value_counts(); fig, ax = plt.subplots(figsize=(7,4.2))
    ax.pie(pay.values, labels=[f"{k}\n{v} orders" for k,v in pay.items()], autopct="%1.1f%%",
           colors=COLORS, startangle=90, wedgeprops={"edgecolor":"white"})
    ax.set_title("Orders by Payment Method"); save(fig, "chart4_payment_methods.png")
    # 5 Pareto
    fig, ax = plt.subplots(figsize=(9,4.4))
    ax.bar(pareto_df['product'], pareto_df.revenue_inr/1e5, color=COLORS[0], alpha=.85)
    ax2 = ax.twinx(); ax2.plot(pareto_df['product'], pareto_df.cumulative_share_pct, color=COLORS[4], marker="o")
    ax2.axhline(80, color=COLORS[4], linestyle="--", alpha=.6); ax2.set_ylim(0,105); ax2.set_ylabel("Cumulative revenue share (%)")
    ax.set_title("Product Pareto: Revenue and Cumulative Share"); ax.set_ylabel("Revenue (lakh INR)")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right"); save(fig, "chart5_product_pareto.png")
    # 6 discount boxplot (seaborn)
    fig, ax = plt.subplots(figsize=(8,4.2))
    sns.boxplot(data=df, x="discount_pct", y="revenue_inr", ax=ax, hue="discount_pct", legend=False, palette="Blues")
    ax.set_title("Order Value Distribution by Discount Band"); ax.set_xlabel("Discount (%)"); ax.set_ylabel("Order value (INR)")
    save(fig, "chart6_discount_boxplot.png")
    # 7 correlation heatmap (seaborn)
    fig, ax = plt.subplots(figsize=(7.5,5.5))
    sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, fmt=".2f")
    ax.set_title("Correlation Heatmap (Numeric Fields)"); save(fig, "chart7_correlation_heatmap.png")
    # 8 cohort-style category mix heatmap
    fig, ax = plt.subplots(figsize=(8,5.5))
    sns.heatmap(cohort_share, annot=True, cmap="YlGnBu", ax=ax, fmt=".0f")
    ax.set_title("Monthly Category Revenue Mix (% of month)"); save(fig, "chart8_monthly_category_mix.png")
    # 9 forecast
    fig, ax = plt.subplots(figsize=(8.5,4.4))
    x = np.arange(1,13); y = monthly.revenue_inr.values/1e5
    ax.plot(x, y, marker="o", color=COLORS[0], label="Actual (synthetic)")
    ax.plot(x, (fc["slope_inr_per_month"]*x+fc["intercept_inr"])/1e5, color=COLORS[4], linestyle="--", label="Linear trend")
    fx = np.arange(13,16)
    ax.plot(fx, np.array(fc["linear_trend_forecast_inr"])/1e5, marker="D", color=COLORS[4], label="Trend forecast (3m)")
    ax.axhline(fc["ma3_forecast_inr"]/1e5, color=COLORS[1], linestyle=":", label="MA3 forecast level")
    ax.set_xticks(list(x)+list(fx)); ax.set_xticklabels(list(monthly.month)+fc["forecast_months"], rotation=45, ha="right")
    ax.set_title("Illustrative Forecast: Linear Trend vs 3-Month Moving Average"); ax.set_ylabel("Revenue (lakh INR)"); ax.legend(fontsize=8)
    save(fig, "chart9_forecast.png")
    # 10 segmentation + channel mix
    fig, axes = plt.subplots(1,2,figsize=(9,4.2))
    axes[0].bar(seg.value_segment, seg.revenue_share_pct, color=COLORS[:len(seg)])
    axes[0].set_title("Revenue Share by Value Segment"); axes[0].set_ylabel("% of revenue")
    plt.setp(axes[0].get_xticklabels(), rotation=25, ha="right")
    cc = df.pivot_table(index="category", columns="channel", values="revenue_inr", aggfunc="sum").div(1e5)
    cc.plot(kind="bar", stacked=True, ax=axes[1], color=[COLORS[2],COLORS[0]])
    axes[1].set_title("Channel Mix by Category"); axes[1].set_ylabel("Revenue (lakh INR)")
    plt.setp(axes[1].get_xticklabels(), rotation=25, ha="right"); save(fig, "chart10_segmentation_channel.png")

# ---------------------------------------------------------------- main
def main():
    CHARTS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    df, cleaning = clean_data(generate_practice_data())
    kpis = compute_kpis(df)
    by_cat, by_reg = summary(df,"category"), summary(df,"region")
    monthly = monthly_growth(df)
    cohort_rev, cohort_share = cohort_matrix(df)
    discount, discount_cat = discount_analysis(df)
    pareto_df, pareto_meta = pareto(df)
    seg, chan_cat, region_chan = segmentation(df)
    corr = correlations(df); fc = forecast(monthly)
    sql_results = run_sql(df)
    make_charts(df, kpis, monthly, pareto_df, corr, cohort_share, fc, seg)

    export = df.copy(); export["order_date"] = export.order_date.dt.strftime("%Y-%m-%d")
    tables = {"summary_by_category": by_cat, "summary_by_region": by_reg, "monthly_summary": monthly,
              "discount_analysis": discount, "product_pareto": pareto_df, "value_segments": seg,
              "channel_by_category": chan_cat}
    export.to_csv(DATA/"retail_sales_practice.csv", index=False)
    export.to_csv(BASE/"retail_sales_practice.csv", index=False)
    for name, t in tables.items(): t.to_csv(DATA/f"{name}.csv", index=False)
    cohort_rev.to_csv(DATA/"monthly_category_cohort.csv"); cohort_share.to_csv(DATA/"monthly_category_share.csv")
    corr.to_csv(DATA/"correlation_matrix.csv"); discount_cat.to_csv(DATA/"discount_by_category_counts.csv")
    region_chan.to_csv(DATA/"region_channel_orders.csv")
    for name, t in sql_results.items():
        t.to_csv(DATA/(name.split()[0].lower()+"_sql_result.csv"), index=False)
    kpi_table = pd.DataFrame({"metric": list(kpis)[:20], "value": [str(v) for v in list(kpis.values())[:20]]})
    write_workbook({"KPI Summary": kpi_table, "By Category": by_cat, "By Region": by_reg,
                    "Monthly": monthly, "Discount": discount, "Pareto": pareto_df,
                    "Segments": seg, "Channel x Category": chan_cat,
                    "Correlation": corr.reset_index().rename(columns={"index":"field"}),
                    "Cohort Mix %": cohort_share.reset_index()})

    def rec(t): return t.astype(object).where(pd.notnull(t), None).to_dict("records")
    results = {"data_disclosure": "Synthetic practice data, seed 42; not real company data.",
        "cleaning": cleaning, "kpis": kpis,
        "summary_by_category": rec(by_cat), "summary_by_region": rec(by_reg),
        "monthly_growth": rec(monthly), "discount_analysis": rec(discount),
        "product_pareto": rec(pareto_df), "pareto_meta": pareto_meta,
        "value_segments": rec(seg), "channel_by_category": rec(chan_cat),
        "correlation": {c: {r: float(corr.loc[r,c]) for r in corr.index} for c in corr.columns},
        "forecast": fc,
        "cohort_category_share_pct": {m: {c: float(cohort_share.loc[m,c]) for c in cohort_share.columns}
                                      for m in cohort_share.index},
        "sql": {n: rec(t) for n,t in sql_results.items()},
        "sql_queries": {n: " ".join(q.split()) for n,q in SQL_QUERIES.items()}}
    (BASE/"results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"Clean rows: {cleaning['rows_after']} | Revenue: INR {kpis['total_revenue_inr']:,.2f}")
    print(f"Top category {kpis['top_category']} {kpis['top_category_share_pct']}% | "
          f"Top region {kpis['top_region']} {kpis['top_region_share_pct']}% | Online {kpis['online_share_pct']}% | UPI {kpis['top_payment_share_pct']}%")
    print(f"Pareto: {pareto_meta} | Forecast slope INR {fc['slope_inr_per_month']:,.2f}/month, R2={fc['r_squared']}")
    print("Wrote data/*.csv, charts/*.png (10), retail_sales_workbook.xlsx, results.json")

if __name__ == "__main__":
    main()
