# Week 4 — Data Science Tool Mastery Project

**Author:** Abhimanyu Mhatre
**Programme:** Data Analyst Internship in Hyderabad (YuvaIntern)
**Task:** Week 4 — Data Science Tool Mastery Project

An end-to-end retail sales analysis demonstrating industry-standard data tools:
Python, pandas, NumPy, matplotlib/seaborn, SQL (sqlite3), Excel reporting with
openpyxl, Jupyter, and a Git/GitHub workflow — plus comparison chapters on
Power BI/Tableau, R, Apache Spark and cloud platforms (AWS/GCP/Azure), honestly
labelled as studied rather than hands-on where applicable.

> **Data disclosure:** This project uses a **synthetic practice dataset**
> generated deterministically with a fixed random seed (42) for learning and
> portfolio purposes. It is **not real company data**, and no finding describes
> a real business.

**GitHub:** https://github.com/Hatop89/yuvaintern-data-analyst-internship/tree/main/week-4
(placeholder — live once pushed; nothing has been pushed or submitted yet.)

## Key findings (synthetic practice data)

- Total revenue **INR 10,831,075.41** from **1,195 orders** and **3,545 units**
- Average order value **INR 9,063.66**; median **INR 6,305.91** (right-skewed)
- **Electronics** top category, **52.5%** of revenue; top product Smartwatch
- **South** top region, **26.5%**; **Online 62.1%**; **UPI** top payment, **47.2%**
- Best month **2026-07** (INR 1,144,661.68); weakest **2026-05** (INR 654,778.77)
- Discounts: 61.2% of orders discounted, INR 701,048.76 given away, no basket-size effect
- Pareto: top 4 products = 52.5% of revenue; 11 of 20 products to reach 80%
- Segmentation: high-value orders (>INR 12,000) = 26.7% of orders, 60.2% of revenue
- Forecast (illustrative): MA3 INR 924,978.50; linear trend +INR 9,804.71/month, R² = 0.0682

## Tools demonstrated

| Tool | Role | Hands-on? |
|---|---|---|
| Python | Pipeline, automation | Yes |
| pandas / NumPy | Generation, cleaning, KPIs, pivots, correlation, forecast | Yes |
| matplotlib / seaborn | 10 charts incl. Pareto, boxplot, heatmaps | Yes |
| SQL (sqlite3) | 8 queries: CTEs, window functions, CASE, HAVING, JOIN | Yes |
| Excel via openpyxl | Formatted 11-sheet workbook + pivot-style tables | Yes |
| Jupyter | Executed notebook reproducing KPIs | Yes |
| VS Code / command line | Development + one-command reproduction | Yes |
| Git / GitHub | Repository structure; push pending | Workflow |
| Power BI / Tableau | Dashboard specification + comparison | Studied |
| R / Spark / AWS·GCP·Azure | Comparison chapters | Studied |

## How to run

```bash
pip install pandas numpy matplotlib seaborn openpyxl
python week4_tool_mastery.py
```

Regenerates `data/*.csv`, `charts/*.png`, `retail_sales_workbook.xlsx` and
`results.json`. Expected verification line:
`Clean rows: 1195 | Revenue: INR 10,831,075.41`.
scikit-learn is optional (forecast cross-check only).

## Files

- `Week-4-Data-Science-Tool-Mastery-Project.docx` — 51-page Word report
- `week4_tool_mastery.py` — runnable pipeline (evolved from original `analysis.py`)
- `week4_tool_mastery.ipynb` — executed notebook with outputs
- `retail_sales_practice.csv`, `data/*.csv` — cleaned data + summary/SQL tables
- `retail_sales_workbook.xlsx` — formatted Excel workbook
- `charts/` — 10 charts used in the report
- `results.json` — every quoted value (single source of truth)
- `submission-description.txt` — YuvaIntern submission description
