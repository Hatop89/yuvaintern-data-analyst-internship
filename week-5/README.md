# Week 5 — Analytics Report & Insights Documentation

**Abhimanyu Mhatre** | YuvaIntern Data Analyst Internship in Hyderabad

Jewellery retailer pricing analytics on the Diamonds dataset: business objectives, stakeholders and KPIs, segment analysis, price drivers, log-price regression, KPI dashboard design, company parallels, prioritised recommendations, roadmap, risks and ethics.

## GitHub

https://github.com/Hatop89/yuvaintern-data-analyst-internship/tree/main/week-5

> Placeholder link — live once this folder is pushed to GitHub. Not yet submitted or pushed.

## Files

| File | Description |
|---|---|
| `Week-5-Analytics-Report-and-Insights-Documentation.docx` | Main Word report (65 pages in LibreOffice PDF check; executive summary, 14 chapters, dashboard mock, references, appendices) |
| `week5_analytics_report.py` | Reproducible analysis: KPIs, segments, regression, 15 charts, CSVs, `results.json` |
| `week5_analytics_report.ipynb` | Narrated notebook with executed outputs |
| `data/diamonds_sample_5000.csv` | 5,000-row sample (seed 42) for repository use |
| `data/kpi_by_*.csv` | Segment KPI tables (cut, colour, clarity, price band, carat bin) |
| `data/regression_coefficients.csv` | Log-price model coefficients |
| `charts/` | 15 numbered charts, including `14_kpi_dashboard_mock.png` and `15_impact_effort_matrix.png` |
| `results.json` | Exact KPIs, quality checks, regression metrics and segment tables |
| `submission-description.txt` | First-person submission description (200+ words) |

## Data and scope

- Source: seaborn `load_dataset('diamonds')`, ggplot2 provenance, **53,940 rows**.
- Headline KPIs, segment tables and regression metrics are computed on the **full dataset** and match `results.json`.
- The 5,000-row CSV is a repository sample only. Two display charts use smaller samples for legibility and are captioned as such.
- The script loads the full seaborn dataset when available and falls back to the local sample offline, recording scope in `results.json`.
- Revenue proxy = sum of listed prices. It is not audited sales, margin or cash flow.

## Key findings

- Median price $2,401; mean $3,933 — plan by segment, not one average.
- Premium stones ($10,000+) are 9.7% of count but 33.6% of revenue proxy.
- Carat dominates price; price per carat rises with size.
- Better grades look cheaper in raw averages because they are smaller — like-for-like premiums are positive (Ideal vs Fair +17.6%; J vs D colour −40.2%; IF vs I1 clarity +203.7%).
- Ridge log-price model: hold-out R² 0.982, MAPE 10.4% (carat-only baseline R² 0.934, MAPE 21.0%).

## Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python week5_analytics_report.py
```

In this workspace, scikit-learn was available under `~/workspace/.pylibs`, so the script was run with `PYTHONPATH=~/workspace/.pylibs:$PYTHONPATH`. The code itself uses normal imports.
