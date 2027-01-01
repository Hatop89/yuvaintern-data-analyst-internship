# Hospital Segmentation Study — YuvaIntern Project

**Abhimanyu Mhatre** | Data Analyst Internship (Hyderabad), Project path
GitHub: https://github.com/Hatop89/yuvaintern-data-analyst-internship/tree/main/project

Segmenting patients of a fictional four-hospital Hyderabad community-clinic
network into actionable groups, with a costed strategy for each.

> **Synthetic data disclosure:** No dataset was provided with the brief. The
> data here are clearly labelled synthetic practice data (seed 42) simulating
> the described messy records — free-text diagnosis, age entered as date of
> birth, GST counted twice in some bills. Not real patient data.

## Segments found (k = 4)
- **Loyal Family Regulars** — 42.4% of patients, 8.1% of revenue
- **Chronic Care Regulars** — 26.1% of patients, 22.3% of revenue
- **Dormant Occasionals** — 22.0% of patients, 1.0% of revenue
- **High-Acuity Inpatients** — 9.5% of patients, 68.5% of revenue, 36.3% of bed-days

## Contents
- `Project-Hospital-Segmentation-Study.docx` — 50-page report
- `project_hospital_segmentation.py` — runnable end-to-end pipeline
- `project_hospital_segmentation.ipynb` — executed notebook with outputs
- `data/` — raw/clean synthetic visits, patient features, segment profile
  table, migration matrix, RFM-vs-k-means crosstab
- `charts/` — 16 charts including elbow, silhouette and migration heatmap
- `results.json` — audit, k-scan, segment KPIs
- `submission-description.txt` — YuvaIntern submission description

## Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python project_hospital_segmentation.py
```
