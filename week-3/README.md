# Week 3 — Real-World Dataset Analysis Project

**Abhimanyu Mhatre** · YuvaIntern Data Analyst Internship (Hyderabad) · Week 3

**Who Survived the Titanic? An Exploratory Data Analysis of 891 Passengers**

GitHub (placeholder — links go live once pushed): https://github.com/Hatop89/yuvaintern-data-analyst-internship/tree/main/week-3

## Dataset
Titanic passenger data (891 rows, 15 raw columns) via `seaborn.load_dataset('titanic')`, derived from the Kaggle "Titanic — Machine Learning from Disaster" training set compiled from historical passenger lists. The script loads `data/titanic_raw.csv` if present, otherwise downloads via seaborn and saves it.

## Key findings
- Overall survival: **38.4%** (342 of 891)
- Women **74.2%** vs men **18.9%**; first class **63.0%** vs third class **24.2%**
- First-class women **96.8%** vs third-class men **13.5%**
- Children (0–12) **58.0%** vs seniors (60+) **22.7%**; top fare quartile **58.1%** vs bottom **19.7%**
- Family size inverted-U: alone 30.4%, families of 2–4: 55–72%, families of 5+: 0–33%
- Missingness: age 19.9% (median-imputed + flag), deck 77.2% (kept as "Unknown"), embarked 0.2% (mode-imputed). 107 duplicate feature rows retained (distinct passengers, no ID column).
- Chi-square: sex χ²=260.7, Cramér's V=0.54; class χ²=102.9, V=0.34 (both p≪0.001). Optional logistic regression: 78.8% CV accuracy.

## Files
- `Week-3-Real-World-Dataset-Analysis-Project.docx` — full report (50+ pages)
- `week3_titanic_analysis.py` — standalone reproducible analysis script
- `week3_titanic_analysis.ipynb` — executed Jupyter notebook
- `data/titanic_raw.csv`, `data/titanic_cleaned.csv`
- `charts/` — 16 PNG visualisations (bar, histogram, line, scatter, box, violin, heatmaps)
- `results.json` — all headline numbers, group rates, tests
- `submission-description.txt` — 200+ word first-person submission description

## Run
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
python3 week3_titanic_analysis.py
```
Outputs regenerate the cleaned CSV, charts and `results.json`.
