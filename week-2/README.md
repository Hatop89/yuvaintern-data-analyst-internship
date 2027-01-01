# Week 2 — Hands-On Data Lab Implementation

**Abhimanyu Mhatre** · YuvaIntern Data Analyst Internship (Hyderabad)

Setting up a Python/Jupyter environment and completing practical exercises in data manipulation, visualisation and basic analysis on the real Tips restaurant dataset (244 bills via seaborn `load_dataset('tips')`; original source Bryant & Smith, 1995; 243 rows after removing one exact duplicate).

**GitHub:** https://github.com/Hatop89/yuvaintern-data-analyst-internship/tree/main/week-2
*(Link goes live once the repository is pushed; files are complete locally.)*

## Files

| File | Description |
|---|---|
| `Week-2-Hands-On-Data-Lab-Implementation.docx` | Full Week 2 report (50+ pages) |
| `week2_data_lab.py` | Runnable script: cleaning, pandas, NumPy, statistics, charts, `results.json` |
| `week2_data_lab.ipynb` | Executed Jupyter notebook with outputs |
| `tips.csv` | Local copy of the Tips dataset (offline running) |
| `charts/` | 12 generated PNG charts |
| `results.json` | Machine-readable results quoted in the report |
| `submission-description.txt` | Submission description (200+ words) |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install pandas numpy matplotlib seaborn scipy jupyter notebook
python3 week2_data_lab.py
jupyter notebook week2_data_lab.ipynb
```

The code loads local `tips.csv` when present and only falls back to seaborn's loader otherwise, so it runs offline.

## Key findings

- Mean bill **$19.81** (median $17.81); mean tip **$3.00** (median $2.92); mean tip **16.08%** (median 15.52%), n = 243 cleaned bills.
- Bill–tip correlation **r = 0.675**; OLS `tip = 0.92 + 0.105 × bill`, **R² = 0.456**.
- Tip percentage falls as bills grow (**r = −0.339**): larger bills tip more dollars, smaller share.
- Smoker vs non-smoker tip: $3.02 vs $2.99, Welch **p = 0.880**, Cohen's d = 0.02 — no evidence of a difference.
- Dinner vs lunch tip: $3.10 vs $2.74, **p = 0.049**, d = 0.26; tip % 15.95% vs 16.43%, p = 0.503 — larger dinner bills, not greater generosity.
- Weekend bills larger ($20.89 vs $17.62); Saturday + Sunday = 163 of 243 bills and ~70% of sample revenue.

## Environment used

Python 3.12.3 · pandas 2.1.4 · NumPy 1.26.4 · Matplotlib 3.6.3 · seaborn 0.13.2 · SciPy 1.11.4 · Jupyter Notebook · VS Code · Git
