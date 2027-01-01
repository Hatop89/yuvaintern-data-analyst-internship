# Week 6 — Final Data Science Capstone Project

**Intern:** Abhimanyu Mhatre
**Programme:** Data Analyst Internship in Hyderabad (YuvaIntern)
**GitHub:** https://github.com/Hatop89/yuvaintern-data-analyst-internship/tree/main/week-6
(link goes live once the files are pushed; prepared locally for review, not yet submitted)

> ⚠ Educational capstone only. This is **not a medical device** and must never be
> used for clinical diagnosis, screening, triage, or treatment.

## Project

Classify breast masses as malignant vs benign from 30 morphometric features
computed from digitised fine-needle aspirate (FNA) images.

- **Data:** Breast Cancer Wisconsin (Diagnostic) — Wolberg, Mangasarian, Street &
  Street (1993), UCI Machine Learning Repository, DOI
  [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B), CC BY 4.0, loaded via
  scikit-learn `load_breast_cancer`. 569 cases (357 benign, 212 malignant).
- **Models:** Logistic Regression, Random Forest, Gradient Boosting, SVM (RBF).
  Stratified 455/114 train/test split, scaling inside pipelines, 5-fold CV.
- **Headline test results (threshold 0.50, malignant = positive):**
  Random Forest F1 0.963 / accuracy 0.974 (3 FN, 0 FP);
  SVM recall 0.952 (2 FN, 2 FP); Logistic Regression ROC-AUC 0.996.
  Full metrics in `results.json` and the report.

## Files

| File | Contents |
|---|---|
| `Week-6-Final-Data-Science-Capstone-Project.docx` | 50+ page report incl. 10-slide presentation appendix |
| `week6_capstone.py` | End-to-end reproducible pipeline |
| `week6_capstone.ipynb` | Executed step-by-step notebook |
| `data/breast_cancer_wisconsin.csv` | Dataset (569 rows, 30 features + labels) |
| `charts/` | 16 PNG figures |
| `results.json` | Machine-readable metrics (matches report) |
| `submission-description.txt` | 200+ word first-person submission description |

## How to run

```bash
pip install pandas numpy matplotlib scikit-learn
python week6_capstone.py
```

This regenerates the CSV, all charts, and `results.json` (seed 42 throughout).
The notebook can be opened in JupyterLab / VS Code / Google Colab
(additionally `pip install jupyter` if needed).
