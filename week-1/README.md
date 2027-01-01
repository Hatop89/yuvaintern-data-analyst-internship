# Week 1 — Data Science Fundamentals Assessment

**Abhimanyu Mhatre** | YuvaIntern Data Analyst Internship (Hyderabad)

GitHub (placeholder — links go live once the repository is pushed):
https://github.com/Hatop89/yuvaintern-data-analyst-internship/tree/main/week-1

## What this week covers

Python basics (variables, types, control flow, functions, OOP basics, comprehensions,
error handling, file I/O), statistical foundations (descriptive statistics, probability,
distributions, sampling, the Central Limit Theorem, hypothesis testing, correlation vs
causation, Bayes' theorem), data types and measurement scales, the data science
lifecycle, and industry best practices (version control, reproducibility, documentation,
ethics/privacy, data governance).

## Files

| File | Description |
|---|---|
| `Week-1-Data-Science-Fundamentals-Assessment.docx` | Full Week 1 report (59 pages) |
| `week1_fundamentals.py` | Runnable script: generates data, charts and `results.json` |
| `week1_fundamentals.ipynb` | Notebook version with executed outputs |
| `results.json` | Every computed number quoted in the report |
| `data/student_scores_synthetic.csv` | Synthetic practice data (seed 42, n = 240) — clearly labelled synthetic |
| `data/iris.csv` | Iris dataset (Fisher, 1936; UCI Machine Learning Repository, via scikit-learn) |
| `charts/fig01…fig08*.png` | Eight charts used in the report |
| `submission-description.txt` | Submission description (200+ words) |

## How to run

```bash
pip install pandas numpy matplotlib scipy scikit-learn
python3 week1_fundamentals.py
```

This regenerates the CSVs, charts and `results.json` identically (seed 42). Paths are
anchored to the script, so it can be run from any working directory.

## Key findings

- Synthetic cohort maths mean 79.27 (median 79.77, SD 11.14); science 71.63; English 73.77.
- Study hours vs maths: Pearson r = 0.729, r² = 0.531; regression slope ≈ 4.00 marks/hour.
- Group B (structured revision) vs Group A maths: +5.21 marks, Welch t = 3.73,
  p = 0.0002, Cohen's d = 0.480 (medium effect). Grade-based chi-square p = 0.148 —
  binning continuous scores into grades loses statistical power.
- Iris: petal length means 1.462 / 4.260 / 5.552 cm by species; ANOVA F = 1180.2;
  petal length–width r = 0.963.

## Data honesty note

The student-scores dataset is **synthetic**, generated in code with seed 42 to practise
method against known ground truth. No finding from it describes real students. Iris is
real, credited above. The GitHub link is a placeholder until the repository is pushed.
