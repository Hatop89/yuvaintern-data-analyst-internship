"""
Hospital Segmentation Study - YuvaIntern Project
Abhimanyu Mhatre, Data Analyst Internship (Hyderabad)

IMPORTANT: No dataset was provided with the brief. This script generates a
clearly labelled SYNTHETIC practice dataset (seed 42) that simulates the
messy records described in the brief - 4 hospitals, free-text diagnosis
variants, age sometimes entered as date of birth, GST counted twice in some
bills. It is NOT real patient data. The brief describes ~500,000 rows; this
practice scale is ~60k visits for ~8,000 patients so it runs on a laptop,
and the same code scales to 500k rows unchanged in logic.
GitHub: https://github.com/Hatop89/yuvaintern-data-analyst-internship/tree/main/project
"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

SEED = 42
rng = np.random.default_rng(SEED)
BASE = Path(__file__).resolve().parent
CHARTS, DATA = BASE / "charts", BASE / "data"
CHARTS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
SNAPSHOT = pd.Timestamp("2026-06-30")
START = pd.Timestamp("2024-07-01")

# ---------------- 1. Generate synthetic messy records ----------------
N_PATIENTS = 8000
hospitals = ["HYD-Central", "HYD-North", "HYD-East", "HYD-West"]
# latent behaviour archetypes (only used to simulate; never given to model)
archetypes = {
    "chronic_regular":  dict(p=0.22, lam=16, adm=0.10, bill=2600, age=(58, 11), chronic=0.85, readm=0.16),
    "frequent_family":  dict(p=0.26, lam=9,  adm=0.04, bill=1500, age=(36, 12), chronic=0.30, readm=0.05),
    "occasional":       dict(p=0.30, lam=3,  adm=0.02, bill=1200, age=(34, 14), chronic=0.12, readm=0.03),
    "high_acuity":      dict(p=0.10, lam=6,  adm=0.45, bill=24000, age=(55, 15), chronic=0.60, readm=0.24),
    "preventive":       dict(p=0.12, lam=5,  adm=0.01, bill=3200, age=(42, 10), chronic=0.20, readm=0.02),
}
names = list(archetypes); probs = [archetypes[a]["p"] for a in names]
patient_arch = rng.choice(names, size=N_PATIENTS, p=probs)
patient_age = np.array([np.clip(rng.normal(archetypes[a]["age"][0], archetypes[a]["age"][1]), 1, 95)
                        for a in patient_arch]).round().astype(int)
patient_hosp = rng.choice(hospitals, size=N_PATIENTS, p=[0.34, 0.26, 0.22, 0.18])
patient_sex = rng.choice(["F", "M"], size=N_PATIENTS)
# growth tendency per patient (visits shift to second year)
patient_growth = rng.normal(0, 0.35, N_PATIENTS)

diagnosis_variants = {
    "Diabetes": ["Diabetes", "DM", "diabetes mellitus", "Type 2 DM", "DM-II", "sugar"],
    "Hypertension": ["Hypertension", "HTN", "high BP", "hypertention", "BP high"],
    "Fever": ["Fever", "viral fever", "pyrexia", "fever - viral"],
    "Respiratory": ["Asthma", "COPD", "bronchitis", "respiratory infection"],
    "Cardiac": ["Cardiac check", "chest pain", "CAD review", "heart failure"],
    "Orthopaedic": ["Back pain", "knee pain", "fracture follow-up", "joint pain"],
    "Gastro": ["Gastritis", "acidity", "abdominal pain", "gastroenteritis"],
    "Preventive": ["Health check", "annual checkup", "screening", "vaccination"],
    "Paediatric": ["Child fever", "paeds review", "growth check"],
    "Other": ["General review", "weakness", "follow-up", "consultation"],
}
dept_of = {"Diabetes": "Endocrinology", "Hypertension": "General Medicine", "Fever": "General Medicine",
           "Respiratory": "Pulmonology", "Cardiac": "Cardiology", "Orthopaedic": "Orthopaedics",
           "Gastro": "Gastroenterology", "Preventive": "Preventive Health",
           "Paediatric": "Paediatrics", "Other": "General Medicine"}

rows = []
for pid in range(N_PATIENTS):
    a = archetypes[patient_arch[pid]]
    n_visits = max(1, rng.poisson(a["lam"]))
    for _ in range(n_visits):
        # date: uniform over 24 months, shifted by growth tendency
        u = rng.random()
        frac = np.clip(u + patient_growth[pid] * (u - 0.5), 0.001, 0.999)
        date = START + pd.Timedelta(days=int(frac * 729))
        # seasonality: monsoon bump for fever/respiratory handled via diagnosis mix below
        month = date.month
        chronic = rng.random() < a["chronic"]
        if chronic:
            diag = rng.choice(["Diabetes", "Hypertension", "Cardiac", "Respiratory"], p=[.4, .35, .12, .13])
        elif patient_arch[pid] == "preventive" and rng.random() < 0.55:
            diag = "Preventive"
        elif month in (6, 7, 8, 9) and rng.random() < 0.35:
            diag = rng.choice(["Fever", "Respiratory", "Gastro"])
        elif patient_age[pid] < 14:
            diag = "Paediatric"
        else:
            diag = rng.choice(["Fever", "Orthopaedic", "Gastro", "Other", "Preventive"],
                              p=[.25, .25, .2, .2, .1])
        visit_type = rng.choice(["OPD", "Admission", "Lab"],
                                p=[1 - a["adm"] - 0.22, a["adm"], 0.22])
        los = int(np.clip(rng.lognormal(1.4, 0.6), 1, 21)) if visit_type == "Admission" else 0
        base_bill = a["bill"] * (6 if visit_type == "Admission" else 0.35 if visit_type == "Lab" else 1)
        base_bill *= rng.lognormal(0, 0.45)
        gst_double = rng.random() < 0.09          # GST counted twice
        billed = base_bill * 1.18 * 1.18 if gst_double else base_bill * 1.18
        age_as_dob = rng.random() < 0.07          # age entered as DOB
        dob = (SNAPSHOT - pd.Timedelta(days=int(patient_age[pid] * 365.25))).strftime("%Y-%m-%d")
        rows.append({
            "patient_id": f"P{pid:05d}", "visit_date": date.strftime("%Y-%m-%d"),
            "hospital": patient_hosp[pid] if rng.random() < 0.85 else rng.choice(hospitals),
            "department": dept_of[diag],
            "diagnosis_text": rng.choice(diagnosis_variants[diag]),
            "visit_type": visit_type, "length_of_stay_days": los,
            "age_raw": dob if age_as_dob else str(patient_age[pid]),
            "sex": patient_sex[pid],
            "billed_amount_inr": round(billed, 2),
            "gst_double_counted": int(gst_double),
            "readmission_30d": int(visit_type == "Admission" and rng.random() < a["readm"]),
            "doctor_id": f"D{rng.integers(1, 121):03d}",
        })
raw = pd.DataFrame(rows).sort_values("visit_date").reset_index(drop=True)
# inject duplicates and missing values like real extracts
dup = raw.sample(400, random_state=SEED)
raw = pd.concat([raw, dup], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
for col, frac in [("department", 0.015), ("diagnosis_text", 0.01), ("sex", 0.008)]:
    idx = rng.choice(raw.index, size=int(frac * len(raw)), replace=False)
    raw.loc[idx, col] = np.nan
raw.to_csv(DATA / "hospital_visits_raw_synthetic.csv", index=False)
print(f"Raw synthetic visits: {len(raw):,}  patients: {raw.patient_id.nunique():,}")

# ---------------- 2. Clean, with audit ----------------
audit = {}
df = raw.copy()
audit["raw_rows"] = len(df)
before = len(df); df = df.drop_duplicates(); audit["exact_duplicates_removed"] = before - len(df)
df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")
audit["invalid_dates_removed"] = int(df["visit_date"].isna().sum()); df = df.dropna(subset=["visit_date"])

def parse_age(v):
    v = str(v).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", v):      # DOB entered in age field
        return (SNAPSHOT - pd.Timestamp(v)).days / 365.25, True
    try:
        return float(v), False
    except ValueError:
        return np.nan, False
parsed = df["age_raw"].map(parse_age)
df["age_years"] = [p[0] for p in parsed]; audit["age_as_dob_fixed"] = int(sum(p[1] for p in parsed))
audit["implausible_ages_set_missing"] = int(((df.age_years < 0) | (df.age_years > 110)).sum())
df.loc[(df.age_years < 0) | (df.age_years > 110), "age_years"] = np.nan
df["age_years"] = df.groupby("patient_id")["age_years"].transform(lambda s: s.fillna(s.median()))

canon = {}
for standard, variants in diagnosis_variants.items():
    for v in variants:
        canon[v.lower().strip()] = standard
df["diagnosis_clean"] = df["diagnosis_text"].astype(str).str.lower().str.strip().map(canon)
audit["diagnosis_variants_mapped"] = int(df["diagnosis_clean"].notna().sum())
audit["diagnosis_unmapped_or_missing"] = int(df["diagnosis_clean"].isna().sum())
df["diagnosis_clean"] = df["diagnosis_clean"].fillna("Other")
df["department"] = df["department"].fillna(df["diagnosis_clean"].map(dept_of))
df["sex"] = df["sex"].fillna("Unknown")
# remove one GST layer where GST was counted twice; then strip GST for net revenue
audit["gst_double_corrected"] = int(df["gst_double_counted"].sum())
df["net_amount_inr"] = np.where(df["gst_double_counted"] == 1,
                                df["billed_amount_inr"] / 1.18 / 1.18,
                                df["billed_amount_inr"] / 1.18)
audit["revenue_overstatement_removed_inr"] = round(float(df["billed_amount_inr"].sum() - df["net_amount_inr"].sum() * 1.18), 2)
audit["clean_rows"] = len(df)
df.to_csv(DATA / "hospital_visits_clean_synthetic.csv", index=False)
print(audit)

# ---------------- 3. Behavioural features per patient ----------------
def build_features(d, snapshot):
    g = d.groupby("patient_id")
    f = pd.DataFrame({
        "frequency": g.size(),
        "recency_days": (snapshot - g["visit_date"].max()).dt.days,
        "tenure_days": (g["visit_date"].max() - g["visit_date"].min()).dt.days + 1,
        "total_value_inr": g["net_amount_inr"].sum(),
        "avg_bill_inr": g["net_amount_inr"].mean(),
        "admissions": g.apply(lambda x: (x.visit_type == "Admission").sum()),
        "lab_share": g.apply(lambda x: (x.visit_type == "Lab").mean()),
        "avg_los": g.apply(lambda x: x.loc[x.visit_type == "Admission", "length_of_stay_days"].mean()
                           if (x.visit_type == "Admission").any() else 0),
        "readmissions": g["readmission_30d"].sum(),
        "dept_diversity": g["department"].nunique(),
        "hospital_loyalty": g.apply(lambda x: x.hospital.value_counts(normalize=True).iloc[0]),
        "chronic_share": g.apply(lambda x: x.diagnosis_clean.isin(
            ["Diabetes", "Hypertension", "Cardiac", "Respiratory"]).mean()),
        "age_years": g["age_years"].median(),
    })
    f["admission_rate"] = f["admissions"] / f["frequency"]
    f["readmission_rate"] = np.where(f["admissions"] > 0, f["readmissions"] / f["admissions"].clip(lower=1), 0)
    mid = START + pd.Timedelta(days=365)
    first = d[d.visit_date < mid].groupby("patient_id").size()
    second = d[d.visit_date >= mid].groupby("patient_id").size()
    f["growth_ratio"] = ((second.reindex(f.index).fillna(0) + 1) / (first.reindex(f.index).fillna(0) + 1))
    monthly = d.assign(m=d.visit_date.dt.month).groupby(["patient_id", "m"]).size().unstack(fill_value=0)
    f["seasonality_peak_share"] = (monthly.max(axis=1) / monthly.sum(axis=1)).reindex(f.index)
    return f.fillna(0)

feat = build_features(df, SNAPSHOT)
feat.to_csv(DATA / "patient_features.csv")
print(feat.describe().T.round(2))

# ---------------- 4. RFM-style scoring (alternative) ----------------
def quintile(s, ascending=True):
    ranks = s.rank(method="first", ascending=ascending)
    return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm = pd.DataFrame(index=feat.index)
rfm["R"] = quintile(feat["recency_days"], ascending=False)
rfm["F"] = quintile(feat["frequency"])
rfm["M"] = quintile(feat["total_value_inr"])
rfm["rfm_score"] = rfm[["R", "F", "M"]].sum(axis=1)
def rfm_segment(r):
    if r.R >= 4 and r.F >= 4 and r.M >= 4: return "Champions"
    if r.F >= 4 and r.M >= 3: return "Loyal regulars"
    if r.R >= 4 and r.F <= 2: return "New / occasional"
    if r.R <= 2 and r.M >= 4: return "At-risk high value"
    if r.R <= 2: return "Dormant"
    return "Core"
rfm["rfm_segment"] = rfm.apply(rfm_segment, axis=1)
print(rfm["rfm_segment"].value_counts(normalize=True).round(3))

# ---------------- 5. K-means on scaled features ----------------
FEATURES = ["frequency", "recency_days", "total_value_inr", "avg_bill_inr", "admission_rate",
            "lab_share", "avg_los", "readmission_rate", "dept_diversity", "chronic_share",
            "growth_ratio", "seasonality_peak_share", "age_years"]
X = feat[FEATURES].copy()
for c in ["frequency", "total_value_inr", "avg_bill_inr", "recency_days"]:
    X[c] = np.log1p(X[c])                       # tame right skew
X = X.clip(lower=X.quantile(0.005), upper=X.quantile(0.995), axis=1)  # winsorise outliers
scaler = StandardScaler(); Xs = scaler.fit_transform(X)
scan = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Xs)
    sizes = pd.Series(km.labels_).value_counts(normalize=True)
    scan.append({"k": k, "inertia": float(km.inertia_),
                 "silhouette": float(silhouette_score(Xs, km.labels_, sample_size=3000, random_state=SEED)),
                 "min_segment_share": float(sizes.min())})
scan = pd.DataFrame(scan); print(scan.round(3))
eligible = scan[(scan.k >= 4) & (scan.min_segment_share >= 0.05)]
chosen_k = int(eligible.loc[eligible.silhouette.idxmax(), "k"])
km = KMeans(n_clusters=chosen_k, n_init=50, random_state=SEED).fit(Xs)
feat["cluster"] = km.labels_
print("Chosen k:", chosen_k)

# ---------------- 6. Profile and name segments ----------------
profile = feat.groupby("cluster").agg(
    patients=("frequency", "size"), avg_frequency=("frequency", "mean"),
    median_recency=("recency_days", "median"), total_revenue=("total_value_inr", "sum"),
    avg_value=("total_value_inr", "mean"), avg_bill=("avg_bill_inr", "mean"),
    admission_rate=("admission_rate", "mean"), avg_los=("avg_los", "mean"),
    readmission_rate=("readmission_rate", "mean"), chronic_share=("chronic_share", "mean"),
    lab_share=("lab_share", "mean"), growth=("growth_ratio", "mean"),
    avg_age=("age_years", "mean"), dept_diversity=("dept_diversity", "mean")).round(3)
profile["patient_share"] = (profile.patients / profile.patients.sum()).round(4)
profile["revenue_share"] = (profile.total_revenue / profile.total_revenue.sum()).round(4)
# bed-days share as occupancy proxy
bed = df[df.visit_type == "Admission"].merge(feat[["cluster"]], left_on="patient_id", right_index=True)
profile["bed_day_share"] = (bed.groupby("cluster")["length_of_stay_days"].sum()
                            / bed["length_of_stay_days"].sum()).reindex(profile.index).fillna(0).round(4)

def name_segment(row, taken):
    cands = []
    if row.admission_rate > 0.18 and row.avg_bill > 6000: cands.append("High-Acuity Inpatients")
    if row.chronic_share > 0.55 and row.avg_frequency > 9: cands.append("Chronic Care Regulars")
    if row.lab_share > 0.32 and row.admission_rate < 0.06: cands.append("Preventive & Lab-Led")
    if row.avg_frequency >= 7 and row.median_recency < 120: cands.append("Loyal Family Regulars")
    if row.median_recency > 200 and row.avg_frequency < 5: cands.append("Dormant Occasionals")
    if row.growth > 1.25: cands.append("Growing Engagers")
    cands += ["Core Clinic Users", "Steady Attenders", "Mixed-Need Patients",
              "Value-Conscious Visitors", "Episodic Care Seekers"]
    for c in cands:
        if c not in taken:
            return c
    return cands[0]
taken, names_map = set(), {}
for cl in profile.sort_values("avg_value", ascending=False).index:
    nm = name_segment(profile.loc[cl], taken); taken.add(nm); names_map[cl] = nm
profile["segment_name"] = [names_map[c] for c in profile.index]
feat["segment"] = feat["cluster"].map(names_map)
profile.to_csv(DATA / "segment_profile_table.csv")
feat.to_csv(DATA / "patient_segments.csv")
print(profile[["segment_name", "patients", "patient_share", "revenue_share",
               "avg_frequency", "readmission_rate"]])

# RFM vs k-means agreement
agree = pd.crosstab(rfm["rfm_segment"], feat["segment"], normalize="index").round(3)
agree.to_csv(DATA / "rfm_vs_kmeans_crosstab.csv")

# ---------------- 7. Stability / migration across two periods ----------------
mid = START + pd.Timedelta(days=365)
def period_assign(d, snap):
    f = build_features(d, snap)
    Xp = f[FEATURES].copy()
    for c in ["frequency", "total_value_inr", "avg_bill_inr", "recency_days"]:
        Xp[c] = np.log1p(Xp[c])
    Xp = Xp.clip(lower=X.quantile(0.005), upper=X.quantile(0.995), axis=1)
    labels = km.predict(scaler.transform(Xp))
    return pd.Series(labels, index=f.index).map(names_map)
p1 = period_assign(df[df.visit_date < mid], mid - pd.Timedelta(days=1))
p2 = period_assign(df[df.visit_date >= mid], SNAPSHOT)
both = pd.concat([p1.rename("period1"), p2.rename("period2")], axis=1).dropna()
migration = pd.crosstab(both.period1, both.period2, normalize="index").round(3)
migration.to_csv(DATA / "segment_migration_matrix.csv")
stability = float((both.period1 == both.period2).mean())
print(f"Patients in both periods: {len(both):,}  same segment: {stability:.1%}")

# ---------------- 8. Charts ----------------
def save(fig, name):
    fig.tight_layout(); fig.savefig(CHARTS / name, dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(scan.k, scan.inertia, "o-"); ax.axvline(chosen_k, ls="--", c="red")
ax.set(title="Elbow method", xlabel="k", ylabel="Inertia"); save(fig, "01_elbow.png")
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(scan.k, scan.silhouette, "o-"); ax.axvline(chosen_k, ls="--", c="red")
ax.set(title="Silhouette score by k", xlabel="k", ylabel="Silhouette"); save(fig, "02_silhouette.png")
for i, col in enumerate(["frequency", "total_value_inr", "recency_days", "avg_bill_inr"]):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(np.log1p(feat[col]), bins=40, ax=ax)
    ax.set(title=f"Distribution of log1p({col}) - skew handled by log transform")
    save(fig, f"0{3+i}_dist_{col}.png")
order = profile.sort_values("patient_share", ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(order))
ax.bar(x - .2, order.patient_share * 100, .4, label="Patients %")
ax.bar(x + .2, order.revenue_share * 100, .4, label="Revenue %")
ax.set_xticks(x, order.segment_name, rotation=25, ha="right"); ax.legend()
ax.set(title="Segment size vs revenue share (%)"); save(fig, "07_size_vs_revenue.png")
for i, col in enumerate(["avg_frequency", "readmission_rate", "avg_los", "chronic_share", "bed_day_share"]):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(x=order.segment_name, y=order[col] * (100 if "rate" in col or "share" in col else 1), ax=ax)
    ax.tick_params(axis="x", rotation=25); ax.set(title=f"{col} by segment")
    save(fig, f"{8+i:02d}_{col}_by_segment.png")
fig, ax = plt.subplots(figsize=(9, 6))
sns.heatmap(migration * 100, annot=True, fmt=".0f", cmap="Blues", ax=ax)
ax.set(title="Segment migration Period 1 -> Period 2 (% of row)")
save(fig, "13_segment_migration_heatmap.png")
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.heatmap(agree * 100, annot=True, fmt=".0f", cmap="Greens", ax=ax)
ax.set(title="RFM segment -> k-means segment (% of RFM row)")
save(fig, "14_rfm_vs_kmeans.png")
monthly = df.set_index("visit_date").resample("M").size()
fig, ax = plt.subplots(figsize=(10, 4.5)); monthly.plot(ax=ax)
ax.set(title="Monthly visit volume (seasonality)", ylabel="Visits"); save(fig, "15_monthly_volume.png")
fig, ax = plt.subplots(figsize=(9, 5))
sns.countplot(data=df, x="diagnosis_clean", order=df.diagnosis_clean.value_counts().index, ax=ax)
ax.tick_params(axis="x", rotation=30); ax.set(title="Visits by cleaned diagnosis group")
save(fig, "16_diagnosis_mix.png")

# ---------------- 9. Results ----------------
results = {
    "synthetic": True, "seed": SEED, "audit": {k: (int(v) if isinstance(v, (int, np.integer)) else v)
                                               for k, v in audit.items()},
    "patients": int(feat.shape[0]), "visits_clean": int(len(df)),
    "hospitals": hospitals, "total_net_revenue_inr": round(float(df.net_amount_inr.sum()), 2),
    "scan": scan.round(4).to_dict("records"), "chosen_k": chosen_k,
    "silhouette_chosen": float(scan.loc[scan.k == chosen_k, "silhouette"].iloc[0]),
    "segments": profile.reset_index().to_dict("records"),
    "rfm_sizes": rfm.rfm_segment.value_counts(normalize=True).round(4).to_dict(),
    "migration_stability": round(stability, 4), "patients_both_periods": int(len(both)),
    "feature_medians": feat[FEATURES].median().round(3).to_dict(),
    "diagnosis_mix": df.diagnosis_clean.value_counts(normalize=True).round(4).to_dict(),
    "visit_type_mix": df.visit_type.value_counts(normalize=True).round(4).to_dict(),
}
(BASE / "results.json").write_text(json.dumps(results, indent=2, default=str))
print(json.dumps({k: results[k] for k in ["patients", "visits_clean", "chosen_k",
                                          "silhouette_chosen", "migration_stability"]}, indent=2))
print("Done. Charts:", len(list(CHARTS.glob('*.png'))))
