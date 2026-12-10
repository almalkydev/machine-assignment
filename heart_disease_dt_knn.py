"""
Comparative Study of Decision Tree (Entropy) and K-Nearest Neighbour (KNN)
on the Multi-Hospital UCI Heart Disease Dataset (920 Raw / 918 Unique Records).

Module   : COMP 30043.1 - Machine Intelligence Systems (Fall 2026, CW2 Assignment)
Student  : Ahmed Moammed Almalki (ID: 22F23034, Session-A)
Faculty  : Dhanalakshmi Venugopal, Department of Computing, Middle East College
GitHub   : https://github.com/almalkydev/machine-assignment
Dataset  : UCI Machine Learning Repository (ID 45: Cleveland, Hungarian,
           Switzerland, and VA Long Beach Heart Disease cohorts).
"""

import json
import os
import time
import warnings

# Prevent loky physical-core detection warning on Windows environments
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for clean high-DPI PNG export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# ---------------------------------------------------------------------------
# 0. Global Plot Styling and Directory Setup
# ---------------------------------------------------------------------------
os.makedirs("figures", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

NAVY = "#1B365D"
TEAL = "#00798C"
CRIMSON = "#C83E4D"
AMBER = "#D9822B"
SLATE = "#4A5568"
LIGHT_BG = "#F7FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#CBD5E0",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# ---------------------------------------------------------------------------
# 1. Load and Combine the Four Official UCI Heart Disease Cohorts
# ---------------------------------------------------------------------------
print("=" * 78)
print("STEP 1: DATA INGESTION & INITIAL INSPECTION (UCI HEART DISEASE - 4 COHORTS)")
print("=" * 78)

RAW_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

COHORT_FILES = [
    ("Cleveland", "data/processed.cleveland.data"),
    ("Hungarian", "data/processed.hungarian.data"),
    ("Switzerland", "data/processed.switzerland.data"),
    ("VA Long Beach", "data/processed.va.data"),
]

cohort_frames = []
for cohort_name, file_path in COHORT_FILES:
    part = pd.read_csv(file_path, header=None, names=RAW_COLS, na_values="?")
    part["cohort"] = cohort_name
    cohort_frames.append(part)

raw_df = pd.concat(cohort_frames, ignore_index=True)

# Map integer UCI codes to clinically interpretable labels per UCI documentation
raw_df["sex"] = raw_df["sex"].map({1.0: "Male", 0.0: "Female"})
raw_df["cp"] = raw_df["cp"].map({
    1.0: "Typical_Angina",
    2.0: "Atypical_Angina",
    3.0: "Non_Anginal",
    4.0: "Asymptomatic",
})
raw_df["fbs"] = raw_df["fbs"].map({1.0: "High_FBS", 0.0: "Normal_FBS"})
raw_df["restecg"] = raw_df["restecg"].map({
    0.0: "Normal",
    1.0: "ST_T_Abnormality",
    2.0: "LV_Hypertrophy",
})
raw_df["exang"] = raw_df["exang"].map({1.0: "Yes", 0.0: "No"})
raw_df["slope"] = raw_df["slope"].map({
    1.0: "Upsloping",
    2.0: "Flat",
    3.0: "Downsloping",
})
# Binarize target: angiographic narrowing > 50% (num in {1, 2, 3, 4}) -> Yes
raw_df["HeartDisease"] = (raw_df["num"] > 0).map({True: "Yes", False: "No"})

# Save combined readable dataset for reproducibility and GitHub upload
raw_df.drop(columns=["num"]).to_csv("data/uci_heart_disease_combined.csv", index=False)

print(f"Combined raw dataset shape : {raw_df.shape[0]} rows x {len(RAW_COLS)} clinical columns")
print("Cohort breakdown:")
for cname, cnt in raw_df["cohort"].value_counts().items():
    print(f"  - {cname:15s}: {cnt} records")

# Audit explicit nulls ('?') and physiologically impossible zeros
print("\nRaw Missing Value Audit (explicit '?' entries):")
raw_nulls = raw_df[RAW_COLS[:-1]].isna().sum()
raw_null_pct = (raw_nulls / len(raw_df) * 100).round(2)
for col in RAW_COLS[:-1]:
    print(f"  - {col:10s}: {raw_nulls[col]:3d} missing ({raw_null_pct[col]:5.2f}%)")

zero_chol = int((raw_df["chol"] == 0).sum())
zero_bp = int((raw_df["trestbps"] == 0).sum())
print(f"\nPhysiologically impossible zeros detected:")
print(f"  - chol == 0     : {zero_chol} records (unrecorded values coded as 0)")
print(f"  - trestbps == 0 : {zero_bp} record  (impossible resting blood pressure)")

# ---------------------------------------------------------------------------
# 2. Data Cleaning, Deduplication, and Leak-Free Preprocessing
# ---------------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 2: DATA CLEANING, OUTLIER HANDLING (IQR), ENCODING & SCALING")
print("=" * 78)

# Keep cohort column separately for EDA visualization, exclude from model inputs
df = raw_df.drop(columns=["num", "ca", "thal"]).copy()
# Reason for dropping ca (66.41% null) and thal (52.83% null):
# Over half of all multi-hospital records lack these specialized tests.

# Replace biologically impossible zeros in chol and trestbps with NaN
df.loc[df["chol"] == 0, "chol"] = np.nan
df.loc[df["trestbps"] == 0, "trestbps"] = np.nan

# Check and remove exact clinical duplicates (ignoring cohort label)
feature_target_cols = [c for c in df.columns if c != "cohort"]
dup_count = int(df.duplicated(subset=feature_target_cols).sum())
df = df.drop_duplicates(subset=feature_target_cols).reset_index(drop=True)
print(f"Dropped high-missingness columns (>50% null): 'ca' (66.41%), 'thal' (52.83%)")
print(f"Removed exact duplicate patient records     : {dup_count}")
print(f"Cleaned modeling dataset shape              : {df.shape[0]} rows x 11 features + 1 target")

class_counts = df["HeartDisease"].value_counts()
class_pcts = (class_counts / len(df) * 100).round(2)
print(f"Target class balance -> Yes: {class_counts['Yes']} ({class_pcts['Yes']}%), "
      f"No: {class_counts['No']} ({class_pcts['No']}%)")

# --- Figure 1: Missingness Audit & Cohort / Class Balance ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)

# Left panel: Total effective missingness (explicit '?' + impossible zeros)
eff_missing = raw_df[RAW_COLS[:-1]].copy()
eff_missing.loc[eff_missing["chol"] == 0, "chol"] = np.nan
eff_missing.loc[eff_missing["trestbps"] == 0, "trestbps"] = np.nan
miss_pct = (eff_missing.isna().mean() * 100).sort_values(ascending=True)
bar_colors = [
    CRIMSON if p > 50 else (AMBER if p > 15 else TEAL)
    for p in miss_pct.values
]
bars = axes[0].barh(miss_pct.index, miss_pct.values, color=bar_colors, edgecolor="white", height=0.68)
axes[0].axvline(50, color=CRIMSON, linestyle="--", linewidth=1.2, label="50% drop threshold")
axes[0].set_xlabel("Effective Missingness (% of 920 Records)")
axes[0].set_title("(a) Missing Values Including Invalid Zeros")
axes[0].set_xlim(0, 78)
axes[0].grid(axis="x", alpha=0.6)
for bar, val in zip(bars, miss_pct.values):
    if val > 0:
        axes[0].text(val + 1.0, bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f}%", va="center", fontsize=8.5, color="#1A202C")
axes[0].legend(loc="lower right", frameon=True, fontsize=8.5)

# Right panel: Class distribution across the 4 clinical cohorts (918 unique rows)
cohort_ct = pd.crosstab(df["cohort"], df["HeartDisease"])[["No", "Yes"]]
cohort_order = ["Cleveland", "Hungarian", "VA Long Beach", "Switzerland"]
cohort_ct = cohort_ct.loc[cohort_order]
x_pos = np.arange(len(cohort_order))
w = 0.36
b1 = axes[1].bar(x_pos - w / 2, cohort_ct["No"], width=w, color=TEAL, label="No Heart Disease (n=410)")
b2 = axes[1].bar(x_pos + w / 2, cohort_ct["Yes"], width=w, color=NAVY, label="Heart Disease (n=508)")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(cohort_order, fontsize=9)
axes[1].set_ylabel("Number of Unique Patients")
axes[1].set_title("(b) Target Class Balance Across Four UCI Cohorts")
axes[1].set_ylim(0, 215)
axes[1].grid(axis="y", alpha=0.6)
for bars_grp in (b1, b2):
    for b in bars_grp:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 3, f"{int(h)}",
                     ha="center", va="bottom", fontsize=8.5)
axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)

plt.tight_layout(pad=1.6)
plt.savefig("figures/fig1_preprocessing_eda.png", dpi=300, bbox_inches="tight")
plt.close()

# Define feature groups
NUM_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BIN_COLS = ["sex", "fbs", "exang"]
NOM_COLS = ["cp", "restecg", "slope"]

# Record pre-capping numeric series for Figure 2 boxplot visualization
pre_cap_numeric = df[NUM_COLS].copy()

# Train-test split (80/20 stratified) BEFORE fitting imputers, IQR bounds, or scalers
X = df.drop(columns=["HeartDisease", "cohort"]).copy()
target_encoder = LabelEncoder()
y = target_encoder.fit_transform(df["HeartDisease"])  # No=0, Yes=1

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nStratified 80/20 Split -> Train: {len(X_train)} records, Test: {len(X_test)} records")

# 2a. Missing Value Imputation (fitted strictly on training split)
train_medians = {}
for col in NUM_COLS:
    med = float(X_train[col].median())
    train_medians[col] = med
    X_train[col] = X_train[col].fillna(med)
    X_test[col] = X_test[col].fillna(med)

train_modes = {}
for col in BIN_COLS + ["cp", "restecg"]:
    mode_val = X_train[col].mode()[0]
    train_modes[col] = mode_val
    X_train[col] = X_train[col].fillna(mode_val)
    X_test[col] = X_test[col].fillna(mode_val)

# Preserve high structural missingness in ST slope (33.6%) as its own category
X_train["slope"] = X_train["slope"].fillna("Not_Recorded")
X_test["slope"] = X_test["slope"].fillna("Not_Recorded")

print("Imputation completed (training medians/modes applied to test split; "
      "'slope' nulls coded as 'Not_Recorded').")
print(f"Remaining nulls -> Train: {int(X_train.isna().sum().sum())}, "
      f"Test: {int(X_test.isna().sum().sum())}")

# 2b. Outlier Detection & Handling via 1.5 x IQR Winsorization (fitted on train)
print("\nIQR Outlier Audit (1.5 x IQR Bounds Fitted on Training Split):")
iqr_summary = {}
post_cap_full = pd.concat([X_train[NUM_COLS], X_test[NUM_COLS]], axis=0).sort_index()
for col in NUM_COLS:
    q1 = float(X_train[col].quantile(0.25))
    q3 = float(X_train[col].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    n_train_out = int(((X_train[col] < lower) | (X_train[col] > upper)).sum())
    n_test_out = int(((X_test[col] < lower) | (X_test[col] > upper)).sum())
    n_raw_out = int(((pre_cap_numeric[col].dropna() < lower) |
                     (pre_cap_numeric[col].dropna() > upper)).sum())
    X_train[col] = X_train[col].clip(lower, upper)
    X_test[col] = X_test[col].clip(lower, upper)
    iqr_summary[col] = {
        "q1": round(q1, 2), "q3": round(q3, 2), "iqr": round(iqr, 2),
        "lower": round(lower, 2), "upper": round(upper, 2),
        "train_capped": n_train_out, "test_capped": n_test_out,
        "total_capped": n_train_out + n_test_out,
    }
    print(f"  - {col:9s}: Q1={q1:6.2f}, Q3={q3:6.2f}, IQR={iqr:5.2f}, "
          f"Fence=[{lower:6.2f}, {upper:6.2f}], Capped={n_train_out + n_test_out:2d} "
          f"(Train={n_train_out}, Test={n_test_out})")

post_cap_numeric = pd.concat([X_train[NUM_COLS], X_test[NUM_COLS]], axis=0).sort_index()

# --- Figure 2: Before vs After IQR Winsorization Boxplots ---
fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.4), dpi=300)
col_labels = {
    "age": "Age (years)",
    "trestbps": "Resting BP (mm Hg)",
    "chol": "Cholesterol (mg/dL)",
    "thalach": "Max Heart Rate (bpm)",
    "oldpeak": "ST Depression (oldpeak)",
}
for idx, col in enumerate(NUM_COLS):
    # Top row: Before IQR capping (post invalid-zero cleaning)
    ax_top = axes[0, idx]
    bp1 = ax_top.boxplot(
        pre_cap_numeric[col].dropna(),
        patch_artist=True,
        widths=0.45,
        flierprops=dict(marker="o", markerfacecolor=CRIMSON, markersize=4.5, alpha=0.75, markeredgecolor="none"),
        boxprops=dict(facecolor="#EBF8FF", color=NAVY, linewidth=1.1),
        medianprops=dict(color=CRIMSON, linewidth=1.6),
        whiskerprops=dict(color=NAVY),
        capprops=dict(color=NAVY),
    )
    ax_top.set_title(col_labels[col], fontsize=9.5)
    ax_top.set_xticks([])
    ax_top.grid(axis="y", alpha=0.5)
    if idx == 0:
        ax_top.set_ylabel("Before IQR Capping", fontweight="bold", color=CRIMSON)
    ax_top.text(
        0.5, 0.04, f"Capped: {iqr_summary[col]['total_capped']}",
        transform=ax_top.transAxes, ha="center", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF5F5", edgecolor=CRIMSON, alpha=0.9),
    )

    # Bottom row: After IQR capping
    ax_bot = axes[1, idx]
    ax_bot.boxplot(
        post_cap_numeric[col],
        patch_artist=True,
        widths=0.45,
        flierprops=dict(marker="o", markerfacecolor=TEAL, markersize=4, alpha=0.7),
        boxprops=dict(facecolor="#E6FFFA", color=TEAL, linewidth=1.1),
        medianprops=dict(color=NAVY, linewidth=1.6),
        whiskerprops=dict(color=TEAL),
        capprops=dict(color=TEAL),
    )
    ax_bot.set_xticks([])
    ax_bot.grid(axis="y", alpha=0.5)
    if idx == 0:
        ax_bot.set_ylabel("After IQR Capping", fontweight="bold", color=TEAL)
    ax_bot.text(
        0.5, 0.04, f"[{iqr_summary[col]['lower']:.1f}, {iqr_summary[col]['upper']:.1f}]",
        transform=ax_bot.transAxes, ha="center", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#E6FFFA", edgecolor=TEAL, alpha=0.9),
    )

fig.suptitle("Continuous Clinical Features: Before vs. After 1.5 x IQR Outlier Capping",
             fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout(pad=1.0)
plt.savefig("figures/fig2_boxplots_iqr.png", dpi=300, bbox_inches="tight")
plt.close()

# 2c. Categorical Encoding:
#     - LabelEncoder for binary features (sex, fbs, exang)
#     - One-Hot Encoding for multi-class nominal features (cp, restecg, slope)
#       so Euclidean distance in KNN is not distorted by arbitrary integer order.
label_mappings = {}
for col in BIN_COLS:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col])
    X_test[col] = le.transform(X_test[col])
    label_mappings[col] = {cls: int(code) for cls, code in zip(le.classes_, le.transform(le.classes_))}

X_train_enc = pd.get_dummies(X_train, columns=NOM_COLS, drop_first=False, dtype=int)
X_test_enc = pd.get_dummies(X_test, columns=NOM_COLS, drop_first=False, dtype=int)
X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

print(f"\nBinary Label Encoding mappings : {label_mappings}")
print(f"Encoded feature matrix shape   : Train={X_train_enc.shape}, Test={X_test_enc.shape}")

# 2d. Feature Scaling (Z-score Standardization) for KNN, fitted strictly on X_train_enc
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_enc)
X_test_scaled = scaler.transform(X_test_enc)
print("StandardScaler fitted on training split (mean=0, std=1) for distance-based KNN.")

# ---------------------------------------------------------------------------
# 3. Model 1: Decision Tree Classifier (Criterion = Entropy / Info Gain)
# ---------------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 3: DECISION TREE CLASSIFIER (ENTROPY / INFORMATION GAIN)")
print("=" * 78)

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Evaluate multi-level max_depth from 2 to 12 (excluding depth=1 stumps that
# split on only one feature and ignore all other physiological predictors)
depth_range = list(range(2, 13))
dt_train_accs, dt_cv_accs, dt_cv_stds, dt_test_accs = [], [], [], []
for d in depth_range:
    dt_temp = DecisionTreeClassifier(
        criterion="entropy", max_depth=d, min_samples_leaf=5, random_state=42
    )
    scores = cross_val_score(dt_temp, X_train_enc, y_train, cv=cv, scoring="accuracy")
    dt_temp.fit(X_train_enc, y_train)
    dt_train_accs.append(accuracy_score(y_train, dt_temp.predict(X_train_enc)))
    dt_cv_accs.append(float(scores.mean()))
    dt_cv_stds.append(float(scores.std()))
    dt_test_accs.append(accuracy_score(y_test, dt_temp.predict(X_test_enc)))

best_depth = depth_range[int(np.argmax(dt_cv_accs))]
print("10-Fold Stratified CV sweep over max_depth (min_samples_leaf=5):")
for d, tr, cvm, cvs, te in zip(depth_range, dt_train_accs, dt_cv_accs, dt_cv_stds, dt_test_accs):
    marker = " <-- Selected (Peak CV)" if d == best_depth else ""
    print(f"  max_depth={d:2d} | Train={tr:.4f} | 10-Fold CV={cvm:.4f} (+/- {cvs:.4f}) | Test={te:.4f}{marker}")

# Also train an unpruned reference tree to demonstrate overfitting quantitatively
dt_unpruned = DecisionTreeClassifier(criterion="entropy", max_depth=None, random_state=42)
dt_unpruned_cv = cross_val_score(dt_unpruned, X_train_enc, y_train, cv=cv, scoring="accuracy")
dt_unpruned.fit(X_train_enc, y_train)
dt_unpruned_pred = dt_unpruned.predict(X_test_enc)
print(f"\nUnpruned Baseline DT (max_depth=None, leaves={dt_unpruned.get_n_leaves()}, depth={dt_unpruned.get_depth()}):")
print(f"  Train Acc={accuracy_score(y_train, dt_unpruned.predict(X_train_enc)):.4f} | "
      f"CV Acc={dt_unpruned_cv.mean():.4f} | Test Acc={accuracy_score(y_test, dt_unpruned_pred):.4f} "
      f"(Severe Overfitting!)")

# Fit final tuned Decision Tree and time training + inference
t0 = time.perf_counter()
dt_model = DecisionTreeClassifier(
    criterion="entropy", max_depth=best_depth, min_samples_leaf=5, random_state=42
)
dt_model.fit(X_train_enc, y_train)
dt_train_ms = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
dt_pred = dt_model.predict(X_test_enc)
dt_pred_ms = (time.perf_counter() - t0) * 1000.0
dt_prob = dt_model.predict_proba(X_test_enc)[:, 1]

dt_cm = confusion_matrix(y_test, dt_pred)
dt_tn, dt_fp, dt_fn, dt_tp = dt_cm.ravel()
dt_metrics = {
    "max_depth": best_depth,
    "n_leaves": int(dt_model.get_n_leaves()),
    "root_feature": X_train_enc.columns[dt_model.tree_.feature[0]],
    "root_threshold": round(float(dt_model.tree_.threshold[0]), 4),
    "root_entropy": round(float(dt_model.tree_.impurity[0]), 4),
    "train_acc": round(float(accuracy_score(y_train, dt_model.predict(X_train_enc))), 4),
    "cv_acc_mean": round(float(dt_cv_accs[depth_range.index(best_depth)]), 4),
    "cv_acc_std": round(float(dt_cv_stds[depth_range.index(best_depth)]), 4),
    "test_acc": round(float(accuracy_score(y_test, dt_pred)), 4),
    "precision": round(float(precision_score(y_test, dt_pred)), 4),
    "recall": round(float(recall_score(y_test, dt_pred)), 4),
    "specificity": round(float(dt_tn / (dt_tn + dt_fp)), 4),
    "f1": round(float(f1_score(y_test, dt_pred)), 4),
    "roc_auc": round(float(roc_auc_score(y_test, dt_prob)), 4),
    "mcc": round(float(matthews_corrcoef(y_test, dt_pred)), 4),
    "cm": {"tn": int(dt_tn), "fp": int(dt_fp), "fn": int(dt_fn), "tp": int(dt_tp)},
    "train_ms": round(dt_train_ms, 3),
    "pred_ms": round(dt_pred_ms, 3),
}

# Calculate explicit root-node Information Gain for clear reporting
root_imp = dt_model.tree_.impurity[0]
left_idx = dt_model.tree_.children_left[0]
right_idx = dt_model.tree_.children_right[0]
n_total = dt_model.tree_.n_node_samples[0]
n_left = dt_model.tree_.n_node_samples[left_idx]
n_right = dt_model.tree_.n_node_samples[right_idx]
weighted_child_ent = (
    (n_left / n_total) * dt_model.tree_.impurity[left_idx]
    + (n_right / n_total) * dt_model.tree_.impurity[right_idx]
)
root_info_gain = root_imp - weighted_child_ent
dt_metrics["root_info_gain"] = round(float(root_info_gain), 4)

print(f"\nTuned Entropy Decision Tree (max_depth={best_depth}, min_samples_leaf=5):")
print(f"  Root Node Split   : {dt_metrics['root_feature']} <= {dt_metrics['root_threshold']} "
      f"(Parent Entropy={dt_metrics['root_entropy']:.4f}, Info Gain={dt_metrics['root_info_gain']:.4f} bits)")
print(f"  Tree Structure    : Depth={dt_model.get_depth()}, Leaves={dt_model.get_n_leaves()}")
print(f"  Test Accuracy     : {dt_metrics['test_acc']*100:.2f}%")
print(f"  Precision         : {dt_metrics['precision']*100:.2f}%")
print(f"  Recall/Sensitivity: {dt_metrics['recall']*100:.2f}%")
print(f"  Specificity       : {dt_metrics['specificity']*100:.2f}%")
print(f"  F1-Score          : {dt_metrics['f1']*100:.2f}%")
print(f"  ROC-AUC           : {dt_metrics['roc_auc']:.4f} | MCC: {dt_metrics['mcc']:.4f}")
print(f"  Confusion Matrix  : TN={dt_tn}, FP={dt_fp}, FN={dt_fn}, TP={dt_tp}")
print(f"  Runtime           : Train={dt_train_ms:.3f} ms, Predict={dt_pred_ms:.3f} ms")

print("\nExtracted Decision Tree Rules:")
print(export_text(dt_model, feature_names=list(X_train_enc.columns), decimals=2))

# Top feature importances
feat_imp = pd.Series(dt_model.feature_importances_, index=X_train_enc.columns).sort_values(ascending=False)
print("Top Decision Tree Feature Importances (Entropy Gain Share):")
for fname, imp in feat_imp[feat_imp > 0].items():
    print(f"  - {fname:26s}: {imp:.4f}")

# --- Figure 3: Visual Decision Tree Plot ---
fig, ax = plt.subplots(figsize=(18, 9.2), dpi=300)
plot_tree(
    dt_model,
    feature_names=list(X_train_enc.columns),
    class_names=["No Disease", "Heart Disease"],
    filled=True,
    rounded=True,
    impurity=True,
    proportion=False,
    precision=2,
    fontsize=8,
    ax=ax,
)
ax.set_title(
    f"Entropy-Based Decision Tree Classifier (max_depth={best_depth}, min_samples_leaf=5, "
    f"Root Split: cp_Asymptomatic <= 0.50, IG={root_info_gain:.3f} bits)",
    fontsize=13,
    fontweight="bold",
    pad=12,
)
plt.tight_layout()
plt.savefig("figures/fig3_decision_tree.png", dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# 4. Model 2: K-Nearest Neighbour Classifier (k = 1 to 20, Scaled vs Unscaled)
# ---------------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 4: K-NEAREST NEIGHBOUR (KNN) CLASSIFIER - SCALING & k-TUNING (k=1..20)")
print("=" * 78)

k_values = list(range(1, 21))
knn_cv_scaled, knn_cv_stds = [], []
knn_test_scaled, knn_test_unscaled = [], []

for k in k_values:
    # Leak-free Pipeline: fit StandardScaler inside each CV fold
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k, metric="euclidean")),
    ])
    scores = cross_val_score(pipe, X_train_enc, y_train, cv=cv, scoring="accuracy")
    knn_cv_scaled.append(float(scores.mean()))
    knn_cv_stds.append(float(scores.std()))

    # Hold-out test accuracy (scaled vs unscaled)
    pipe.fit(X_train_enc, y_train)
    knn_test_scaled.append(accuracy_score(y_test, pipe.predict(X_test_enc)))

    knn_raw = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn_raw.fit(X_train_enc, y_train)
    knn_test_unscaled.append(accuracy_score(y_test, knn_raw.predict(X_test_enc)))

best_k = k_values[int(np.argmax(knn_cv_scaled))]
print("KNN Accuracy Sweep (Euclidean Distance, k = 1 to 20):")
for k, cvm, cvs, tes, teu in zip(k_values, knn_cv_scaled, knn_cv_stds, knn_test_scaled, knn_test_unscaled):
    marker = " <-- Optimal k (Peak CV)" if k == best_k else ""
    print(f"  k={k:2d} | 10-Fold CV(Scaled)={cvm:.4f} (+/- {cvs:.4f}) | "
          f"Test(Scaled)={tes:.4f} | Test(Unscaled)={teu:.4f}{marker}")

# Fit final Scaled KNN (k = best_k) and Unscaled KNN (k = best_k) for direct comparison
t0 = time.perf_counter()
knn_model = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
knn_model.fit(X_train_scaled, y_train)
knn_train_ms = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
knn_pred = knn_model.predict(X_test_scaled)
knn_pred_ms = (time.perf_counter() - t0) * 1000.0
knn_prob = knn_model.predict_proba(X_test_scaled)[:, 1]

knn_unscaled_model = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
knn_unscaled_model.fit(X_train_enc, y_train)
knn_unsc_pred = knn_unscaled_model.predict(X_test_enc)
knn_unsc_prob = knn_unscaled_model.predict_proba(X_test_enc)[:, 1]
u_tn, u_fp, u_fn, u_tp = confusion_matrix(y_test, knn_unsc_pred).ravel()

knn_cm = confusion_matrix(y_test, knn_pred)
knn_tn, knn_fp, knn_fn, knn_tp = knn_cm.ravel()
knn_metrics = {
    "best_k": best_k,
    "train_acc": round(float(accuracy_score(y_train, knn_model.predict(X_train_scaled))), 4),
    "cv_acc_mean": round(float(knn_cv_scaled[k_values.index(best_k)]), 4),
    "cv_acc_std": round(float(knn_cv_stds[k_values.index(best_k)]), 4),
    "test_acc": round(float(accuracy_score(y_test, knn_pred)), 4),
    "precision": round(float(precision_score(y_test, knn_pred)), 4),
    "recall": round(float(recall_score(y_test, knn_pred)), 4),
    "specificity": round(float(knn_tn / (knn_tn + knn_fp)), 4),
    "f1": round(float(f1_score(y_test, knn_pred)), 4),
    "roc_auc": round(float(roc_auc_score(y_test, knn_prob)), 4),
    "mcc": round(float(matthews_corrcoef(y_test, knn_pred)), 4),
    "cm": {"tn": int(knn_tn), "fp": int(knn_fp), "fn": int(knn_fn), "tp": int(knn_tp)},
    "train_ms": round(knn_train_ms, 3),
    "pred_ms": round(knn_pred_ms, 3),
    "unscaled_test_acc": round(float(accuracy_score(y_test, knn_unsc_pred)), 4),
    "unscaled_precision": round(float(precision_score(y_test, knn_unsc_pred)), 4),
    "unscaled_recall": round(float(recall_score(y_test, knn_unsc_pred)), 4),
    "unscaled_specificity": round(float(u_tn / (u_tn + u_fp)), 4),
    "unscaled_f1": round(float(f1_score(y_test, knn_unsc_pred)), 4),
    "unscaled_auc": round(float(roc_auc_score(y_test, knn_unsc_prob)), 4),
    "scaling_gain_pp": round(float((accuracy_score(y_test, knn_pred) - accuracy_score(y_test, knn_unsc_pred)) * 100), 2),
}

print(f"\nFinal Scaled KNN (k={best_k}, Euclidean Distance, StandardScaler):")
print(f"  Test Accuracy     : {knn_metrics['test_acc']*100:.2f}% "
      f"(vs. {knn_metrics['unscaled_test_acc']*100:.2f}% unscaled -> +{knn_metrics['scaling_gain_pp']:.2f} pp gain)")
print(f"  Precision         : {knn_metrics['precision']*100:.2f}%")
print(f"  Recall/Sensitivity: {knn_metrics['recall']*100:.2f}%")
print(f"  Specificity       : {knn_metrics['specificity']*100:.2f}%")
print(f"  F1-Score          : {knn_metrics['f1']*100:.2f}%")
print(f"  ROC-AUC           : {knn_metrics['roc_auc']:.4f} | MCC: {knn_metrics['mcc']:.4f}")
print(f"  Confusion Matrix  : TN={knn_tn}, FP={knn_fp}, FN={knn_fn}, TP={knn_tp}")
print(f"  Runtime           : Train={knn_train_ms:.3f} ms, Predict={knn_pred_ms:.3f} ms")

# --- Figure 4: KNN k-Tuning & Scaling Proof + DT Depth Overfitting Curve ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)

# Left panel: KNN k = 1..20 (Scaled CV, Scaled Test, Unscaled Test)
axes[0].plot(k_values, [v * 100 for v in knn_test_scaled], marker="o", color=NAVY,
             linewidth=2.2, markersize=5.5, label="Scaled KNN - Hold-out Test")
axes[0].plot(k_values, [v * 100 for v in knn_cv_scaled], marker="s", color=TEAL,
             linewidth=2.0, linestyle="--", markersize=4.8, label="Scaled KNN - 10-Fold CV")
axes[0].plot(k_values, [v * 100 for v in knn_test_unscaled], marker="^", color=CRIMSON,
             linewidth=1.8, linestyle=":", markersize=5, label="Unscaled KNN - Hold-out Test")
axes[0].axvline(best_k, color=AMBER, linestyle="-.", linewidth=1.4, label=f"Selected k = {best_k}")
axes[0].scatter([best_k], [knn_metrics["test_acc"] * 100], color=AMBER, edgecolor=NAVY,
                s=95, zorder=6, linewidth=1.4)
axes[0].annotate(
    f"k={best_k}\nTest: {knn_metrics['test_acc']*100:.2f}%\nCV: {knn_metrics['cv_acc_mean']*100:.2f}%",
    xy=(best_k, knn_metrics["test_acc"] * 100),
    xytext=(best_k - 6.8, knn_metrics["test_acc"] * 100 + 0.5),
    fontsize=8.5, fontweight="bold", color=NAVY,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEFCBF", edgecolor=AMBER),
    arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
)
axes[0].set_xlabel("Number of Neighbours (k)")
axes[0].set_ylabel("Classification Accuracy (%)")
axes[0].set_title("(a) KNN Accuracy vs. k (1 to 20) and Scaling Impact")
axes[0].set_xticks(range(1, 21))
axes[0].set_ylim(56, 89)
axes[0].grid(True, alpha=0.55)
axes[0].legend(loc="lower right", fontsize=8.2, frameon=True)

# Right panel: Decision Tree max_depth = 1..12 (Train vs CV vs Test)
axes[1].plot(depth_range, [v * 100 for v in dt_train_accs], marker="o", color=CRIMSON,
             linewidth=2.0, markersize=5, label="Training Accuracy")
axes[1].plot(depth_range, [v * 100 for v in dt_test_accs], marker="D", color=NAVY,
             linewidth=2.2, markersize=5.2, label="Hold-out Test Accuracy")
axes[1].plot(depth_range, [v * 100 for v in dt_cv_accs], marker="s", color=TEAL,
             linewidth=2.0, linestyle="--", markersize=4.8, label="10-Fold CV Accuracy")
axes[1].axvline(best_depth, color=AMBER, linestyle="-.", linewidth=1.4,
                label=f"Selected max_depth = {best_depth}")
axes[1].annotate(
    f"Optimal depth={best_depth}\nCV: {dt_metrics['cv_acc_mean']*100:.2f}%\nTest: {dt_metrics['test_acc']*100:.2f}%",
    xy=(best_depth, dt_metrics["test_acc"] * 100),
    xytext=(2.15, 85.2),
    fontsize=8.3, fontweight="bold", color=NAVY,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEFCBF", edgecolor=AMBER),
    arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
)
axes[1].set_xlabel("Maximum Tree Depth (max_depth)")
axes[1].set_ylabel("Classification Accuracy (%)")
axes[1].set_title("(b) Decision Tree Depth Tuning & Overfitting Control")
axes[1].set_xticks(depth_range)
axes[1].set_ylim(63, 92)
axes[1].grid(True, alpha=0.55)
axes[1].legend(loc="lower right", fontsize=8.0, frameon=True)

plt.tight_layout(pad=1.5)
plt.savefig("figures/fig4_knn_k_tuning_scaling.png", dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# 5. Comparative Evaluation: Confusion Matrices, ROC Curves & Summary Table
# ---------------------------------------------------------------------------
print("\n" + "=" * 78)
print("STEP 5: HEAD-TO-HEAD MODEL COMPARISON (HOLD-OUT TEST SET, n = 184)")
print("=" * 78)

comp_df = pd.DataFrame([
    {
        "Model": f"Decision Tree (Entropy, d={best_depth})",
        "CV Acc (%)": round(dt_metrics["cv_acc_mean"] * 100, 2),
        "Test Acc (%)": round(dt_metrics["test_acc"] * 100, 2),
        "Precision (%)": round(dt_metrics["precision"] * 100, 2),
        "Recall (%)": round(dt_metrics["recall"] * 100, 2),
        "Specificity (%)": round(dt_metrics["specificity"] * 100, 2),
        "F1 (%)": round(dt_metrics["f1"] * 100, 2),
        "ROC-AUC": dt_metrics["roc_auc"],
    },
    {
        "Model": f"KNN Unscaled (k={best_k})",
        "CV Acc (%)": np.nan,
        "Test Acc (%)": round(knn_metrics["unscaled_test_acc"] * 100, 2),
        "Precision (%)": round(knn_metrics["unscaled_precision"] * 100, 2),
        "Recall (%)": round(knn_metrics["unscaled_recall"] * 100, 2),
        "Specificity (%)": round(knn_metrics["unscaled_specificity"] * 100, 2),
        "F1 (%)": round(knn_metrics["unscaled_f1"] * 100, 2),
        "ROC-AUC": knn_metrics["unscaled_auc"],
    },
    {
        "Model": f"KNN Scaled (k={best_k}, StandardScaler)",
        "CV Acc (%)": round(knn_metrics["cv_acc_mean"] * 100, 2),
        "Test Acc (%)": round(knn_metrics["test_acc"] * 100, 2),
        "Precision (%)": round(knn_metrics["precision"] * 100, 2),
        "Recall (%)": round(knn_metrics["recall"] * 100, 2),
        "Specificity (%)": round(knn_metrics["specificity"] * 100, 2),
        "F1 (%)": round(knn_metrics["f1"] * 100, 2),
        "ROC-AUC": knn_metrics["roc_auc"],
    },
])
print(comp_df.to_string(index=False))

print("\nClassification Report - Decision Tree (Entropy, max_depth=4):")
print(classification_report(y_test, dt_pred, target_names=["No Heart Disease", "Heart Disease"], digits=4))

print(f"Classification Report - Scaled KNN (k={best_k}, Euclidean):")
print(classification_report(y_test, knn_pred, target_names=["No Heart Disease", "Heart Disease"], digits=4))

# --- Figure 5: Confusion Matrices + Overlaid ROC Curves ---
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=300)

labels = ["No Disease", "Heart Disease"]
for ax, cm, title, cmap in [
    (axes[0], dt_cm, f"(a) Entropy Decision Tree\n(max_depth={best_depth}, Acc={dt_metrics['test_acc']*100:.2f}%)", "Blues"),
    (axes[1], knn_cm, f"(b) Scaled KNN Classifier\n(k={best_k}, Acc={knn_metrics['test_acc']*100:.2f}%)", "BuGn"),
]:
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap, cbar=False,
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": 12, "weight": "bold"},
        linewidths=1.2, linecolor="white", ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("Actual Label", fontweight="bold")
    ax.set_title(title, fontsize=10.5)
    # Add cell annotations (TN, FP, FN, TP)
    tags = [["TN", "FP"], ["FN", "TP"]]
    for r in range(2):
        for c_i in range(2):
            ax.text(c_i + 0.5, r + 0.72, f"({tags[r][c_i]})",
                    ha="center", va="center", fontsize=8.5,
                    color="white" if cm[r, c_i] > cm.max() * 0.6 else "#2D3748")

# Panel (c): Overlaid ROC Curves
fpr_dt, tpr_dt, _ = roc_curve(y_test, dt_prob)
fpr_knn, tpr_knn, _ = roc_curve(y_test, knn_prob)
fpr_unsc, tpr_unsc, _ = roc_curve(y_test, knn_unsc_prob)

axes[2].plot(fpr_knn, tpr_knn, color=TEAL, linewidth=2.3,
             label=f"Scaled KNN (k={best_k}) - AUC = {knn_metrics['roc_auc']:.3f}")
axes[2].plot(fpr_dt, tpr_dt, color=NAVY, linewidth=2.1, linestyle="--",
             label=f"Entropy DT (d={best_depth}) - AUC = {dt_metrics['roc_auc']:.3f}")
axes[2].plot(fpr_unsc, tpr_unsc, color=CRIMSON, linewidth=1.6, linestyle=":",
             label=f"Unscaled KNN (k={best_k}) - AUC = {knn_metrics['unscaled_auc']:.3f}")
axes[2].plot([0, 1], [0, 1], color="#A0AEC0", linestyle="-.", linewidth=1.0, label="Random Chance (AUC = 0.500)")
axes[2].set_xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
axes[2].set_ylabel("True Positive Rate (Sensitivity)", fontweight="bold")
axes[2].set_title("(c) ROC Curve Comparison", fontsize=10.5)
axes[2].grid(True, alpha=0.55)
axes[2].legend(loc="lower right", fontsize=8.0, frameon=True)

plt.tight_layout(pad=1.4)
plt.savefig("figures/fig5_confusion_matrices_roc.png", dpi=300, bbox_inches="tight")
plt.close()

# Save full JSON summary for downstream verification and report consistency
summary_payload = {
    "dataset": {
        "raw_rows": int(len(raw_df)),
        "unique_rows": int(len(df)),
        "duplicates_removed": dup_count,
        "raw_features": 13,
        "retained_features": 11,
        "encoded_features": int(X_train_enc.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_yes": int(class_counts["Yes"]),
        "class_no": int(class_counts["No"]),
        "zero_chol_fixed": zero_chol,
        "zero_bp_fixed": zero_bp,
    },
    "iqr_summary": iqr_summary,
    "train_medians": train_medians,
    "train_modes": train_modes,
    "decision_tree": dt_metrics,
    "decision_tree_unpruned": {
        "depth": int(dt_unpruned.get_depth()),
        "leaves": int(dt_unpruned.get_n_leaves()),
        "train_acc": round(float(accuracy_score(y_train, dt_unpruned.predict(X_train_enc))), 4),
        "cv_acc": round(float(dt_unpruned_cv.mean()), 4),
        "test_acc": round(float(accuracy_score(y_test, dt_unpruned_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, dt_unpruned.predict_proba(X_test_enc)[:, 1])), 4),
    },
    "knn": knn_metrics,
    "feature_importances": {k: round(float(v), 4) for k, v in feat_imp[feat_imp > 0].items()},
}
with open("outputs/metrics_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary_payload, f, indent=2)

print("\nAll figures saved to figures/ and structured metrics saved to outputs/metrics_summary.json.")
