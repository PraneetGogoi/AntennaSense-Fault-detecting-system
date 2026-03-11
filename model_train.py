"""
AntennaSense — model_train.py
===========================================
Full training pipeline for antenna fault detection.
Trains 4 classifiers, evaluates them, and saves the best model.

Usage:
    python model_train.py
    python model_train.py --data antenna_fault.csv --output models/
"""

import os
import argparse
import warnings
import joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
FEATURE_COLS = [
    "Length", "Width", "Height", "Permittivity",
    "Conductivity", "Bend", "Feed", "epsilon_r",
    "S11", "VSWR", "Gain", "Efficiency", "Bandwidth"
]

TARGET_COL = "WiFi Fault"   # change to "BT Fault" for BT classifier

PLOT_STYLE = {
    "figure.facecolor": "#0d0d0d",
    "axes.facecolor":   "#141414",
    "axes.labelcolor":  "white",
    "xtick.color":      "white",
    "ytick.color":      "white",
    "text.color":       "white",
    "grid.color":       "#2a2a2a",
    "figure.dpi":       130,
}


# ──────────────────────────────────────────────
# 1. LOAD & VALIDATE DATA
# ──────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    print(f"\n{'='*55}")
    print(f"  AntennaSense — Fault Detection Training Pipeline")
    print(f"{'='*55}\n")
    print(f"[1/6] Loading data from: {path}")
    df = pd.read_csv(path)
    print(f"      Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"      Columns: {list(df.columns)}")
    missing = df.isnull().sum()
    if missing.any():
        print(f"      ⚠ Missing values:\n{missing[missing > 0]}")
    else:
        print("      ✓ No missing values")
    return df


# ──────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ──────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[2/6] Engineering features...")

    df = df.copy()

    # Geometric
    df["volume"]       = df["Length"] * df["Width"] * df["Height"]
    df["aspect_ratio"] = df["Length"] / df["Width"].replace(0, np.nan)

    # RF quality tiers
    df["s11_quality"] = df["S11"].apply(
        lambda v: "Excellent" if v <= -15 else ("Good" if v <= -10 else "Poor")
    )
    df["vswr_quality"] = df["VSWR"].apply(
        lambda v: "Excellent" if v <= 2.0 else ("Acceptable" if v <= 3.0 else "Poor")
    )

    # Performance score (0–100)
    perf_cols = ["Gain", "Efficiency", "Bandwidth"]
    perf_data = df[perf_cols].fillna(df[perf_cols].median())
    df["performance_score"] = MinMaxScaler().fit_transform(perf_data).mean(axis=1) * 100

    # Fault flags
    df["wifi_fault_flag"] = (df["WiFi Status"].str.strip() == "Fault").astype(int)
    df["bt_fault_flag"]   = (df["BT Status"].str.strip()   == "Fault").astype(int)
    df["fault_count"]     = df["wifi_fault_flag"] + df["bt_fault_flag"]

    print(f"      ✓ Added features: volume, aspect_ratio, s11_quality, vswr_quality,")
    print(f"        performance_score, wifi_fault_flag, bt_fault_flag, fault_count")
    print(f"      Total columns now: {df.shape[1]}")
    return df


# ──────────────────────────────────────────────
# 3. PREPARE X / y
# ──────────────────────────────────────────────
def prepare_xy(df: pd.DataFrame, target: str):
    print(f"\n[3/6] Preparing features and target: '{target}'")

    X = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
    y_raw = df[target].str.strip()

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)

    print(f"      Classes ({len(le.classes_)}):")
    for i, cls in enumerate(le.classes_):
        count = (y_raw == cls).sum()
        print(f"        {i:>2} → {cls:<30} {count:>5} samples ({count/len(y)*100:.1f}%)")

    print(f"\n      X shape: {X.shape}")
    return X, y, le


# ──────────────────────────────────────────────
# 4. TRAIN MODELS
# ──────────────────────────────────────────────
def train_models(X, y):
    print("\n[4/6] Training models with 5-fold stratified cross-validation...\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {X_train.shape[0]} samples  |  Test: {X_test.shape[0]} samples\n")

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, random_state=42),
        "XGBoost":             xgb.XGBClassifier(
                                   n_estimators=200, random_state=42,
                                   eval_metric="mlogloss", verbosity=0
                               ),
    }

    cv    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        use_scaled = (name == "Logistic Regression")
        Xtr = X_train_sc if use_scaled else X_train.values
        Xte = X_test_sc  if use_scaled else X_test.values

        cv_scores = cross_val_score(model, Xtr, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)

        results[name] = {
            "cv_mean":  cv_scores.mean(),
            "cv_std":   cv_scores.std(),
            "test_acc": accuracy_score(y_test, y_pred),
            "test_f1":  f1_score(y_test, y_pred, average="weighted"),
            "y_pred":   y_pred,
            "model":    model,
            "scaled":   use_scaled,
        }

        print(f"  {name}")
        print(f"    CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"    Test Acc    : {results[name]['test_acc']:.4f}  |  F1: {results[name]['test_f1']:.4f}\n")

    return results, X_test, y_test, scaler


# ──────────────────────────────────────────────
# 5. EVALUATE & PLOT
# ──────────────────────────────────────────────
def evaluate(results, X_test, y_test, le, output_dir):
    print("[5/6] Evaluating best model...\n")

    summary = pd.DataFrame({
        "Model":        list(results.keys()),
        "CV Accuracy":  [r["cv_mean"]  for r in results.values()],
        "CV Std":       [r["cv_std"]   for r in results.values()],
        "Test Accuracy":[r["test_acc"] for r in results.values()],
        "Test F1":      [r["test_f1"]  for r in results.values()],
    }).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)

    print("  Model Leaderboard:")
    print(summary.round(4).to_string(index=False))

    best_name   = summary.iloc[0]["Model"]
    best_result = results[best_name]
    y_pred_best = best_result["y_pred"]

    print(f"\n  ✓ Best model: {best_name}")
    print(f"    Test Accuracy : {best_result['test_acc']:.4f}")
    print(f"    Test F1       : {best_result['test_f1']:.4f}\n")
    print(classification_report(y_test, y_pred_best, target_names=le.classes_))

    # Confusion matrix plot
    plt.rcParams.update(PLOT_STYLE)
    cm = confusion_matrix(y_test, y_pred_best)
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=le.classes_, yticklabels=le.classes_,
        linewidths=0.5, linecolor="#0d0d0d", annot_kws={"size": 9}
    )
    ax.set_title(f"{best_name} — Confusion Matrix", fontsize=13, pad=12)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Confusion matrix saved → {cm_path}")

    return best_name, best_result


# ──────────────────────────────────────────────
# 6. SAVE MODEL
# ──────────────────────────────────────────────
def save_model(best_name, best_result, le, scaler, output_dir):
    print(f"\n[6/6] Saving model artifacts to: {output_dir}/\n")
    os.makedirs(output_dir, exist_ok=True)

    bundle = {
        "model_name":  best_name,
        "model":       best_result["model"],
        "label_encoder": le,
        "scaler":      scaler,
        "use_scaler":  best_result["scaled"],
        "feature_cols": FEATURE_COLS,
        "test_accuracy": best_result["test_acc"],
        "test_f1":       best_result["test_f1"],
    }

    model_path = os.path.join(output_dir, "best_model.pkl")
    joblib.dump(bundle, model_path)
    print(f"  ✓ Model bundle saved → {model_path}")

    meta_path = os.path.join(output_dir, "model_meta.txt")
    with open(meta_path, "w") as f:
        f.write(f"Best Model    : {best_name}\n")
        f.write(f"Test Accuracy : {best_result['test_acc']:.4f}\n")
        f.write(f"Test F1       : {best_result['test_f1']:.4f}\n")
        f.write(f"Feature Cols  : {FEATURE_COLS}\n")
        f.write(f"Classes       : {list(le.classes_)}\n")
    print(f"  ✓ Metadata saved    → {meta_path}")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="AntennaSense Model Trainer")
    parser.add_argument("--data",   default="antenna_fault.csv", help="Path to CSV dataset")
    parser.add_argument("--output", default="models",            help="Output directory for saved models")
    parser.add_argument("--target", default="WiFi Fault",        help="Target column to classify")
    args = parser.parse_args()

    global TARGET_COL
    TARGET_COL = args.target

    df      = load_data(args.data)
    df      = engineer_features(df)
    X, y, le = prepare_xy(df, TARGET_COL)
    results, X_test, y_test, scaler = train_models(X, y)
    best_name, best_result = evaluate(results, X_test, y_test, le, args.output)
    save_model(best_name, best_result, le, scaler, args.output)

    print(f"\n{'='*55}")
    print(f"  ✅ Training complete! Best model: {best_name}")
    print(f"     Accuracy: {best_result['test_acc']:.4f}  |  F1: {best_result['test_f1']:.4f}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
