"""Train the heart disease model and export files for the web app and Power BI.

Usage:  python train_model.py            (expects data/raw/heart.csv)
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

# ---- 1. Load and clean -------------------------------------------------
df = pd.read_csv("data/raw/heart.csv").replace("?", np.nan)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["chol"] = df["chol"].replace(0, np.nan)          # 0 cholesterol = missing
df = df.drop_duplicates()
df["target"] = (df["target"] == 0).astype(int)       # 1 = heart disease
print("Rows:", len(df), "| Disease rate:", round(df["target"].mean(), 3))
print(df.corr(numeric_only=True)["target"].sort_values(ascending=False), "\n")

X, y = df[FEATURES], df["target"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# ---- 2. Train and compare models ---------------------------------------
def pipe(clf):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("clf", clf)])

models = {
    "Logistic Regression": pipe(LogisticRegression(max_iter=1000)),
    "Random Forest": pipe(RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, random_state=42)),
}
rows, fitted = [], {}
for name, m in models.items():
    cv = cross_val_score(m, X_tr, y_tr, cv=5, scoring="roc_auc").mean()
    m.fit(X_tr, y_tr)
    pred, prob = m.predict(X_te), m.predict_proba(X_te)[:, 1]
    rows.append({"model": name, "cv_auc": cv,
                 "accuracy": accuracy_score(y_te, pred),
                 "precision": precision_score(y_te, pred),
                 "recall": recall_score(y_te, pred),
                 "f1": f1_score(y_te, pred),
                 "roc_auc": roc_auc_score(y_te, prob)})
    fitted[name] = m
metrics = pd.DataFrame(rows).round(3)
print(metrics.to_string(index=False))

# Pick by ROC-AUC on the held-out set
best_name = metrics.sort_values("roc_auc", ascending=False).iloc[0]["model"]
best = fitted[best_name]
print("\nBest model:", best_name)
joblib.dump(best, "model.joblib")

# ---- 3. Exports for Power BI --------------------------------------------
out = df.copy()
out["risk_probability"] = best.predict_proba(df[FEATURES])[:, 1]
out["risk_level"] = pd.cut(out["risk_probability"], [0, .33, .66, 1],
                           labels=["Low", "Moderate", "High"], include_lowest=True)
out["sex_label"] = out["sex"].map({0: "Female", 1: "Male"})
out["age_group"] = pd.cut(out["age"], [0, 40, 50, 60, 120],
                          labels=["<40", "40-49", "50-59", "60+"])
out.to_csv("data/processed/heart_predictions.csv", index=False)
metrics.to_csv("data/processed/model_metrics.csv", index=False)

clf = best.named_steps["clf"]
imp = (clf.feature_importances_ if hasattr(clf, "feature_importances_")
       else np.abs(clf.coef_[0]))
pd.DataFrame({"feature": FEATURES, "importance": imp}) \
  .sort_values("importance", ascending=False) \
  .to_csv("data/processed/feature_importance.csv", index=False)
print("Saved model.joblib and data/processed/*.csv")
