"""Predict which incidents are likely to breach SLA using logistic regression.

Only information known when an incident is CREATED is used as a feature
(service, error type, severity, client tier, hour, weekday). Fields such as
resolution_hours, escalated and reopened are deliberately excluded because
they are only known later and would leak the answer (data leakage).

Usage:
    python generate_data.py
    python model.py
"""
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DB_PATH = Path("incidents.db")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

CATEGORICAL = ["service", "error_type", "severity", "client_tier"]
NUMERIC = ["hour", "is_weekend"]


def load() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM incidents", conn)
    ts = pd.to_datetime(df["created_at"])
    df["hour"] = ts.dt.hour
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    return df


def main() -> None:
    df = load()
    X, y = df[CATEGORICAL + NUMERIC], df["sla_breached"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )
    model = Pipeline(
        [("pre", pre), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    auc = roc_auc_score(y_test, proba)
    report = classification_report(y_test, pred, target_names=["met SLA", "breached SLA"])

    # Top drivers of breach risk (larger coefficient = higher risk).
    names = model.named_steps["pre"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names).sort_values(ascending=False)
    drivers = coefs.head(6)

    lines = [
        f"Test set size: {len(y_test)} | baseline breach rate: {y_test.mean():.1%}",
        f"ROC AUC: {auc:.3f}",
        "",
        report,
        "Top risk-increasing factors (logistic regression coefficients):",
        drivers.round(2).to_string(),
    ]
    text = "\n".join(lines)
    print(text)
    (OUT / "model_report.txt").write_text(text + "\n")

    # Score every incident so the highest-risk ones can be reviewed.
    df["breach_risk"] = model.predict_proba(X)[:, 1].round(3)
    top = df.sort_values("breach_risk", ascending=False).head(10)[
        ["incident_id", "service", "error_type", "severity", "breach_risk"]
    ]
    top.to_csv(OUT / "highest_risk_incidents.csv", index=False)
    print(f"\nSaved report and top-10 risk list to {OUT}/")


if __name__ == "__main__":
    main()
