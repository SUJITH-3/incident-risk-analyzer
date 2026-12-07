"""SQL-based analysis of the incident dataset: where do SLA breaches cluster?

Runs SQL queries against incidents.db, prints the results, saves CSVs and
charts to the outputs/ folder, and flags potential "control gaps" (error types
that breach SLA much more often than average).

Usage:
    python generate_data.py   # once, to create incidents.db
    python analysis.py
"""
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DB_PATH = Path("incidents.db")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

QUERIES = {
    "breach_by_severity": """
        SELECT severity,
               COUNT(*)                          AS incidents,
               ROUND(AVG(resolution_hours), 1)   AS avg_resolution_hours,
               ROUND(100.0 * AVG(sla_breached), 1) AS breach_rate_pct
        FROM incidents
        GROUP BY severity
        ORDER BY severity;
    """,
    "breach_by_error_type": """
        SELECT error_type,
               COUNT(*)                          AS incidents,
               ROUND(100.0 * AVG(sla_breached), 1) AS breach_rate_pct,
               ROUND(100.0 * AVG(reopened), 1)     AS reopen_rate_pct
        FROM incidents
        GROUP BY error_type
        ORDER BY breach_rate_pct DESC;
    """,
    "breach_by_service": """
        SELECT service,
               COUNT(*)                          AS incidents,
               ROUND(100.0 * AVG(sla_breached), 1) AS breach_rate_pct
        FROM incidents
        GROUP BY service
        ORDER BY breach_rate_pct DESC;
    """,
    "monthly_trend": """
        SELECT SUBSTR(created_at, 1, 7)          AS month,
               COUNT(*)                          AS incidents,
               ROUND(100.0 * AVG(sla_breached), 1) AS breach_rate_pct
        FROM incidents
        GROUP BY month
        ORDER BY month;
    """,
    # Error type x severity hot spots with enough volume to be meaningful.
    "hotspots": """
        SELECT error_type, severity,
               COUNT(*)                          AS incidents,
               ROUND(100.0 * AVG(sla_breached), 1) AS breach_rate_pct
        FROM incidents
        GROUP BY error_type, severity
        HAVING COUNT(*) >= 15
        ORDER BY breach_rate_pct DESC
        LIMIT 8;
    """,
}


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        results = {name: pd.read_sql_query(q, conn) for name, q in QUERIES.items()}
        overall = pd.read_sql_query(
            "SELECT COUNT(*) AS n, 100.0 * AVG(sla_breached) AS breach_pct FROM incidents", conn
        ).iloc[0]

    print(f"Incidents analysed: {int(overall['n'])} | overall SLA breach rate: {overall['breach_pct']:.1f}%\n")
    for name, df in results.items():
        print(f"--- {name} ---")
        print(df.to_string(index=False), "\n")
        df.to_csv(OUT / f"{name}.csv", index=False)

    # Potential control gaps: error types well above the overall breach rate.
    et = results["breach_by_error_type"]
    gaps = et[et["breach_rate_pct"] > overall["breach_pct"] * 1.25]
    print("--- potential control gaps (breach rate > 1.25x overall) ---")
    print(gaps.to_string(index=False), "\n")
    gaps.to_csv(OUT / "potential_control_gaps.csv", index=False)

    # Charts
    fig, ax = plt.subplots(figsize=(7, 4))
    et_sorted = et.sort_values("breach_rate_pct")
    ax.barh(et_sorted["error_type"], et_sorted["breach_rate_pct"], color="#3b6ea5")
    ax.axvline(overall["breach_pct"], color="#c0392b", linestyle="--", label="Overall rate")
    ax.set_xlabel("SLA breach rate (%)")
    ax.set_title("SLA breach rate by error type (synthetic data)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "breach_by_error_type.png", dpi=150)
    plt.close(fig)

    m = results["monthly_trend"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(m["month"], m["breach_rate_pct"], marker="o", color="#3b6ea5")
    ax.set_ylabel("SLA breach rate (%)")
    ax.set_title("Monthly SLA breach rate (synthetic data)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUT / "monthly_breach_trend.png", dpi=150)
    plt.close(fig)

    print(f"Saved CSVs and charts to {OUT}/")


if __name__ == "__main__":
    main()
