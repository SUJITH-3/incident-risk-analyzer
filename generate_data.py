"""Generate a SYNTHETIC support-incident dataset and load it into SQLite.

All data here is randomly generated for learning/demo purposes. It does not
come from any real company or client.

Usage:
    python generate_data.py
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_INCIDENTS = 2000
DB_PATH = Path("incidents.db")

SERVICES = ["Payments API", "Card Authorization", "Settlement", "Reporting", "Onboarding"]
ERROR_TYPES = {
    # error type: (relative frequency, resolution-time multiplier)
    "Timeout": (0.25, 1.0),
    "Invalid Payload": (0.22, 0.7),
    "Auth Failure": (0.18, 0.9),
    "DB Deadlock": (0.12, 1.6),
    "Reconciliation Mismatch": (0.10, 1.9),
    "Config Error": (0.13, 0.8),
}
# severity: (relative frequency, SLA hours, typical resolution hours)
SEVERITIES = {
    "P1": (0.07, 4, 2.5),
    "P2": (0.18, 8, 5.0),
    "P3": (0.40, 24, 14.0),
    "P4": (0.35, 72, 40.0),
}


def build_incidents(rng: np.random.Generator) -> pd.DataFrame:
    created = pd.to_datetime("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 365 * 24 * 60, N_INCIDENTS), unit="m"
    )

    et_names = list(ERROR_TYPES)
    et_p = np.array([ERROR_TYPES[k][0] for k in et_names])
    error_type = rng.choice(et_names, N_INCIDENTS, p=et_p / et_p.sum())

    sv_names = list(SEVERITIES)
    sv_p = np.array([SEVERITIES[k][0] for k in sv_names])
    severity = rng.choice(sv_names, N_INCIDENTS, p=sv_p / sv_p.sum())

    service = rng.choice(SERVICES, N_INCIDENTS, p=[0.30, 0.25, 0.20, 0.13, 0.12])
    client_tier = rng.choice(["Enterprise", "Standard"], N_INCIDENTS, p=[0.4, 0.6])

    df = pd.DataFrame(
        {
            "created_at": created,
            "service": service,
            "error_type": error_type,
            "severity": severity,
            "client_tier": client_tier,
        }
    )

    df["sla_hours"] = df["severity"].map({k: v[1] for k, v in SEVERITIES.items()})
    base = df["severity"].map({k: v[2] for k, v in SEVERITIES.items()})
    et_mult = df["error_type"].map({k: v[1] for k, v in ERROR_TYPES.items()})
    off_hours = (df["created_at"].dt.hour < 7) | (df["created_at"].dt.hour >= 19) | (
        df["created_at"].dt.dayofweek >= 5
    )
    off_mult = np.where(off_hours, 1.3, 1.0)
    tier_mult = np.where(df["client_tier"] == "Enterprise", 0.9, 1.0)

    noise = rng.lognormal(mean=0.0, sigma=0.55, size=N_INCIDENTS)
    df["resolution_hours"] = (base * et_mult * off_mult * tier_mult * noise).round(2)
    df["sla_breached"] = (df["resolution_hours"] > df["sla_hours"]).astype(int)

    # Breached incidents are more likely to be escalated and reopened.
    p_escalate = np.where(df["sla_breached"] == 1, 0.55, 0.08)
    p_reopen = np.where(df["sla_breached"] == 1, 0.25, 0.06)
    df["escalated"] = (rng.random(N_INCIDENTS) < p_escalate).astype(int)
    df["reopened"] = (rng.random(N_INCIDENTS) < p_reopen).astype(int)

    df = df.sort_values("created_at").reset_index(drop=True)
    df.insert(0, "incident_id", [f"INC-{i + 1:05d}" for i in range(len(df))])
    df["created_at"] = df["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = build_incidents(rng)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("incidents", conn, if_exists="replace", index=False)
    print(f"Wrote {len(df)} synthetic incidents to {DB_PATH}")
    print(f"Overall SLA breach rate: {df['sla_breached'].mean():.1%}")


if __name__ == "__main__":
    main()
