from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "monthly_recalls_sales.csv"
OUT_CSV = ROOT / "data" / "processed" / "lag_correlations.csv"
OUT_PANEL = ROOT / "data" / "processed" / "monthly_recalls_sales_lags.csv"

def _pearson_np(x: pd.Series, y: pd.Series) -> float:
    xa = x.to_numpy(dtype=np.float64) - float(x.mean())
    ya = y.to_numpy(dtype=np.float64) - float(y.mean())
    denom = np.sqrt(np.dot(xa, xa) * np.dot(ya, ya))
    return float(np.dot(xa, ya) / denom) if denom else float("nan")


def _spearman_np(x: pd.Series, y: pd.Series) -> float:
    return _pearson_np(x.rank(method="average"), y.rank(method="average"))

def main() -> None:
    df = pd.read_csv(IN_PATH, parse_dates=["year_month"]).sort_values("year_month").reset_index(drop=True)

    # Create 1-3 month lags for both recall metrics
    for lag in (1, 2, 3):
        df[f"recall_count_lag_{lag}"] = df["recall_count"].shift(lag)
        df[f"affected_units_lag_{lag}"] = df["total_affected_units"].shift(lag)

    # Optional log-transformed affected units to reduce heavy-tail skew
    df["log_affected_units"] = np.log1p(df["total_affected_units"].clip(lower=0))
    for lag in (1, 2, 3):
        df[f"log_affected_units_lag_{lag}"] = df["log_affected_units"].shift(lag)

    metrics = [
        ("recall_count", "recall_count"),
        ("recall_count_lag_1", "recall_count"),
        ("recall_count_lag_2", "recall_count"),
        ("recall_count_lag_3", "recall_count"),
        ("total_affected_units", "total_affected_units"),
        ("affected_units_lag_1", "total_affected_units"),
        ("affected_units_lag_2", "total_affected_units"),
        ("affected_units_lag_3", "total_affected_units"),
        ("log_affected_units_lag_1", "log_affected_units"),
        ("log_affected_units_lag_2", "log_affected_units"),
        ("log_affected_units_lag_3", "log_affected_units"),
    ]

    rows = []
    for col, family in metrics:
        lag = int(col.split("_")[-1]) if "_lag_" in col else 0
        valid = df[["total_vehicle_sales_k", col]].dropna()
        rows.append(
            {
                "metric": family,
                "lag_months": lag,
                "n_months": len(valid),
                "pearson_r": _pearson_np(valid["total_vehicle_sales_k"], valid[col]),
                "spearman_rho": _spearman_np(valid["total_vehicle_sales_k"], valid[col]),
            }
        )

    corr_df = pd.DataFrame(rows)
    df.to_csv(OUT_PANEL, index=False)
    corr_df.to_csv(OUT_CSV, index=False)

    print(f"Saved lagged panel ({len(df)} rows) -> {OUT_PANEL}")
    print(corr_df.to_string(index=False))


if __name__ == "__main__":
    main()