from pathlib import Path
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "processed" / "monthly_recalls_sales.csv"

def load_nhtsa_zips(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for zip_name in ["FLAT_RCL_POST_2010.zip"]:
        zip_path = raw_dir / zip_name
        if not zip_path.exists():
            continue
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.namelist() if not m.endswith("/") and not m.lower().endswith(".zip")]
            for member in members:
                with zf.open(member) as f:
                    df = pd.read_csv(
                        f,
                        sep="\t",
                        header=None,
                        dtype=str,
                        encoding="latin1",
                        quoting=3,
                        on_bad_lines="skip",
                    )
                    frames.append(df)

    if not frames:
        raise FileNotFoundError("No NHTSA recall flat files found inside FLAT_RCL_POST_2010.zip.")

    raw_rcl = pd.concat(frames, ignore_index=True)

    campno_col = 1
    type_col = 10
    potaff_col = 11
    rdate_col = 15

    # Keep vehicle recalls when RCLTYPECD is present
    if type_col in raw_rcl.columns:
        raw_rcl = raw_rcl[raw_rcl[type_col].astype(str).str.strip() == "V"].copy()

    parsed_dates = pd.to_datetime(
        raw_rcl[rdate_col].astype(str).str.strip(),
        format="%Y%m%d",
        errors="coerce",
    )
    raw_rcl["year_month"] = parsed_dates.dt.to_period("M").dt.to_timestamp()
    raw_rcl["potaff_num"] = pd.to_numeric(raw_rcl[potaff_col], errors="coerce").fillna(0)
    raw_rcl = raw_rcl.dropna(subset=["year_month"])

    # Deduplicate by CAMPNO + year_month so multi-model-year rows don't double-count affected units
    campaigns = (
        raw_rcl.groupby(["year_month", campno_col], as_index=False)["potaff_num"]
        .max()
    )

    return (
        campaigns.groupby("year_month", as_index=False)
        .agg(
            recall_count=(campno_col, "count"),
            total_affected_units=("potaff_num", "sum"),
        )
    )

def load_fred_sales(csv_path: Path) -> pd.DataFrame:
    sales = pd.read_csv(csv_path)
    date_col = sales.columns[0]
    val_col = sales.columns[1]
    sales["year_month"] = pd.to_datetime(sales[date_col], errors="coerce").dt.to_period("M").dt.to_timestamp()
    sales["total_vehicle_sales_k"] = pd.to_numeric(sales[val_col], errors="coerce")
    return sales[["year_month", "total_vehicle_sales_k"]].dropna(subset=["year_month"])

def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rcl_monthly = load_nhtsa_zips(RAW_DIR)
    sales_monthly = load_fred_sales(RAW_DIR / "TOTALNSA.csv")

    merged = pd.merge(sales_monthly, rcl_monthly, on="year_month", how="inner").sort_values("year_month")
    merged["recall_count"] = merged["recall_count"].fillna(0).astype(int)
    merged["total_affected_units"] = merged["total_affected_units"].fillna(0)

    merged.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(merged)} rows to {OUT_PATH}")
    print(merged.head())

if __name__ == "__main__":
    main()