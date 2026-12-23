"""Read the national power balance and export Xinjiang electricity prices.

The Julia model already removes discounting and the timepoint weight.
Use --write-price-e --template PATH to update the chemical input copy.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from craft.capacity_exchange import currency_to_cny, write_json
from craft.paths import add_workflow_arguments, power_results


MODEL_YEARS = [2023, 2030, 2040, 2050, 2060]
INNER_MONGOLIA_PARTS = ["East_Inner_Mongolia", "West_Inner_Mongolia"]
FOUR_HOUR_STARTS = [0, 4, 8, 12, 16, 20]
DAYS_IN_MONTH = {
    1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
    7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31,
}


@dataclass(frozen=True)
class ElectricityPriceConfig:
    results_dir: Path
    scenario: str
    price_scale: float = 0.007
    model_years: Sequence[int] = tuple(MODEL_YEARS)
    strict_full_year: bool = True

    @property
    def output_dir(self) -> Path:
        return power_results(self.results_dir, self.scenario)

    @property
    def price_csv_path(self) -> Path:
        return self.output_dir / "electricity_prices.csv"


def _resolve_manifest_path(output_dir: Path, value: object) -> Path:
    """Resolve manifest paths produced on Linux or Windows."""
    relative = str(value).replace("\\", "/")
    return output_dir.joinpath(*Path(relative).parts)


def find_load_balance_files(config: ElectricityPriceConfig) -> list[Path]:
    """Return load-balance files in investment-period order."""
    output_dir = config.output_dir
    if not output_dir.is_dir():
        raise FileNotFoundError(f"Model output directory not found: {output_dir}")

    manifest_path = output_dir / "timeseries_output_manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        required = {"dataset", "period", "path"}
        missing = sorted(required.difference(manifest.columns))
        if missing:
            raise ValueError(f"Missing columns in {manifest_path}: {missing}")
        rows = manifest.loc[manifest["dataset"].eq("load_balance")].copy()
        if rows.empty:
            raise ValueError(f"No load_balance entries found in {manifest_path}")
        rows["period"] = pd.to_numeric(rows["period"], errors="raise").astype(int)
        rows = rows.sort_values("period")
        paths = [_resolve_manifest_path(output_dir, value) for value in rows["path"]]
    else:
        partition_dir = output_dir / "load_balance_by_period"
        paths = sorted(partition_dir.glob("load_balance_*.csv")) if partition_dir.exists() else []
        if not paths:
            legacy_path = output_dir / "load_balance.csv"
            paths = [legacy_path] if legacy_path.exists() else []

    missing_paths = [path for path in paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Load-balance files listed but not found: {missing_paths}")
    if not paths:
        raise FileNotFoundError(f"No load-balance result found below {output_dir}")
    return paths


def read_load_balance(config: ElectricityPriceConfig) -> pd.DataFrame:
    """Read and validate all load-balance partitions."""
    required = [
        "load_zone",
        "timestamp",
        "ZoneTotalCentralDispatch",
        "TXPowerNet",
        "ElectricityPrice",
    ]
    frames: list[pd.DataFrame] = []
    for path in find_load_balance_files(config):
        frame = pd.read_csv(path, usecols=lambda col: col in required, low_memory=False)
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns in {path}: {missing}")
        frames.append(frame)
        print(f"Read {len(frame):,} rows: {path}")

    data = pd.concat(frames, ignore_index=True)
    data["load_zone"] = data["load_zone"].astype(str).str.strip()
    data["timestamp"] = pd.to_datetime(
        data["timestamp"], format="%Y-%m-%d_%H:%M", errors="raise"
    )
    for column in ["ZoneTotalCentralDispatch", "TXPowerNet", "ElectricityPrice"]:
        data[column] = pd.to_numeric(data[column], errors="raise")

    duplicate = data.duplicated(["load_zone", "timestamp"], keep=False)
    if duplicate.any():
        examples = data.loc[duplicate, ["load_zone", "timestamp"]].head(10)
        raise ValueError(f"Duplicate zone-timepoint rows found:\n{examples}")
    return data


def add_temporal_and_price_columns(
    data: pd.DataFrame, config: ElectricityPriceConfig
) -> pd.DataFrame:
    """Parse real dates and calculate four-hour energy and undiscounted price."""
    out = data.copy()
    out["Year"] = out["timestamp"].dt.year.astype(int)
    out["Month"] = out["timestamp"].dt.month.astype(int)
    out["Day"] = out["timestamp"].dt.day.astype(int)
    out["Hour"] = out["timestamp"].dt.hour.astype(int)

    bad_hours = sorted(set(out.loc[~out["Hour"].isin(FOUR_HOUR_STARTS), "Hour"]))
    if bad_hours:
        raise ValueError(
            f"Expected four-hour timestamps beginning at {FOUR_HOUR_STARTS}; "
            f"found invalid hours {bad_hours}"
        )
    out["TimeSlice"] = out["Hour"] // 4 + 1

    found_years = sorted(out["Year"].unique().tolist())
    expected_years = sorted(int(year) for year in config.model_years)
    if found_years != expected_years:
        raise ValueError(
            f"Unexpected model years in load-balance output. "
            f"Expected {expected_years}, found {found_years}"
        )

    # This is the same physical quantity used by the old workflow, but every
    # day now exists explicitly, so no monthly representative-day multiplier
    # is applied.
    out["TotalElectricity_MWh"] = (
        out["ZoneTotalCentralDispatch"] + out["TXPowerNet"]
    ) * 4.0
    out["TotalGen_MWh"] = out["ZoneTotalCentralDispatch"] * 4.0

    # power_model.jl already removes timepoint and discount weights.
    out["ElectricityPrice"] = out["ElectricityPrice"] * config.price_scale
    return out


def validate_full_year(data: pd.DataFrame, strict: bool = True) -> None:
    """Check 365 days and six four-hour observations per day for every zone-year."""
    if not strict:
        return

    checks = data.assign(Date=data["timestamp"].dt.date).groupby(
        ["load_zone", "Year"], sort=False
    ).agg(rows=("timestamp", "size"), days=("Date", "nunique"))
    bad = checks.loc[(checks["rows"] != 365 * 6) | (checks["days"] != 365)]
    if not bad.empty:
        raise ValueError(
            "Incomplete 365-day load-balance output. Each zone-year must have "
            f"2,190 rows and 365 dates. Examples:\n{bad.head(10)}"
        )

    daily = data.assign(Date=data["timestamp"].dt.date).groupby(
        ["load_zone", "Year", "Date"], sort=False
    )["TimeSlice"].nunique()
    bad_daily = daily.loc[daily != 6]
    if not bad_daily.empty:
        raise ValueError(
            "Some zone-days do not contain all six four-hour slices. "
            f"Examples:\n{bad_daily.head(10)}"
        )


def build_electricity_price_table(data: pd.DataFrame) -> pd.DataFrame:
    """Return every one of the 2,190 four-hour prices in each model year."""
    columns = [
        "load_zone",
        "timestamp",
        "Year",
        "Month",
        "Day",
        "Hour",
        "TimeSlice",
        "ElectricityPrice",
        "TotalElectricity_MWh",
    ]
    daily = data[columns].copy()

    east = daily.loc[daily["load_zone"].eq(INNER_MONGOLIA_PARTS[0])].copy()
    west = daily.loc[daily["load_zone"].eq(INNER_MONGOLIA_PARTS[1])].copy()
    if east.empty != west.empty:
        raise ValueError("Both East and West Inner Mongolia are required for merging")
    if not east.empty:
        keys = ["timestamp", "Year", "Month", "Day", "Hour", "TimeSlice"]
        merged = east.merge(west, on=keys, suffixes=("_east", "_west"))
        if len(merged) != len(east) or len(merged) != len(west):
            raise ValueError("East/West Inner Mongolia daily timepoints do not match")
        inner = merged[keys].copy()
        inner["load_zone"] = "Inner Mongolia"
        total_energy = (
            merged["TotalElectricity_MWh_east"]
            + merged["TotalElectricity_MWh_west"]
        )
        inner["TotalElectricity_MWh"] = total_energy
        numerator = (
            merged["ElectricityPrice_east"] * merged["TotalElectricity_MWh_east"]
            + merged["ElectricityPrice_west"] * merged["TotalElectricity_MWh_west"]
        )
        simple_mean = merged[["ElectricityPrice_east", "ElectricityPrice_west"]].mean(axis=1)
        inner["ElectricityPrice"] = np.where(
            total_energy > 0, numerator / total_energy, simple_mean
        )
        daily = pd.concat(
            [daily.loc[~daily["load_zone"].isin(INNER_MONGOLIA_PARTS)], inner],
            ignore_index=True,
        )

    daily["Date"] = daily["timestamp"].dt.strftime("%Y-%m-%d")
    daily["TOUPrice_adj"] = daily["ElectricityPrice"]
    daily["Period"] = (
        daily["Date"]
        + "-S"
        + daily["TimeSlice"].astype(int).astype(str)
    )
    output_columns = [
        "load_zone",
        "timestamp",
        "Date",
        "Year",
        "Month",
        "Day",
        "Hour",
        "TimeSlice",
        "ElectricityPrice",
        "TOUPrice_adj",
        "TotalElectricity_MWh",
        "Period",
    ]
    return daily[output_columns].sort_values(
        ["load_zone", "timestamp"]
    ).reset_index(drop=True)


def generate_price_outputs(config: ElectricityPriceConfig) -> pd.DataFrame:
    raw = read_load_balance(config)
    data = add_temporal_and_price_columns(raw, config)
    validate_full_year(data, strict=config.strict_full_year)

    daily_tou = build_electricity_price_table(data.loc[data.load_zone.eq("Xinjiang")].copy())
    if daily_tou.empty:
        raise ValueError("No Xinjiang electricity prices in the power output")
    daily_tou.to_csv(config.price_csv_path, index=False)
    return daily_tou


def build_price_e_rows(daily_tou: pd.DataFrame) -> pd.DataFrame:
    """Convert full-year four-hour prices from CNY/kWh to PRICE_E CNY/MWh."""
    required = {"load_zone", "Year", "Month", "Day", "Hour", "TOUPrice_adj"}
    missing = sorted(required.difference(daily_tou.columns))
    if missing:
        raise ValueError(f"Daily TOU input is missing columns: {missing}")

    rows = daily_tou[
        ["load_zone", "Year", "Month", "Day", "Hour", "TOUPrice_adj"]
    ].copy()
    rows.columns = ["province", "y", "m", "d", "h", "buy"]
    for column in ["y", "m", "d", "h", "buy"]:
        rows[column] = pd.to_numeric(rows[column], errors="raise")
    for column in ["y", "m", "d", "h"]:
        if not np.allclose(rows[column], np.round(rows[column]), rtol=0.0, atol=0.0):
            raise ValueError(f"PRICE_E source column {column} must contain integers")
        rows[column] = rows[column].astype(int)
    rows["province"] = rows["province"].astype(str).str.strip()

    duplicate = rows.duplicated(["province", "y", "m", "d", "h"], keep=False)
    if duplicate.any():
        examples = rows.loc[duplicate, ["province", "y", "m", "d", "h"]].head(5)
        raise ValueError(f"Duplicate daily TOU timepoints found: {examples.to_dict('records')}")

    counts = rows.groupby(["province", "y"], sort=False).size()
    bad_counts = counts.loc[counts != 365 * 6]
    if not bad_counts.empty:
        raise ValueError(
            "Each PRICE_E province-year must contain 2,190 rows. Examples: "
            f"{bad_counts.head(10).to_dict()}"
        )
    expected_month_days = {
        (month, day)
        for month, day_count in DAYS_IN_MONTH.items()
        for day in range(1, day_count + 1)
    }
    for (province, year), group in rows.groupby(["province", "y"], sort=False):
        actual_month_days = set(zip(group["m"], group["d"]))
        if actual_month_days != expected_month_days:
            raise ValueError(
                f"PRICE_E source must use the fixed 365-day calendar for "
                f"{province}, {year}."
            )
    hours = rows.groupby(["province", "y", "m", "d"], sort=False)["h"].apply(
        lambda values: sorted(values.tolist())
    )
    expected_hours = FOUR_HOUR_STARTS
    bad_hours = hours[hours.apply(lambda values: values != expected_hours)]
    if not bad_hours.empty:
        raise ValueError(
            f"Every PRICE_E day must contain hours {expected_hours}. Examples: "
            f"{bad_hours.head(10).to_dict()}"
        )

    # Preserve all prices, including extreme and small negative values. Both
    # purchase and sale use the same base price; the former 150 CNY/MWh charge
    # and the coal-price cap are deliberately absent.
    rows["buy"] = rows["buy"].astype(float) * 1000.0
    rows["sell"] = rows["buy"]
    return rows[["province", "y", "m", "d", "h", "buy", "sell"]].sort_values(
        ["province", "y", "m", "d", "h"]
    ).reset_index(drop=True)


def write_price_e(
    daily_tou: pd.DataFrame,
    template_path: Path,
) -> None:
    """Replace PRICE_E with full 365-day four-hour prices."""
    from openpyxl import load_workbook

    template_path = Path(template_path)
    if not template_path.is_file():
        raise FileNotFoundError(f"PRICE_E template not found: {template_path}")
    rows = build_price_e_rows(daily_tou)

    workbook = load_workbook(template_path)
    if "PRICE_E" not in workbook.sheetnames:
        raise ValueError(f"PRICE_E sheet not found in {template_path}")
    old_sheet = workbook["PRICE_E"]
    sheet_index = workbook.sheetnames.index("PRICE_E")
    workbook.remove(old_sheet)
    sheet = workbook.create_sheet("PRICE_E", sheet_index)

    columns = ["province", "y", "m", "d", "h", "buy", "sell"]
    sheet.append(columns)
    sheet.append([
        "province",
        "investment year",
        "calendar month",
        "calendar day",
        "4-hour interval start (0,4,...,20)",
        "CNY/MWh",
        "CNY/MWh",
    ])
    for row in rows.itertuples(index=False, name=None):
        sheet.append(row)
    sheet.freeze_panes = "A3"
    sheet.auto_filter.ref = f"A1:G{len(rows) + 2}"

    if "readme" in workbook.sheetnames:
        readme = workbook["readme"]
        for row_index in range(1, readme.max_row + 1):
            if str(readme.cell(row_index, 1).value).strip() == "PRICE_E":
                readme.cell(row_index, 2).value = (
                    "Full 365-day electricity purchase/sale prices at four-hour "
                    "anchors; the model linearly interpolates them to 8,760 hours "
                    "and closes Dec-31 back to Jan-01 within each model year."
                )
                readme.cell(row_index, 3).value = (
                    "province, y, m, d, h, buy_CNYperMWh, sell_CNYperMWh"
                )
                readme.cell(row_index, 4).value = (
                    "h is the interval start (0,4,...,20). buy=sell; no 150 CNY/MWh "
                    "adder, clipping, or coal-price cap."
                )
                break

    temp_path = template_path.with_name(f".{template_path.stem}.price_e_tmp.xlsx")
    try:
        workbook.save(temp_path)
        os.replace(temp_path, template_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    print(f"Wrote {len(rows):,} PRICE_E rows to {template_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate electricity prices from the CRAFT 365-day model"
    )
    add_workflow_arguments(parser, default="POWER_ONLY")
    parser.add_argument(
        "--price-scale",
        type=float,
        default=None,
        help="Price conversion factor. Must equal financials.currency_to_cny / 1000.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow partial-year outputs; intended only for testing",
    )
    parser.add_argument("--write-price-e", action="store_true",
                        help="Replace the PRICE_E sheet in a chemical workbook.")
    parser.add_argument("--template", type=Path, help="Path to a working copy of the chemical workbook.")
    parser.add_argument("--metadata-path", type=Path, help="Override the electricity price metadata file.")
    args = parser.parse_args()
    if args.write_price_e and args.template is None:
        parser.error("--template is required when writing PRICE_E")
    return args


def main() -> None:
    args = parse_args()
    fx = currency_to_cny(args.power_inputs)
    if args.price_scale is not None and not np.isclose(args.price_scale, fx / 1000):
        raise ValueError("--price-scale conflicts with shared financials currency_to_cny")
    config = ElectricityPriceConfig(
        results_dir=args.results_dir,
        scenario=args.scenario,
        price_scale=fx / 1000,
        strict_full_year=not args.allow_incomplete,
    )
    tou = generate_price_outputs(config)
    metadata_path = args.metadata_path or config.output_dir / "electricity_price_metadata.json"
    if args.write_price_e:
        template = args.template
        write_price_e(
            daily_tou=tou,
            template_path=template,
        )
    metadata = dict(
        source_scenario=args.scenario,
        currency_to_cny=fx,
        csv_unit="CNY/kWh",
        PRICE_E_unit="CNY/MWh",
        discount_removed_by="power_model.jl",
        chemical_hourly_expansion="cyclic linear interpolation of four-hour anchors",
    )
    write_json(metadata_path, metadata)


if __name__ == "__main__":
    main()
