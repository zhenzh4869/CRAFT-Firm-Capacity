"""Shared power model assumptions and transmission baseline checks."""
from __future__ import annotations

import hashlib
import json
import math
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import power_results


FORMULATION = "full-year-4h-v4-hydro-water-ccs-net-capacity"
PLANNING_RESERVE_TRANSMISSION_RULE = "endogenous_net_interchange_credited_at_firm_factor"
TRANSMISSION_DISPATCH_RULE = "monthly_directional_transmission_fixed_to_power_only"
TX_MONTHLY_FILENAME = "tx_sent_mwh_monthly.csv"
TX_ANNUAL_FILENAME = "tx_sent_mwh_annual.csv"
TX_CHECK_FILENAME = "tx_sent_mwh_monthly_check.csv"
TX_STATIC_INPUT_FILES = (
    "periods.csv",
    "timeseries.csv",
    "timepoints.csv",
    "transmission_lines.csv",
    "trans_params.csv",
    "build_tx_limits.csv",
)


def planning_reserve_tx_firm_factor():
    value = float(os.environ.get("CRAFT_PRR_TX_FIRM_FACTOR", "0.8"))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("CRAFT_PRR_TX_FIRM_FACTOR must be in [0, 1]")
    return value


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def transmission_static_input_hashes(power_inputs):
    inputs = Path(power_inputs)
    result = {}
    for name in TX_STATIC_INPUT_FILES:
        path = inputs / name
        if not path.is_file():
            raise FileNotFoundError(f"Transmission baseline input is missing: {path}")
        result[name] = _file_hash(path)
    return result


def validate_monthly_tx_outputs(power_inputs, output_dir):
    """Validate the compact monthly baseline and its annual aggregation."""
    power_inputs = Path(power_inputs)
    output_dir = Path(output_dir)
    monthly_path = output_dir / TX_MONTHLY_FILENAME
    annual_path = output_dir / TX_ANNUAL_FILENAME
    if not monthly_path.is_file():
        raise FileNotFoundError(f"Monthly transmission output is missing: {monthly_path}")
    if not annual_path.is_file():
        raise FileNotFoundError(f"Annual transmission output is missing: {annual_path}")

    monthly = pd.read_csv(monthly_path)
    required_monthly = ["period", "month", "zone_from", "zone_to", "SentMWh"]
    missing = [column for column in required_monthly if column not in monthly.columns]
    if missing:
        raise ValueError(f"{monthly_path} is missing columns: {missing}")
    monthly = monthly[required_monthly].copy()
    for column in ("period", "month", "SentMWh"):
        monthly[column] = pd.to_numeric(monthly[column], errors="raise")
    if not np.isfinite(monthly["SentMWh"]).all():
        raise ValueError(f"{monthly_path} contains non-finite SentMWh values")
    if (monthly["SentMWh"] < -1e-3).any():
        raise ValueError(f"{monthly_path} contains materially negative sent energy")
    if monthly.duplicated(["period", "month", "zone_from", "zone_to"]).any():
        raise ValueError(f"{monthly_path} contains duplicate monthly directional keys")

    periods = pd.read_csv(power_inputs / "periods.csv")
    period_column = "INVESTMENT_PERIOD"
    if period_column not in periods.columns:
        raise ValueError(f"periods.csv is missing {period_column}")
    period_values = {int(value) for value in periods[period_column]}
    lines = pd.read_csv(power_inputs / "transmission_lines.csv")
    required_line_columns = {"trans_lz1", "trans_lz2"}
    if not required_line_columns.issubset(lines.columns):
        raise ValueError("transmission_lines.csv is missing trans_lz1/trans_lz2")
    directional = set()
    for row in lines.itertuples(index=False):
        directional.add((str(row.trans_lz1), str(row.trans_lz2)))
        directional.add((str(row.trans_lz2), str(row.trans_lz1)))
    expected = set(product(period_values, range(1, 13), directional))
    actual = {
        (int(row.period), int(row.month), (str(row.zone_from), str(row.zone_to)))
        for row in monthly.itertuples(index=False)
    }
    if actual != expected:
        missing_keys = list(expected - actual)[:10]
        extra_keys = list(actual - expected)[:10]
        raise ValueError(
            "Monthly transmission keys do not match the current periods/network; "
            f"missing examples={missing_keys}, extra examples={extra_keys}"
        )

    annual = pd.read_csv(annual_path)
    required_annual = ["period", "zone_from", "zone_to", "SentMWh"]
    missing = [column for column in required_annual if column not in annual.columns]
    if missing:
        raise ValueError(f"{annual_path} is missing columns: {missing}")
    annual = annual[required_annual].copy()
    annual["period"] = pd.to_numeric(annual["period"], errors="raise")
    annual["SentMWh"] = pd.to_numeric(annual["SentMWh"], errors="raise")
    if annual.duplicated(["period", "zone_from", "zone_to"]).any():
        raise ValueError(f"{annual_path} contains duplicate annual directional keys")
    summed = monthly.groupby(["period", "zone_from", "zone_to"], as_index=False)["SentMWh"].sum()
    comparison = summed.merge(
        annual, on=["period", "zone_from", "zone_to"], how="outer",
        suffixes=("_monthly_sum", "_annual"), indicator=True,
    )
    if not comparison["_merge"].eq("both").all():
        raise ValueError("Monthly and annual transmission outputs use different keys")
    delta = (comparison.SentMWh_monthly_sum - comparison.SentMWh_annual).abs()
    tolerance = 1e-3 + 1e-9 * comparison.SentMWh_annual.abs()
    if not (delta <= tolerance).all():
        raise ValueError("Annual transmission output is not the sum of monthly outputs")
    return monthly_path, annual_path


def validate_transmission_baseline(power_inputs, results_dir):
    """Require a completed current-formulation POWER_ONLY monthly transmission baseline."""
    output_dir = power_results(results_dir, "POWER_ONLY")
    manifest_path = output_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Completed POWER_ONLY run manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_run_manifest(manifest, "POWER_ONLY")
    if manifest.get("transmission_energy_constraint_active") is not False:
        raise ValueError("POWER_ONLY transmission baseline must come from an unconstrained POWER_ONLY run")
    if manifest.get("transmission_static_input_sha256") != transmission_static_input_hashes(power_inputs):
        raise ValueError("POWER_ONLY transmission baseline uses a different time axis or transmission network")
    if manifest.get("base_load_sha256") != _file_hash(Path(power_inputs) / "loads.csv"):
        raise ValueError("POWER_ONLY transmission baseline uses a different base load input")
    if manifest.get("financials_sha256") != _file_hash(Path(power_inputs) / "financials.csv"):
        raise ValueError("POWER_ONLY transmission baseline uses different financial parameters")
    monthly_path, annual_path = validate_monthly_tx_outputs(power_inputs, output_dir)
    expected_hash = manifest.get("tx_monthly_baseline_sha256")
    if not expected_hash or _file_hash(monthly_path) != expected_hash:
        raise ValueError("POWER_ONLY monthly transmission baseline differs from its completed run manifest")
    return {
        "output_dir": output_dir,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "monthly_path": monthly_path,
        "annual_path": annual_path,
    }


def validate_model_contract(record):
    """Reject results/signals produced by another four-hour formulation."""
    if record.get("memory_formulation") != FORMULATION:
        raise ValueError(
            f"Power result uses {record.get('memory_formulation')!r}, not {FORMULATION!r}"
        )
    if record.get("planning_reserve_transmission_rule") != PLANNING_RESERVE_TRANSMISSION_RULE:
        raise ValueError("Planning-reserve transmission rule differs from the current four-hour model")
    if record.get("transmission_dispatch_rule") != TRANSMISSION_DISPATCH_RULE:
        raise ValueError("Transmission dispatch rule differs from the current four-hour model")
    expected = planning_reserve_tx_firm_factor()
    actual = record.get("planning_reserve_tx_firm_factor")
    if actual is None or not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"Planning-reserve transmission firm factor differs: {actual!r} != {expected!r}"
        )


def validate_run_manifest(manifest, scenario):
    if not manifest.get("complete") or manifest.get("scenario") != scenario:
        raise ValueError(f"Expected a completed {scenario} power run")
    validate_model_contract(manifest)
