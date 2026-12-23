"""Calculate annual and monthly capacity prices from planning reserve duals."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from craft.capacity_exchange import (
    checked_csv, currency_to_cny, file_hash, load_zone_map, read_json, write_csv, write_json,
)
from craft.paths import POWER_SCENARIOS, add_workflow_arguments, power_results
from craft.power_workflow import (
    FORMULATION,
    PLANNING_RESERVE_TRANSMISSION_RULE,
    TRANSMISSION_DISPATCH_RULE,
    planning_reserve_tx_firm_factor,
)


def generate_capacity_signals(power_inputs, results_dir, scenario="EEO", threshold=1.0, output_dir=None):
    power_inputs = Path(power_inputs)
    scenario = str(scenario).upper()
    if scenario not in POWER_SCENARIOS:
        raise ValueError(f"Unknown power scenario: {scenario}")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Event threshold must be finite and nonnegative")
    source = power_results(results_dir, scenario)
    manifest_path = source / "run_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    target = Path(output_dir) if output_dir else source / "capacity_signals"
    prr = checked_csv(source / "PRR_results.csv",
        ["load_zone", "TIMEPOINT", "period", "dual_raw_native_per_MW_PV", "annual_present_value_factor"],
        ["load_zone", "TIMEPOINT"])
    mapping = load_zone_map(power_inputs)
    data = mapping.merge(prr, on=["load_zone", "TIMEPOINT", "period"], validate="one_to_one")
    if len(data) != len(mapping):
        raise ValueError("PRR pricing requires all 2,190 timepoints for every zone/period")
    fx = currency_to_cny(power_inputs)
    if (data.annual_present_value_factor <= 0).any() or not np.isfinite(
            data[["annual_present_value_factor", "dual_raw_native_per_MW_PV"]]).all().all():
        raise ValueError("Invalid PRR dual or annual present-value factor")
    data["SP_tp_CNY_per_MW_year"] = fx * data.dual_raw_native_per_MW_PV / data.annual_present_value_factor
    data["dual_annualized_native_per_MW_year"] = data.dual_raw_native_per_MW_PV / data.annual_present_value_factor
    data["alpha"] = (data.SP_tp_CNY_per_MW_year > threshold).astype(int)
    data["weighted_price"] = data.SP_tp_CNY_per_MW_year * data.allocation_share * data.alpha

    # Attribute each scarcity-timepoint contribution to its calendar month.
    # This is a seasonal decomposition of the annual capacity price, not the
    # annual value divided evenly by twelve. Therefore the twelve monthly
    # CNY/(MW*month) payments add exactly to the existing CNY/(MW*year) price.
    timepoint_parts = data.TIMEPOINT.astype(str).str.split(".", regex=False, expand=True)
    if timepoint_parts.shape[1] != 4:
        raise ValueError("Capacity pricing requires TIMEPOINT values formatted as YYYY.MM.DD.HH")
    month = pd.to_numeric(timepoint_parts[1], errors="coerce")
    if month.isna().any() or not month.between(1, 12).all():
        raise ValueError("Capacity pricing found an invalid calendar month in TIMEPOINT")
    data["month"] = month.astype(int)

    monthly = data.groupby(["province", "period", "month"], as_index=False).agg(
        SP_CNY_per_MW_month=("weighted_price", "sum"),
        annual_present_value_factor=("annual_present_value_factor", "first"))
    month_counts = monthly.groupby(["province", "period"]).month.nunique()
    if not month_counts.eq(12).all():
        raise ValueError("Monthly capacity pricing requires all 12 months for every province/period")
    if not np.isfinite(monthly.SP_CNY_per_MW_month).all() or (monthly.SP_CNY_per_MW_month < 0).any():
        raise ValueError("Monthly capacity prices must be finite and nonnegative")
    monthly["currency_to_cny"] = fx
    monthly["event_threshold_CNY_per_MW_year"] = threshold

    annual = monthly.groupby(["province", "period"], as_index=False).agg(
        SP_CNY_per_MW_year=("SP_CNY_per_MW_month", "sum"),
        annual_present_value_factor=("annual_present_value_factor", "first"))
    annual["currency_to_cny"] = fx
    annual["event_threshold_CNY_per_MW_year"] = threshold
    allocation_columns = ["load_zone", "TIMEPOINT", "province", "period", "month", "hour", "allocation_share",
                          "dual_raw_native_per_MW_PV", "annual_present_value_factor",
                          "dual_annualized_native_per_MW_year", "SP_tp_CNY_per_MW_year", "alpha"]
    write_csv(target / "capacity_allocation.csv", data[allocation_columns])
    write_csv(target / "monthly_capacity_price.csv", monthly)
    write_csv(target / "annual_capacity_price.csv", annual)
    # Union of East/West events for the single Inner Mongolia chemical contract.
    active = data.loc[
        data.alpha.eq(1), ["province", "period", "month", "hour"]
    ].drop_duplicates()
    events = []
    for (province, period, event_month), group in active.groupby(
            ["province", "period", "month"]):
        hours = sorted(group.hour.astype(int))
        start = last = hours[0]
        number = 0
        for h in hours[1:] + [None]:
            if h is not None and h == last + 4:
                last = h
                continue
            number += 1
            events.append(dict(province=province, period=period, month=event_month,
                               event_id=number,
                               start_hour=start, end_hour_exclusive=last + 4))
            start = last = h
    write_csv(target / "capacity_events.csv", pd.DataFrame(events,
        columns=["province", "period", "month", "event_id", "start_hour",
                 "end_hour_exclusive"]))
    reference_path = source / "chemical_grid_exchange_used.csv"
    output_files = ["capacity_allocation.csv", "monthly_capacity_price.csv",
                    "annual_capacity_price.csv", "capacity_events.csv"]
    if reference_path.is_file():
        reference = checked_csv(reference_path,
            ["load_zone", "TIMEPOINT", "chemical_net_reference_mw"], ["load_zone", "TIMEPOINT"])
        write_csv(target / "reference_grid_exchange.csv", reference)
        output_files.append("reference_grid_exchange.csv")
    elif scenario == "EEO":
        raise FileNotFoundError(
            f"EEO capacity signals require the frozen reference exchange: {reference_path}"
        )
    write_json(target / "capacity_signal_manifest.json", dict(
        source_scenario=scenario,
        source_run_manifest_present=manifest_path.is_file(),
        memory_formulation=manifest.get("memory_formulation", FORMULATION),
        planning_reserve_transmission_rule=manifest.get(
            "planning_reserve_transmission_rule", PLANNING_RESERVE_TRANSMISSION_RULE),
        planning_reserve_tx_firm_factor=manifest.get(
            "planning_reserve_tx_firm_factor", planning_reserve_tx_firm_factor()),
        transmission_dispatch_rule=manifest.get(
            "transmission_dispatch_rule", TRANSMISSION_DISPATCH_RULE),
        source_prr_sha256=file_hash(source / "PRR_results.csv"),
        base_load_sha256=file_hash(power_inputs / "loads.csv"), currency_to_cny=fx,
        formula=("monthly = FX * sum_month(allocation_share * alpha * raw_dual) / "
                 "annual_present_value_factor; annual = sum(monthly)"),
        files={name: file_hash(target / name) for name in output_files}))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workflow_arguments(parser, default="EEO")
    parser.add_argument("--event-threshold", type=float, default=1.0)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    print(generate_capacity_signals(args.power_inputs, args.results_dir, args.scenario,
                                    args.event_threshold, args.output_dir))


if __name__ == "__main__":
    main()
