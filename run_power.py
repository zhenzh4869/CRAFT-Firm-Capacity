"""Run the national power planning and dispatch model."""
# Author: Kangxin An
# Date: 2025.01.11

import argparse
import time

import pandas as pd

from craft.capacity_exchange import (
    currency_to_cny, file_hash, read_json, validate_power_exchange, write_json,
)
from craft.paths import POWER_INPUTS, ROOT, add_workflow_arguments, exchange_inputs, power_results
from craft.power_workflow import (
    FORMULATION,
    PLANNING_RESERVE_TRANSMISSION_RULE,
    TRANSMISSION_DISPATCH_RULE,
    TX_CHECK_FILENAME,
    planning_reserve_tx_firm_factor,
    transmission_static_input_hashes,
    validate_monthly_tx_outputs,
    validate_transmission_baseline,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workflow_arguments(parser, default="POWER_ONLY")
    parser.add_argument("--min-capacity-factor", type=float, default=0.0)
    parser.add_argument("--preflight-only", action="store_true",
                        help="Check inputs and scenario dependencies without starting Julia.")
    args = parser.parse_args()

    scenario = args.scenario
    power_inputs = args.power_inputs.resolve()
    results_dir = args.results_dir.resolve()
    output_dir = power_results(results_dir, scenario)
    exchange_dir = exchange_inputs(results_dir, scenario)
    baseline_dir = power_results(results_dir, "POWER_ONLY")
    lock_monthly_tx = scenario != "POWER_ONLY"
    required = (POWER_INPUTS / "required_inputs.txt").read_text(encoding="utf-8").splitlines()
    missing = [name for name in required if not (power_inputs / name).is_file()]
    if missing:
        parser.error("National model inputs missing in " + str(power_inputs) + ": "
                     + ", ".join(missing) + ". See README.md for data access.")
    validate_power_exchange(power_inputs, results_dir, scenario)
    requirements = pd.read_csv(power_inputs / "planning_reserve_requirements.csv")
    if not requirements.prr_enforcement_timescale.eq("all_timepoints").all():
        raise ValueError("Capacity workflow requires all_timepoints PRR in base inputs")
    zones = pd.read_csv(power_inputs / "planning_reserve_requirement_zones.csv")
    load_zones = pd.read_csv(power_inputs / "load_zones.csv")
    if (zones.PLANNING_RESERVE_REQUIREMENTS.duplicated().any() or zones.LOAD_ZONE.duplicated().any()
            or set(zones.PLANNING_RESERVE_REQUIREMENTS) != set(requirements.PLANNING_RESERVE_REQUIREMENTS)
            or set(zones.LOAD_ZONE) != set(load_zones.LOAD_ZONE)):
        raise ValueError("Capacity workflow requires exactly one independent PRR for each load zone")
    fx = currency_to_cny(power_inputs)
    tx_firm_factor = planning_reserve_tx_firm_factor()
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists() and read_json(manifest_path)["scenario"] != scenario:
        raise ValueError("Output folder belongs to another scenario. Choose a separate --results-dir.")
    tx_static_hashes = transmission_static_input_hashes(power_inputs)
    baseline = validate_transmission_baseline(power_inputs, results_dir) if lock_monthly_tx else None
    if args.preflight_only:
        print(f"Power input checks passed for {scenario}. Input folder: {power_inputs}. "
              f"Transmission firm capacity factor: {tx_firm_factor}.")
        return
    manifest = dict(scenario=scenario, complete=False, currency_to_cny=fx,
                    memory_formulation=FORMULATION,
                    planning_reserve_transmission_rule=PLANNING_RESERVE_TRANSMISSION_RULE,
                    planning_reserve_tx_firm_factor=tx_firm_factor,
                    transmission_dispatch_rule=TRANSMISSION_DISPATCH_RULE,
                    transmission_energy_constraint_active=lock_monthly_tx,
                    transmission_baseline_scenario="POWER_ONLY",
                    transmission_static_input_sha256=tx_static_hashes,
                    base_load_sha256=file_hash(power_inputs / "loads.csv"),
                    financials_sha256=file_hash(power_inputs / "financials.csv"))
    if scenario != "POWER_ONLY":
        manifest["exchange_manifest_sha256"] = file_hash(exchange_dir / "exchange_manifest.json")
        manifest["tx_baseline_manifest_sha256"] = file_hash(baseline["manifest_path"])
        manifest["tx_monthly_baseline_sha256"] = file_hash(baseline["monthly_path"])
    write_json(manifest_path, manifest)
    process_started_at = time.perf_counter()
    # Defer Julia initialization until after preflight and argument parsing.
    from julia.api import Julia
    _julia_runtime = Julia(compiled_modules=False)
    from julia import Main as jl

    # Pass explicit paths to Julia so a change of working directory cannot
    # redirect inputs or mix outputs from separate scenarios.
    include_started_at = time.perf_counter()
    jl.include(str(ROOT / "craft" / "power_model.jl"))
    print(
        f"TIMING | Julia include/package loading: "
        f"{time.perf_counter() - include_started_at:.2f} s",
        flush=True,
    )
    model_started_at = time.perf_counter()
    jl.run_model(str(power_inputs), str(output_dir), str(exchange_dir), str(baseline_dir),
                 scenario, args.min_capacity_factor)
    print(
        f"TIMING | Julia model total: {time.perf_counter() - model_started_at:.2f} s",
        flush=True,
    )
    checks_started_at = time.perf_counter()
    monthly_tx_path, annual_tx_path = validate_monthly_tx_outputs(power_inputs, output_dir)
    check_path = None
    if lock_monthly_tx:
        check_path = output_dir / TX_CHECK_FILENAME
        if not check_path.is_file():
            raise RuntimeError(f"Monthly transmission constraint check was not exported: {check_path}")
        check_columns = {"period", "month", "zone_from", "zone_to", "baseline_SentMWh",
                         "actual_SentMWh", "difference_MWh"}
        actual_columns = set(pd.read_csv(check_path, nrows=0).columns)
        if not check_columns.issubset(actual_columns):
            raise RuntimeError(f"Monthly transmission check has an invalid schema: {check_path}")
    if file_hash(power_inputs / "loads.csv") != manifest["base_load_sha256"]:
        raise RuntimeError("Base loads changed during solve")
    if file_hash(power_inputs / "financials.csv") != manifest["financials_sha256"]:
        raise RuntimeError("Financial parameters changed during solve")
    if transmission_static_input_hashes(power_inputs) != manifest["transmission_static_input_sha256"]:
        raise RuntimeError("Transmission network or time-axis inputs changed during solve")
    if scenario != "POWER_ONLY":
        validate_power_exchange(power_inputs, results_dir, scenario)
        if file_hash(exchange_dir / "exchange_manifest.json") != manifest["exchange_manifest_sha256"]:
            raise RuntimeError("Chemical exchange changed during solve")
        if file_hash(baseline["manifest_path"]) != manifest["tx_baseline_manifest_sha256"]:
            raise RuntimeError("POWER_ONLY transmission baseline manifest changed during solve")
        if file_hash(baseline["monthly_path"]) != manifest["tx_monthly_baseline_sha256"]:
            raise RuntimeError("POWER_ONLY monthly transmission baseline changed during solve")
    manifest.update(complete=True,
                    tx_monthly_output_sha256=file_hash(monthly_tx_path),
                    tx_annual_output_sha256=file_hash(annual_tx_path),
                    elapsed_seconds=time.perf_counter() - process_started_at)
    if scenario == "POWER_ONLY":
        manifest["tx_monthly_baseline_sha256"] = manifest["tx_monthly_output_sha256"]
    else:
        manifest["tx_monthly_check_sha256"] = file_hash(check_path)
    write_json(manifest_path, manifest)
    print(
        f"TIMING | Power output checks: {time.perf_counter() - checks_started_at:.2f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
