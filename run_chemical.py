#!/usr/bin/env python3
"""Run CRAFT-hourly for Xinjiang using the power-only electricity prices.

Run EEO first. MFC and AFC are independent experiments using the same EEO reference.
Run from the repository root. Use --steps check-inputs to read the data without
constructing a Gurobi model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from craft.paths import CHEMICAL_INPUTS, CHEMICAL_SCENARIOS, add_workflow_arguments, chemical_results
from craft.capacity_exchange import (
    export_chemical_contract,
    file_hash,
    load_capacity_contract,
    prepare_exchange,
    read_json,
    validate_energy_template,
    validate_signals,
    write_json,
)
from craft.chemical_model import build_chemical_model, load_inputs_from_excel

PROVINCE = "Xinjiang"
PRODUCTS = ("AMM", "METH", "H2")


def get_technical_settings():
    """Technical assumptions shared by the three chemical scenarios."""
    return {
        "seasonal": True,
        "max_load_interact": 0.3,
        "buy_equal_sale": False,
        "HCCGT_open": True,
        "coup": True,
        "green_match_mode": "annual",
        "annual_grid_export_share_max": {y: 0.20 for y in (2030, 2040, 2050, 2060)},
    }


def get_scenario_config(scenario):
    """MFC and AFC credit export and reductions in positive EEO net imports."""
    if scenario not in CHEMICAL_SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    if scenario == "EEO":
        return {
            "capacity_accounting_mode": "none",
            "capacity_reference_mode": "self",
            "capacity_signal_source_scenario": None,
            "capacity_contract_resolution": "monthly",
        }
    return {
        "capacity_accounting_mode": "full_export_plus_reduction_from_EEO",
        "capacity_reference_mode": "positive_import_from_EEO",
        "capacity_signal_source_scenario": "EEO",
        "capacity_contract_resolution": "annual" if scenario == "AFC" else "monthly",
    }


def capacity_inputs(args, scenario_cfg, product, years, metadata):
    """Read the product's reference net imports and the common power-sector signals."""
    if args.scenario == "EEO":
        return {}
    ref = args.reference_result_dir
    if args.chemical_result_dir.resolve() == ref.resolve():
        raise ValueError("MFC and AFC must not overwrite the EEO output directory.")
    ref_file = ref / PROVINCE / f"{product}_run.json"
    if not ref_file.is_file():
        raise FileNotFoundError(f"Run EEO for {product} before {args.scenario}. Missing {ref_file}")
    reference = read_json(ref_file)
    if not reference.get("complete") or reference.get("scenario") != "EEO":
        raise ValueError(f"Incomplete EEO reference for {product}")
    for name in ("template_sha256", "config_fingerprint", "energy_price_metadata_sha256"):
        if reference.get(name) != metadata[name]:
            raise ValueError(f"Use the same workbook, electricity prices and settings as EEO for {product}.")
    return load_capacity_contract(
        args.capacity_signal_dir, ref, PROVINCE, product, years,
        expected_source_scenario=scenario_cfg["capacity_signal_source_scenario"],
        reference_mode=scenario_cfg["capacity_reference_mode"],
        contract_resolution=scenario_cfg["capacity_contract_resolution"],
    )


def write_assets(path, variables):
    """Save installed capacity and additions in the model's native units."""
    units = {"HS": "t H2", "NH3": "t/h", "MeOH-CH": "t/h", "MeOH-CO2": "t/h"}
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["technology", "year", "installed", "additions", "unit"])
        for (tech, year), installed in variables["Kcap"].items():
            writer.writerow([tech, year, installed.X, variables["A"][tech, year].X, units.get(tech, "MW")])
        for year, installed in variables["K_grid"].items():
            writer.writerow(["grid", year, installed.X, variables["A_grid"][year].X, "MW"])


def run_chemical_model_pipeline(args, check_only=False):
    """Apply one technical configuration to the selected products separately."""
    scenario = args.scenario
    cfg = get_technical_settings()
    scenario_cfg = get_scenario_config(scenario)
    validate_energy_template(args.input_template, args.energy_price_metadata)
    data = load_inputs_from_excel(args.input_template, province=PROVINCE)
    print(f"{PROVINCE} | {scenario} | years {data['Y']} | {len(data['pi_buy']):,} hourly prices")
    metadata = dict(
        scenario=scenario,
        template_sha256=file_hash(args.input_template),
        config_fingerprint=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        technical_settings=cfg,
        capacity_accounting_mode=scenario_cfg["capacity_accounting_mode"],
        capacity_reference_mode=scenario_cfg["capacity_reference_mode"],
        capacity_signal_source_scenario=scenario_cfg["capacity_signal_source_scenario"],
        chemical_settings_source="get_technical_settings",
        comparison_settings_scenario="EEO" if scenario != "EEO" else None,
        capacity_contract_resolution=scenario_cfg["capacity_contract_resolution"] + "_4h_average",
        energy_price_metadata_sha256=file_hash(args.energy_price_metadata),
        capacity_signal_sha256=None,
    )
    if scenario != "EEO" or check_only:
        validate_signals(args.capacity_signal_dir, "EEO")
        if scenario != "EEO":
            metadata["capacity_signal_sha256"] = file_hash(
                args.capacity_signal_dir / "capacity_signal_manifest.json"
            )
    model_settings = dict(cfg)
    model_settings["annual_demand_only"] = model_settings.pop("seasonal")
    folder = args.chemical_result_dir / PROVINCE
    for chem in args.chemicals:
        contract = capacity_inputs(args, scenario_cfg, chem, data["Y"], metadata)
        if check_only:
            print(f"{chem} inputs verified.")
            continue

        write_json(folder / f"{chem}_run.json", {"scenario": scenario, "complete": False})
        model, variables = build_chemical_model(
            **data, **model_settings, **contract, WS_POT_upper=0.3, c=chem,
            model_name=f"chemical_operations_{scenario}_{PROVINCE}_{chem}",
        )
        try:
            model.optimize()
            if model.SolCount == 0:
                raise RuntimeError(f"No solution for {chem}. Solver status {model.Status}.")
            if args.save_solution:
                model.write(str(folder / f"{chem}.sol"))
            write_assets(folder / f"{chem}_assets.csv", variables)
            if file_hash(args.input_template) != metadata["template_sha256"]:
                raise RuntimeError("Chemical workbook changed during the solve.")
            export_chemical_contract(
                args.chemical_result_dir, PROVINCE, chem, model, variables, data,
                dict(metadata, objective_CNY_discounted=float(model.ObjVal)),
            )
            print(f"{chem} results saved to {folder}")
        finally:
            model.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_workflow_arguments(parser, default="EEO", chemical=True)
    parser.add_argument("--steps", nargs="+", default=["solve"],
                        choices=("check-inputs", "solve", "prepare-inputs"),
                        help="Check data, solve the chemical model, or prepare inputs for the power model.")
    parser.add_argument("--chemicals", nargs="+", choices=PRODUCTS, default=list(PRODUCTS),
                        help="Product groups to solve. Default is all three.")
    parser.add_argument("--input-template", type=Path, default=CHEMICAL_INPUTS / "xinjiang_hourly.xlsx")
    parser.add_argument("--energy-price-metadata", type=Path, default=CHEMICAL_INPUTS / "electricity_price_metadata.json")
    parser.add_argument("--capacity-signal-dir", type=Path, default=CHEMICAL_INPUTS / "capacity_signals")
    parser.add_argument("--reference-result-dir", type=Path, help="Override the EEO reference directory.")
    parser.add_argument("--chemical-result-dir", type=Path, help="Override the scenario output directory.")
    parser.add_argument("--save-solution", action="store_true", help="Also save Gurobi .sol files.")
    args = parser.parse_args()
    if len(set(args.chemicals)) != len(args.chemicals):
        parser.error("Select each product group once.")
    if "check-inputs" in args.steps and len(args.steps) > 1:
        parser.error("Run check-inputs separately.")
    if args.chemical_result_dir is None:
        args.chemical_result_dir = chemical_results(args.results_dir, args.scenario)
    if args.reference_result_dir is None:
        args.reference_result_dir = chemical_results(args.results_dir, "EEO")
    if "check-inputs" in args.steps:
        run_chemical_model_pipeline(args, check_only=True)
        print("Input check complete. No solver was started.")
        return
    if "solve" in args.steps:
        run_chemical_model_pipeline(args)
    if "prepare-inputs" in args.steps:
        cfg = get_scenario_config(args.scenario)
        use_capacity = args.scenario != "EEO"
        prepare_exchange(
            args.power_inputs, args.results_dir,
            args.scenario, args.chemical_result_dir, [PROVINCE], args.chemicals,
            reference_dir=args.reference_result_dir if use_capacity else None,
            signal_dir=args.capacity_signal_dir if use_capacity else None,
            capacity_reference_mode=cfg["capacity_reference_mode"],
            capacity_signal_source_scenario=cfg["capacity_signal_source_scenario"],
            capacity_contract_resolution=cfg["capacity_contract_resolution"],
        )


if __name__ == "__main__":
    main()
