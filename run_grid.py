"""Run Xinjiang's 2060 Monthly Firm Capacity (MFC) joint siting and 1 km allocation.

Run from the repository root with python run_grid.py --steps solve.
The downscale-only example uses the reference land capacities and needs no solver.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import pandas as pd

from craft.grid_siting import (
    MODEL_DEFAULTS, _prepare_model_data, load_input_data, solve_province,
    validate_cap_targets, validate_same_share_for_wind_pv, validate_shares,
)
from craft.grid_downscaling import downscale_results
from craft.paths import GRID_INPUTS, RESULTS_DIR

PROVINCE = "Xinjiang"
REFERENCE = GRID_INPUTS / "land_capacity_mfc_2060.csv"
PIXELS = GRID_INPUTS / "xinjiang_pixels_1km.csv.gz"


def read_inputs():
    data = load_input_data(GRID_INPUTS / "joint_siting_mfc_2060.xlsx")
    validate_cap_targets(data["cap"])
    validate_shares(data["share"])
    validate_same_share_for_wind_pv(data["share"])
    design = pd.read_csv(GRID_INPUTS / "electricity_exchange.csv").iloc[0].to_dict()
    monthly = pd.read_csv(GRID_INPUTS / "firm_capacity.csv")
    return data, design, monthly


def allocate_capacity(tables, monthly):
    """Attribute monthly firm capacity to centres and routes by optimised share."""
    for output, source, share in (
        ("industrial_capacity_by_center", "chem_to_power_share_adjusted", "share_optimized"),
        ("industrial_capacity_by_connection", "connection_capacity", "route_share"),
    ):
        columns = ["chem_load_center_id", "power_load_center_id", share]
        shares = tables[source]
        allocated = monthly.merge(shares[[c for c in columns if c in shares]], how="cross")
        allocated["allocated_K_IND_MW"] = allocated.K_IND_MW * allocated[share]
        tables[output] = allocated

    # Each bidirectional line enters once. This table has the two input
    # columns of CRAFT-hourly's GRID_DISTANCE sheet.
    routes = tables["connection_capacity"]
    weights = routes.connection_capacity_mw
    if weights.sum() > 0:
        distance = (routes.distance_km * weights).sum() / weights.sum()
        tables["GRID_DISTANCE"] = pd.DataFrame([{"province": PROVINCE, "distance_km": distance}])


def solve(folder, threads):
    import gurobipy as gp

    data, design, monthly = read_inputs()
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        tables, info = solve_province(data, PROVINCE, design, env, {"threads": threads})
    if not info["has_solution"]:
        raise RuntimeError(f"Siting ended without a feasible solution ({info['status']}).")
    allocate_capacity(tables, monthly)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(folder / (name + ".csv"), index=False)
    (folder / "solve_status.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{info['status']}, objective {info['objective_cny']:,.2f} CNY/year.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Read the model inputs without solving.")
    parser.add_argument("--steps", nargs="+", choices=("solve", "downscale"), default=["solve"],
                        help="Use downscale alone for the reference 1 km example.")
    parser.add_argument("--threads", type=int, default=MODEL_DEFAULTS["threads"])
    parser.add_argument("--output-dir", type=Path, help="Parent directory for the Xinjiang results.")
    args = parser.parse_args()
    if args.check_inputs:
        data, design, monthly = read_inputs()
        params = _prepare_model_data(data, PROVINCE, design, MODEL_DEFAULTS)
        pixels = pd.read_csv(PIXELS, usecols=["id"])
        count = pd.read_csv(REFERENCE).grid_id.nunique()
        print(f"{PROVINCE}: {len(params['land_grids'])} candidate blocks, "
              f"{design['peak_total_exchange_mw']:,.3f} MW P100, {len(monthly)} months, "
              f"{count} reference blocks, {len(pixels):,} candidate pixels.")
        return

    new_solve = "solve" in args.steps
    default_name = "MFC_2060" if new_solve else "reference_1km"
    output = args.output_dir or RESULTS_DIR / "grid" / default_name
    folder = output / PROVINCE
    if new_solve:
        solve(folder, args.threads)
    if "downscale" in args.steps:
        capacities = folder / "grid_capacity.csv"
        if new_solve:
            active = pd.read_csv(capacities)
            occupied = set(active.loc[active.capacity_mw > 0, "grid_id"])
            if occupied != set(pd.read_csv(REFERENCE).grid_id):
                raise ValueError(
                    "Siting results saved. The new sites differ from the reference pixel coverage. "
                    "Use --steps downscale alone to reproduce the reference 1 km allocation."
                )
        else:
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REFERENCE, capacities)
        downscale_results(output, PIXELS, [PROVINCE])
    print(f"Results saved in {folder}.")


if __name__ == "__main__":
    main()
