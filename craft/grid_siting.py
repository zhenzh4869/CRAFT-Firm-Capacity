"""Provincial joint siting with full-peak (P100) bidirectional connections.

The power and chemical sectors share a land resource constraint. A single
line rating accommodates imports and exports using fixed annual route shares
and the maximum gross exchange across 8,760 hours.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import math

import pandas as pd


# =========================================================
# Geometry and input normalisation
# =========================================================
def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """
    Return the great-circle distance between two points in kilometres.
    """
    r = 6371.0
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    c = 2 * math.asin(math.sqrt(a))
    return r * c


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_and_validate_sector(x: str) -> str:
    x = str(x).strip().lower()
    if x not in {"power", "chem"}:
        raise ValueError(f"Expected sector 'power' or 'chem', received {x}")
    return x


def normalize_and_validate_tech(x: str) -> str:
    x = str(x).strip().lower()
    if x not in {"wind", "pv"}:
        raise ValueError(f"Expected tech 'wind' or 'pv', received {x}")
    return x


# =========================================================
# Input loading and validation
# =========================================================
def load_input_data(xlsx_path: str) -> Dict[str, pd.DataFrame]:
    """
    Read and validate the joint siting workbook.
    """
    xlsx_path = Path(xlsx_path)
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Input file not found: {xlsx_path}")

    required_sheets = [
        "grid_resource",
        "wind_offshore_resource",
        "cap_target",
        "load_centers",
        "load_share",
        "gen_target_GWh",
    ]
    xls = pd.ExcelFile(xlsx_path)

    for s in required_sheets:
        if s not in xls.sheet_names:
            raise ValueError(f"Missing worksheet: {s}")

    df_grid = pd.read_excel(xlsx_path, sheet_name="grid_resource")
    df_off = pd.read_excel(xlsx_path, sheet_name="wind_offshore_resource")
    df_cap = pd.read_excel(xlsx_path, sheet_name="cap_target")
    df_load = pd.read_excel(xlsx_path, sheet_name="load_centers")
    df_share = pd.read_excel(xlsx_path, sheet_name="load_share")
    df_gen_target = pd.read_excel(xlsx_path, sheet_name="gen_target_GWh")
    # Cross-sector exchange is supplied by electricity_exchange.csv.
    xls.close()

    # -----------------------------
    # grid_resource
    # -----------------------------
    for col in ["province", "grid_id"]:
        if col not in df_grid.columns:
            raise ValueError(f"grid_resource is missing column {col}")
    for col in ["lon", "lat", "pot_wind", "pot_pv", "cf_wind", "cf_pv", "lcoe_wind", "lcoe_pv"]:
        if col not in df_grid.columns:
            raise ValueError(f"grid_resource is missing column {col}")

    # -----------------------------
    # wind_offshore_resource
    # -----------------------------
    for col in ["province", "grid_id"]:
        if col not in df_off.columns:
            raise ValueError(f"wind_offshore_resource is missing column {col}")
    for col in ["lon", "lat", "pot_wind_offshore", "cf_wind_offshore", "lcoe_wind_offshore"]:
        if col not in df_off.columns:
            raise ValueError(f"wind_offshore_resource is missing column {col}")

    # -----------------------------
    # cap_target
    # -----------------------------
    for col in ["province", "sector", "cap_wind_mw", "cap_pv_mw", "cap_wind_offshore_mw"]:
        if col not in df_cap.columns:
            raise ValueError(f"cap_target is missing column {col}")

    # -----------------------------
    # load_centers
    # -----------------------------
    for col in ["province", "sector", "load_center_id", "lon", "lat"]:
        if col not in df_load.columns:
            raise ValueError(f"load_centers is missing column {col}")

    # -----------------------------
    # load_share
    # -----------------------------
    for col in ["province", "sector", "tech", "load_center_id", "share"]:
        if col not in df_share.columns:
            raise ValueError(f"load_share is missing column {col}")

    # -----------------------------
    # gen_target_GWh
    # -----------------------------
    for col in ["province", "sector", "gen_wind_gwh", "gen_pv_gwh", "gen_wind_offshore_gwh"]:
        if col not in df_gen_target.columns:
            raise ValueError(f"gen_target_GWh is missing column {col}")

    # Normalise sector and technology names.
    df_cap["sector"] = df_cap["sector"].map(normalize_and_validate_sector)
    df_load["sector"] = df_load["sector"].map(normalize_and_validate_sector)
    df_share["sector"] = df_share["sector"].map(normalize_and_validate_sector)
    df_share["tech"] = df_share["tech"].map(normalize_and_validate_tech)
    df_gen_target["sector"] = df_gen_target["sector"].map(normalize_and_validate_sector)

    # Read all identifiers as strings.
    df_grid["province"] = df_grid["province"].astype(str)
    df_grid["grid_id"] = df_grid["grid_id"].astype(str)

    df_off["province"] = df_off["province"].astype(str)
    df_off["grid_id"] = df_off["grid_id"].astype(str)

    df_cap["province"] = df_cap["province"].astype(str)

    df_load["province"] = df_load["province"].astype(str)
    df_load["load_center_id"] = df_load["load_center_id"].astype(str)

    df_share["province"] = df_share["province"].astype(str)
    df_share["load_center_id"] = df_share["load_center_id"].astype(str)

    # Check that each required table has data.
    if df_grid.empty:
        raise ValueError("grid_resource is empty")
    if df_cap.empty:
        raise ValueError("cap_target is empty")
    if df_load.empty:
        raise ValueError("load_centers is empty")
    if df_share.empty:
        raise ValueError("load_share is empty")

    return {
        "grid": df_grid,
        "offshore": df_off,
        "cap": df_cap,
        "gen_target": df_gen_target,
        "load": df_load,
        "share": df_share,
    }


def validate_shares(df_share: pd.DataFrame, tol: float = 1e-6) -> None:
    """
    Check that shares sum to one for each province, sector and technology.
    The two technology categories are wind (onshore and offshore combined) and pv.
    """
    grouped = (
        df_share.groupby(["province", "sector", "tech"], as_index=False)["share"]
        .sum()
        .rename(columns={"share": "share_sum"})
    )

    bad = grouped[(grouped["share_sum"] - 1.0).abs() > tol]
    if not bad.empty:
        raise ValueError(
            "Shares in load_share must sum to one for each (province, sector, tech).\n"
            f"{bad.to_string(index=False)}"
        )


def validate_cap_targets(df_cap: pd.DataFrame) -> None:
    """
    Check that each province and sector has a unique capacity target.
    """
    dup = df_cap.groupby(["province", "sector"]).size().reset_index(name="n")
    dup = dup[dup["n"] > 1]
    if not dup.empty:
        raise ValueError(
            "Duplicate (province, sector) rows in cap_target.\n"
            f"{dup.to_string(index=False)}"
        )


def validate_same_share_for_wind_pv(df_share: pd.DataFrame, tol: float = 1e-6) -> None:
    """
    Check that wind and PV shares match for each sector and load centre in a province.
    """
    pivot = (
        df_share.pivot_table(
            index=["province", "sector", "load_center_id"],
            columns="tech",
            values="share",
            aggfunc="sum"
        )
        .reset_index()
    )

    if "wind" not in pivot.columns or "pv" not in pivot.columns:
        raise ValueError("load_share must include both wind and pv shares.")

    bad = pivot[(pivot["wind"] - pivot["pv"]).abs() > tol]
    if not bad.empty:
        raise ValueError(
            "Cross-sector electricity exchange requires matching wind and pv shares.\n"
            f"{bad.to_string(index=False)}"
        )


# =========================================================
# Provincial model inputs
# =========================================================
def build_province_data(
    province: str,
    data: Dict[str, pd.DataFrame],
    fixed_cost_power: float,
    fixed_cost_chem: float,
    c_ene_power: float,
    c_ene_chem: float,
    c_ene_ctp: float,
    ctp_utilization: float,
    chem_share_lb_factor: float,
    chem_share_ub_factor: float,
) -> Dict:
    """
    Build model inputs for one province.
    """
    df_grid = data["grid"].copy()
    df_off = data["offshore"].copy()
    df_cap = data["cap"].copy()
    df_load = data["load"].copy()
    df_share = data["share"].copy()
    df_gen_target = data["gen_target"].copy()
    df_ctp = data["ctp"].copy()

    dg = df_grid[df_grid["province"] == province].copy()
    doff = df_off[df_off["province"] == province].copy()
    dc = df_cap[df_cap["province"] == province].copy()
    dl = df_load[df_load["province"] == province].copy()
    ds = df_share[df_share["province"] == province].copy()
    dgen = df_gen_target[df_gen_target["province"] == province].copy()
    dctp = df_ctp[df_ctp["province"] == province].copy()

    if dg.empty:
        raise ValueError(f"{province}: grid_resource has no records.")
    if dc.empty:
        raise ValueError(f"{province}: cap_target has no records.")

    all_sectors = ["power", "chem"]
    share_techs = ["wind", "pv"]

    # -----------------------------
    # Read capacity targets.
    # -----------------------------
    cap_dict = {}
    for s in all_sectors:
        row = dc[dc["sector"] == s]
        if row.empty:
            cap_dict[(s, "wind_land")] = 0.0
            cap_dict[(s, "pv")] = 0.0
            cap_dict[(s, "wind_offshore")] = 0.0
        else:
            if len(row) > 1:
                raise ValueError(f"{province}: Duplicate cap_target entries for sector {s}.")
            row = row.iloc[0]
            cap_dict[(s, "wind_land")] = float(row["cap_wind_mw"])
            cap_dict[(s, "pv")] = float(row["cap_pv_mw"])
            cap_dict[(s, "wind_offshore")] = float(row["cap_wind_offshore_mw"])

    # -----------------------------
    # Read generation targets.
    # -----------------------------
    gen_target_dict = {}
    for s in all_sectors:
        row = dgen[dgen["sector"] == s]
        if row.empty:
            gen_target_dict[(s, "wind_land")] = 0.0
            gen_target_dict[(s, "pv")] = 0.0
            gen_target_dict[(s, "wind_offshore")] = 0.0
        else:
            row = row.iloc[0]
            gen_target_dict[(s, "wind_land")] = float(row["gen_wind_gwh"]) * 1000.0
            gen_target_dict[(s, "pv")] = float(row["gen_pv_gwh"]) * 1000.0
            gen_target_dict[(s, "wind_offshore")] = float(row["gen_wind_offshore_gwh"]) * 1000.0

    # -----------------------------
    # Read annual electricity exports from the chemical sector to the grid.
    # -----------------------------
    if dctp.empty:
        ctp_mwh = 0.0
    else:
        if len(dctp) > 1:
            raise ValueError(f"{province}: Expected a single ctp_MWh record per province.")
        ctp_mwh = float(dctp.iloc[0]["ctp_MWh"])

    # -----------------------------
    # Load centres by sector
    # -----------------------------
    load_centers_all = {
        s: dl[dl["sector"] == s]["load_center_id"].astype(str).tolist()
        for s in all_sectors
    }

    # -----------------------------
    # Identify active sectors.
    # -----------------------------
    active_sectors = []
    for s in all_sectors:
        has_load = len(load_centers_all[s]) > 0
        target_sum = (
            cap_dict[(s, "wind_land")]
            + cap_dict[(s, "pv")]
            + cap_dict[(s, "wind_offshore")]
        )

        if has_load:
            active_sectors.append(s)
        else:
            if abs(target_sum) <= 1e-9:
                print(f"{province}: Skipping sector {s} with no load centres and a zero capacity target.")
            else:
                raise ValueError(
                    f"{province}: Sector {s} has no load centres but a nonzero capacity target "
                    f"(wind_land={cap_dict[(s, 'wind_land')]}, "
                    f"pv={cap_dict[(s, 'pv')]}, "
                    f"wind_offshore={cap_dict[(s, 'wind_offshore')]}). This makes the model infeasible."
                )

    if len(active_sectors) == 0:
        raise ValueError(f"{province}: No valid data for either sector.")

    if ctp_mwh > 1e-9:
        if "power" not in active_sectors or "chem" not in active_sectors:
            raise ValueError(f"{province}: Positive ctp_MWh requires load centres in both the power and chemical sectors.")

    load_centers = {s: load_centers_all[s] for s in active_sectors}

    # -----------------------------
    # Onshore cells
    # -----------------------------
    land_grids = dg["grid_id"].astype(str).tolist()

    # -----------------------------
    # Offshore cells
    # -----------------------------
    offshore_grids = doff["grid_id"].astype(str).tolist()

    # -----------------------------
    # Onshore cell parameters
    # -----------------------------
    pot_land_wind = {}
    pot_pv = {}
    cf_land_wind = {}
    cf_pv = {}
    lcoe_land_wind = {}
    lcoe_pv = {}
    land_lonlat = {}

    for _, row in dg.iterrows():
        g = str(row["grid_id"])
        land_lonlat[g] = (float(row["lon"]), float(row["lat"]))

        pot_land_wind[g] = float(row["pot_wind"])
        pot_pv[g] = float(row["pot_pv"])

        cf_land_wind[g] = float(row["cf_wind"])
        cf_pv[g] = float(row["cf_pv"])

        lcoe_land_wind[g] = float(row["lcoe_wind"])
        lcoe_pv[g] = float(row["lcoe_pv"])

    # -----------------------------
    # Offshore cell parameters
    # -----------------------------
    pot_offshore_wind = {}
    cf_offshore_wind = {}
    lcoe_offshore_wind = {}
    offshore_lonlat = {}

    for _, row in doff.iterrows():
        h = str(row["grid_id"])
        offshore_lonlat[h] = (float(row["lon"]), float(row["lat"]))

        pot_offshore_wind[h] = float(row["pot_wind_offshore"])
        cf_offshore_wind[h] = float(row["cf_wind_offshore"])
        lcoe_offshore_wind[h] = float(row["lcoe_wind_offshore"])

    # -----------------------------
    # Load centre coordinates
    # -----------------------------
    load_lonlat = {}
    for _, row in dl.iterrows():
        s = row["sector"]
        if s not in active_sectors:
            continue
        n = str(row["load_center_id"])
        load_lonlat[(s, n)] = (float(row["lon"]), float(row["lat"]))

    # -----------------------------
    # Load shares for wind and PV
    # -----------------------------
    omega = {}
    for s in active_sectors:
        for k in share_techs:
            sub = ds[(ds["sector"] == s) & (ds["tech"] == k)].copy()

            if sub.empty:
                raise ValueError(f"{province}: Missing load_share data for sector={s}, tech={k}.")

            share_centers = set(sub["load_center_id"].astype(str).tolist())
            load_center_set = set(load_centers[s])
            if share_centers != load_center_set:
                raise ValueError(
                    f"{province}: For sector={s}, tech={k}, load_share and load_centers "
                    f"list different load centres.\n"
                    f"load_share: {sorted(share_centers)}\n"
                    f"load_centers: {sorted(load_center_set)}"
                )

            for _, row in sub.iterrows():
                n = str(row["load_center_id"])
                omega[(s, n, k)] = float(row["share"])

    # -----------------------------
    # Use the common wind and PV shares for cross-sector exchange.
    # -----------------------------
    omega_chem_export = {}
    omega_power_import = {}

    if "chem" in active_sectors:
        sub_chem = ds[(ds["sector"] == "chem") & (ds["tech"] == "wind")].copy()
        for _, row in sub_chem.iterrows():
            omega_chem_export[str(row["load_center_id"])] = float(row["share"])

    if "power" in active_sectors:
        sub_power = ds[(ds["sector"] == "power") & (ds["tech"] == "wind")].copy()
        for _, row in sub_power.iterrows():
            omega_power_import[str(row["load_center_id"])] = float(row["share"])

    chem_share_bounds = {}
    for nc, reference_share in omega_chem_export.items():
        chem_share_bounds[nc] = (
            chem_share_lb_factor * reference_share,
            chem_share_ub_factor * reference_share
        )

    # -----------------------------
    # Distances from onshore cells to load centres
    # -----------------------------
    dist_land = {}
    for g in land_grids:
        glon, glat = land_lonlat[g]
        for s in active_sectors:
            for n in load_centers[s]:
                llon, llat = load_lonlat[(s, n)]
                dist_land[(g, s, n)] = haversine_km(glon, glat, llon, llat)

    # -----------------------------
    # Distances from offshore cells to load centres
    # -----------------------------
    dist_offshore = {}
    for h in offshore_grids:
        hlon, hlat = offshore_lonlat[h]
        for s in active_sectors:
            for n in load_centers[s]:
                llon, llat = load_lonlat[(s, n)]
                dist_offshore[(h, s, n)] = haversine_km(hlon, hlat, llon, llat)

    # -----------------------------
    # Distances from chemical to power load centres
    # -----------------------------
    dist_ctp = {}
    if "chem" in active_sectors and "power" in active_sectors:
        for nc in load_centers["chem"]:
            clon, clat = load_lonlat[("chem", nc)]
            for np_ in load_centers["power"]:
                plon, plat = load_lonlat[("power", np_)]
                dist_ctp[(nc, np_)] = haversine_km(clon, clat, plon, plat)

    # -----------------------------
    # Fixed and distance-dependent costs
    # -----------------------------
    F_land = {}
    for g in land_grids:
        if "power" in active_sectors:
            F_land[(g, "power")] = float(fixed_cost_power)
        if "chem" in active_sectors:
            F_land[(g, "chem")] = float(fixed_cost_chem)

    F_offshore = {}
    for h in offshore_grids:
        if "power" in active_sectors:
            F_offshore[(h, "power")] = float(fixed_cost_power)
        if "chem" in active_sectors:
            F_offshore[(h, "chem")] = float(fixed_cost_chem)

    c_ene = {}
    if "power" in active_sectors:
        c_ene["power"] = float(c_ene_power)
    if "chem" in active_sectors:
        c_ene["chem"] = float(c_ene_chem)

    # -----------------------------
    # Check capacity targets against resource potential.
    # -----------------------------
    total_land_wind = sum(pot_land_wind[g] for g in land_grids)
    total_pv = sum(pot_pv[g] for g in land_grids)
    total_offshore = sum(pot_offshore_wind[h] for h in offshore_grids)

    for s in active_sectors:
        if cap_dict[(s, "wind_land")] > total_land_wind + 1e-9:
            raise ValueError(
                f"{province}: The {s} onshore wind target of {cap_dict[(s, 'wind_land')]} MW "
                f"exceeds the provincial potential of {total_land_wind} MW."
            )
        if cap_dict[(s, "pv")] > total_pv + 1e-9:
            raise ValueError(
                f"{province}: The {s} PV target of {cap_dict[(s, 'pv')]} MW "
                f"exceeds the provincial potential of {total_pv} MW."
            )
        if cap_dict[(s, "wind_offshore")] > total_offshore + 1e-9:
            raise ValueError(
                f"{province}: The {s} offshore wind target of {cap_dict[(s, 'wind_offshore')]} MW "
                f"exceeds the provincial potential of {total_offshore} MW."
            )

    # -----------------------------
    # Check generation targets against resource potential.
    # -----------------------------
    total_pot_gen_land_wind = sum(pot_land_wind[g] * 8760.0 * cf_land_wind[g] for g in land_grids)
    total_pot_gen_pv = sum(pot_pv[g] * 8760.0 * cf_pv[g] for g in land_grids)
    total_pot_gen_offshore = sum(pot_offshore_wind[h] * 8760.0 * cf_offshore_wind[h] for h in offshore_grids)

    for s in active_sectors:
        if gen_target_dict[(s, "wind_land")] > total_pot_gen_land_wind + 1e-6:
            raise ValueError(f"{province}: The {s} onshore wind generation target exceeds the provincial potential.")
        if gen_target_dict[(s, "pv")] > total_pot_gen_pv + 1e-6:
            print(gen_target_dict[(s, "pv")], total_pot_gen_pv)
            raise ValueError(f"{province}: The {s} PV generation target exceeds the provincial potential.")
        if gen_target_dict[(s, "wind_offshore")] > total_pot_gen_offshore + 1e-6:
            raise ValueError(f"{province}: The {s} offshore wind generation target exceeds the provincial potential.")

    return {
        "province": province,
        "sectors": active_sectors,
        "load_centers": load_centers,

        "land_grids": land_grids,
        "offshore_grids": offshore_grids,

        "pot_land_wind": pot_land_wind,
        "pot_pv": pot_pv,
        "pot_offshore_wind": pot_offshore_wind,

        "cf_land_wind": cf_land_wind,
        "cf_pv": cf_pv,
        "cf_offshore_wind": cf_offshore_wind,

        "lcoe_land_wind": lcoe_land_wind,
        "lcoe_pv": lcoe_pv,
        "lcoe_offshore_wind": lcoe_offshore_wind,

        "omega": omega,
        "omega_chem_export": omega_chem_export,
        "omega_power_import": omega_power_import,
        "chem_share_bounds": chem_share_bounds,

        "dist_land": dist_land,
        "dist_offshore": dist_offshore,
        "dist_ctp": dist_ctp,

        "cap_target": cap_dict,
        "gen_target": gen_target_dict,
        "ctp_mwh": ctp_mwh,
        "F_land": F_land,
        "F_offshore": F_offshore,
        "c_ene": c_ene,
        "c_ene_ctp": float(c_ene_ctp),
        "ctp_utilization": float(ctp_utilization),

        "grid_info": dg.copy(),
        "offshore_info": doff.copy(),
        "load_info": dl.copy(),
    }


# =========================================================
# Provincial model formulation and solution

TECHS = ("wind_land", "pv", "wind_offshore")
MODEL_DEFAULTS = {
    "threads": 8,
    "time_limit": 3600.0,
    "mip_gap": 0.0003,
    "line_capex": 5500.0,
    "crf": 0.05,
    "fixed_cost_power": 10_000_000.0,
    "fixed_cost_chem": 10_000_000.0,
    "chem_share_lb_factor": 0.01,
    "chem_share_ub_factor": 10.0,
    "log_to_console": False,
}


def _prepare_model_data(input_data, province, exchange_design, options):
    """Combine the siting targets with annual and peak electricity exchange."""
    data = dict(input_data)
    data["ctp"] = pd.DataFrame([{
        "province": province,
        "ctp_MWh": float(exchange_design["annual_sell_mwh"]),
    }])
    annual_line_cost = options["line_capex"] * options["crf"]
    prepared = build_province_data(
        province, data, options["fixed_cost_power"], options["fixed_cost_chem"],
        annual_line_cost / 8760.0, annual_line_cost / 8760.0,
        annual_line_cost / 8760.0, 1.0,
        options["chem_share_lb_factor"], options["chem_share_ub_factor"],
    )
    prepared["exchange_design"] = dict(exchange_design)
    prepared["exchange_design"]["design_capacity_mw"] = float(exchange_design["peak_total_exchange_mw"])
    prepared["exchange_design"]["capacity_design"] = "P100"
    prepared["annual_line_cost_per_mw_km"] = annual_line_cost
    return prepared


def build_model(prov_data, env, options=None):
    """Build, but do not solve, the MILP. Caller owns the returned model.

    Objective units are million CNY/year to improve numerical scaling.
    Monetary result tables are converted back to CNY/year.
    """
    import gurobipy as gp
    from gurobipy import GRB

    opt = dict(MODEL_DEFAULTS)
    opt.update(options or {})
    p = prov_data
    sectors = p["sectors"]
    centers = p["load_centers"]
    annual_line_cost = p["annual_line_cost_per_mw_km"]
    grids = {
        "wind_land": p["land_grids"], "pv": p["land_grids"],
        "wind_offshore": p["offshore_grids"],
    }
    potentials = {"wind_land": p["pot_land_wind"], "pv": p["pot_pv"],
                  "wind_offshore": p["pot_offshore_wind"]}
    cfs = {"wind_land": p["cf_land_wind"], "pv": p["cf_pv"],
           "wind_offshore": p["cf_offshore_wind"]}
    lcoes = {"wind_land": p["lcoe_land_wind"], "pv": p["lcoe_pv"],
             "wind_offshore": p["lcoe_offshore_wind"]}
    distances = {r: p["dist_offshore"] if r == "wind_offshore" else p["dist_land"]
                 for r in TECHS}
    model = gp.Model("joint_siting_" + p["province"], env=env)
    model.Params.Threads = int(opt["threads"])
    model.Params.TimeLimit = float(opt["time_limit"])
    model.Params.MIPGap = float(opt["mip_gap"])
    model.Params.LogToConsole = int(bool(opt["log_to_console"]))
    if opt.get("log_file"):
        model.Params.LogFile = str(opt["log_file"])

    y_land = model.addVars(p["land_grids"], sectors, vtype=GRB.BINARY, name="y_land")
    y_offshore = model.addVars(p["offshore_grids"], sectors,
                               vtype=GRB.BINARY, name="y_offshore")
    x, e = {}, {}
    for r in TECHS:
        x[r] = model.addVars(grids[r], sectors, lb=0.0, name="x_" + r)
        # Zero-CF arcs carry no energy.  Avoid artificial 1/1e-12 objective
        # coefficients on those provably-zero variables.
        arcs = [(g, n, s) for g in grids[r] for s in sectors
                for n in centers[s]]
        e[r] = model.addVars(arcs, lb=0.0, name="e_" + r)
        for g in grids[r]:
            for s in sectors:
                y = y_offshore[g, s] if r == "wind_offshore" else y_land[g, s]
                model.addConstr(x[r][g, s] <= potentials[r][g] * y,
                                name="cap_link_{}[{},{}]".format(r, g, s))
                if r == "pv" and cfs[r][g] < 0.1:
                    model.addConstr(x[r][g, s] == 0, name="cf_threshold_pv[{},{}]".format(g, s))
                model.addConstr(
                    gp.quicksum(e[r][g, n, s] for n in centers[s])
                    == 8760.0 * cfs[r][g] * x[r][g, s],
                    name="generation_allocation_{}[{},{}]".format(r, g, s))
    if len(sectors) >= 2:
        for g in p["land_grids"]:
            model.addConstr(gp.quicksum(y_land[g, s] for s in sectors) <= 1,
                            name="one_sector_land[{}]".format(g))
        for g in p["offshore_grids"]:
            model.addConstr(gp.quicksum(y_offshore[g, s] for s in sectors) <= 1,
                            name="one_sector_offshore[{}]".format(g))

    # Both lower bounds intentionally remain lower bounds.
    for s in sectors:
        for r in TECHS:
            model.addConstr(gp.quicksum(x[r][g, s] for g in grids[r])
                            >= p["cap_target"][s, r], name="capacity_target[{},{}]".format(s, r))
            model.addConstr(gp.quicksum(8760.0 * cfs[r][g] * x[r][g, s] for g in grids[r])
                            >= p["gen_target"][s, r], name="generation_target[{},{}]".format(s, r))

    has_network = "chem" in sectors and "power" in sectors
    alpha, route_share, connection_capacity = {}, {}, {}
    if has_network:
        alpha = model.addVars(centers["chem"], lb=0.0, ub=1.0, name="alpha_ctp")
        route_share = model.addVars(centers["chem"], centers["power"],
                                   lb=0.0, ub=1.0, name="route_share")
        connection_capacity = model.addVars(centers["chem"], centers["power"],
                                            lb=0.0, name="connection_capacity_mw")
        model.addConstr(gp.quicksum(alpha.values()) == 1.0, name="alpha_sum")
        max_initial_share = max(p["omega_chem_export"].values())
        for i in centers["chem"]:
            lb, ub = p["chem_share_bounds"][i]
            model.addConstr(alpha[i] >= lb, name="alpha_lb[{}]".format(i))
            model.addConstr(alpha[i] <= ub, name="alpha_ub[{}]".format(i))
            model.addConstr(alpha[i] <= max_initial_share, name="alpha_max_initial[{}]".format(i))
            # Retain the legacy zero-demand share rule exactly.
            if p["gen_target"]["chem", "pv"] <= 1e-2 and p["gen_target"]["chem", "wind_land"] <= 1e-2:
                model.addConstr(alpha[i] == p["omega_chem_export"][i], name="alpha_zero_demand[{}]".format(i))
            model.addConstr(gp.quicksum(route_share[i, j] for j in centers["power"]) == alpha[i],
                            name="route_chemical_share[{}]".format(i))
        for j in centers["power"]:
            model.addConstr(gp.quicksum(route_share[i, j] for i in centers["chem"])
                            == p["omega_power_import"][j], name="route_power_share[{}]".format(j))
        design = float(p["exchange_design"]["peak_total_exchange_mw"])
        for i in centers["chem"]:
            for j in centers["power"]:
                model.addConstr(connection_capacity[i, j] >= design * route_share[i, j],
                                name="peak_connection_capacity[{},{}]".format(i, j))

    # Original node-specific capacity and generation lower bounds are kept.
    for s in sectors:
        for n in centers[s]:
            wind_share = alpha[n] if s == "chem" and has_network else p["omega"][s, n, "wind"]
            pv_share = alpha[n] if s == "chem" and has_network else p["omega"][s, n, "pv"]
            model.addConstr(
                gp.quicksum(e[r][g, n, s] for r in ("wind_land", "wind_offshore") for g in grids[r])
                >= wind_share * (p["gen_target"][s, "wind_land"] + p["gen_target"][s, "wind_offshore"]),
                name="node_wind_generation[{},{}]".format(s, n))
            model.addConstr(gp.quicksum(e["pv"][g, n, s] for g in grids["pv"])
                            >= pv_share * p["gen_target"][s, "pv"],
                            name="node_pv_generation[{},{}]".format(s, n))
            for r in TECHS:
                share = pv_share if r == "pv" else wind_share
                model.addConstr(
                    gp.quicksum(e[r][g, n, s] / (8760.0 * (cfs[r][g] + 1e-12))
                                for g in grids[r] if cfs[r][g] > 0)
                    >= share * p["cap_target"][s, r], name="node_capacity[{}, {},{}]".format(s, n, r))

    gen_by_sector, resource_lines_by_sector, fixed_by_sector = {}, {}, {}
    for s in sectors:
        gen_by_sector[s] = gp.quicksum(lcoes[r][g] * 8760.0 * cfs[r][g] * x[r][g, s]
                                       for r in TECHS for g in grids[r])
        resource_lines_by_sector[s] = gp.quicksum(
            annual_line_cost * distances[r][g, s, n] * e[r][g, n, s]
            / (8760.0 * (cfs[r][g] + 1e-12))
            for r in TECHS for g in grids[r] if cfs[r][g] > 0 for n in centers[s])
        fixed_by_sector[s] = (
            gp.quicksum(p["F_land"][g, s] * y_land[g, s] for g in p["land_grids"])
            + gp.quicksum(p["F_offshore"][g, s] * y_offshore[g, s] for g in p["offshore_grids"]))
    ctp_cost = gp.quicksum(annual_line_cost * p["dist_ctp"][i, j] * connection_capacity[i, j]
                           for i, j in connection_capacity)
    total = (gp.quicksum(gen_by_sector.values()) + gp.quicksum(resource_lines_by_sector.values())
             + gp.quicksum(fixed_by_sector.values()) + ctp_cost)
    model.setObjective(total / 1_000_000.0, GRB.MINIMIZE)
    model.update()
    context = dict(x=x, e=e, grids=grids, cfs=cfs, distances=distances,
                   y_land=y_land, y_offshore=y_offshore, alpha=alpha,
                   route_share=route_share, connection_capacity=connection_capacity,
                   gen_by_sector=gen_by_sector, resource_lines_by_sector=resource_lines_by_sector,
                   fixed_by_sector=fixed_by_sector, ctp_cost=ctp_cost, total=total)
    return model, context


def _frame(rows, columns):
    return pd.DataFrame(rows, columns=columns)


def extract_results(model, context, p):
    """Return CSV-ready tables; all monetary columns are annual CNY."""
    c = context
    province, sectors = p["province"], p["sectors"]
    capacities, allocations, summaries, assignments = [], [], [], []
    for r in TECHS:
        grid_type = "offshore" if r == "wind_offshore" else "land"
        for g in c["grids"][r]:
            cf = c["cfs"][r][g]
            for s in sectors:
                capacity = c["x"][r][g, s].X
                if capacity > 1e-7:
                    capacities.append([province, grid_type, g, s, r, capacity, cf, 8760 * cf * capacity])
                for n in p["load_centers"][s]:
                    energy = c["e"][r][g, n, s].X
                    if energy > 1e-7:
                        equivalent_capacity = energy / (8760 * (cf + 1e-12))
                        distance = c["distances"][r][g, s, n]
                        allocations.append([province, grid_type, g, s, n, r, energy, distance,
                                            equivalent_capacity,
                                            equivalent_capacity * distance * p["annual_line_cost_per_mw_km"]])
    for grid_type, grids, variables in (("land", p["land_grids"], c["y_land"]),
                                        ("offshore", p["offshore_grids"], c["y_offshore"])):
        for g in grids:
            yp = variables[g, "power"].X if "power" in sectors else 0.0
            yc = variables[g, "chem"].X if "chem" in sectors else 0.0
            sector = "power" if yp > .5 else "chem" if yc > .5 else "none"
            assignments.append([province, grid_type, g, yp, yc, sector])
    connections, shares = [], []
    annual_sell = float(p["exchange_design"]["annual_sell_mwh"])
    annual_buy = float(p["exchange_design"]["annual_buy_mwh"])
    for (i, j), variable in c["route_share"].items():
        w = max(0.0, variable.X)
        f = max(0.0, c["connection_capacity"][i, j].X)
        if w <= 1e-10 and f <= 1e-7:
            continue
        d = p["dist_ctp"][i, j]
        throughput = (annual_buy + annual_sell) * w
        connections.append([province, i, j, w, f, d, annual_sell * w, annual_buy * w,
                            throughput, throughput / (8760 * f) if f > 1e-9 else 0.0,
                            f * d * p["annual_line_cost_per_mw_km"]])
    for i, variable in c["alpha"].items():
        lb, ub = p["chem_share_bounds"][i]
        shares.append([province, i, p["omega_chem_export"][i], variable.X, lb, ub])
    for s in sectors:
        amounts = {r: sum(c["x"][r][g, s].X for g in c["grids"][r]) for r in TECHS}
        energies = {r: sum(8760 * c["cfs"][r][g] * c["x"][r][g, s].X
                           for g in c["grids"][r]) for r in TECHS}
        # Attribute the chemical-grid connection to chem only. Whole-province
        # totals are separately exported once, rather than repeated per sector.
        connection_cost = c["ctp_cost"].getValue() if s == "chem" else 0.0
        gen_cost = c["gen_by_sector"][s].getValue()
        resource_cost = c["resource_lines_by_sector"][s].getValue()
        fixed_cost = c["fixed_by_sector"][s].getValue()
        summaries.append({
            "province": province, "sector": s,
            "wind_land_capacity_mw": amounts["wind_land"], "pv_capacity_mw": amounts["pv"],
            "wind_offshore_capacity_mw": amounts["wind_offshore"],
            "wind_total_capacity_mw": amounts["wind_land"] + amounts["wind_offshore"],
            "wind_land_generation_mwh": energies["wind_land"], "pv_generation_mwh": energies["pv"],
            "wind_offshore_generation_mwh": energies["wind_offshore"],
            "wind_total_generation_mwh": energies["wind_land"] + energies["wind_offshore"],
            "active_land_grid_count": sum(c["y_land"][g, s].X > .5 for g in p["land_grids"]),
            "active_offshore_grid_count": sum(c["y_offshore"][g, s].X > .5 for g in p["offshore_grids"]),
            "generation_cost_total": gen_cost,
            "resource_connection_cost": resource_cost,
            "chemical_grid_connection_cost": connection_cost,
            "transmission_cost_total": resource_cost + connection_cost,
            "fixed_cost_total": fixed_cost,
            "objective_total": gen_cost + resource_cost + connection_cost + fixed_cost,
        })
    cap = _frame(capacities, ["province", "grid_type", "grid_id", "sector", "tech", "capacity_mw", "cf", "annual_generation_mwh"])
    alloc = _frame(allocations, ["province", "grid_type", "grid_id", "sector", "load_center_id", "tech", "generation_mwh", "distance_km", "equivalent_capacity_mw", "annual_line_cost_cny"])
    assignment = _frame(assignments, ["province", "grid_type", "grid_id", "y_power", "y_chem", "assigned_sector"])
    connection = _frame(connections, ["province", "chem_load_center_id", "power_load_center_id", "route_share", "connection_capacity_mw", "distance_km", "annual_sell_mwh", "annual_buy_mwh", "annual_exchange_mwh", "utilization_rate", "annual_line_cost_cny"])
    summary = pd.DataFrame(summaries)
    cost_columns = ["generation_cost_total", "resource_connection_cost", "chemical_grid_connection_cost", "transmission_cost_total", "fixed_cost_total", "objective_total"]
    province_cost = {"province": province}
    province_cost.update({name: float(summary[name].sum()) for name in cost_columns})
    cross = dict(p["exchange_design"])
    cross.update({"province": province, "chem_to_power_transfer_mwh": annual_sell,
                  "power_to_chem_transfer_mwh": annual_buy,
                  "designed_connection_capacity_mw": float(connection.connection_capacity_mw.sum()),
                  "chem_to_power_transmission_cost": c["ctp_cost"].getValue()})
    legacy_ctp = connection.copy()
    legacy_ctp["transfer_mwh"] = legacy_ctp.annual_sell_mwh
    return {
        "grid_capacity": cap,
        "grid_assignment": assignment,
        "grid_assignment_land": assignment.loc[assignment.grid_type.eq("land")].copy(),
        "grid_assignment_offshore": assignment.loc[assignment.grid_type.eq("offshore")].copy(),
        "generation_allocation": alloc,
        "chem_to_power_allocation": legacy_ctp,
        "connection_capacity": connection,
        "chem_to_power_share_adjusted": _frame(shares, ["province", "chem_load_center_id", "share_initial", "share_optimized", "share_lower_bound", "share_upper_bound"]),
        "province_summary": summary,
        "province_cost_summary": pd.DataFrame([province_cost]),
        "cross_sector_summary": pd.DataFrame([cross]),
    }


def solve_province(input_data, province, exchange_design, env, options=None):
    """Solve one province using the caller's shared Env, dispose its Model.

    Returns (tables, solve_info). A time-limited feasible incumbent is kept.
    With no incumbent, tables is empty and status describes the outcome.
    """
    opt = dict(MODEL_DEFAULTS)
    opt.update(options or {})
    from gurobipy import GRB

    p = _prepare_model_data(input_data, province, exchange_design, opt)
    model = None
    try:
        model, context = build_model(p, env, opt)
        model.optimize()
        labels = {GRB.OPTIMAL: "OPTIMAL", GRB.INFEASIBLE: "INFEASIBLE",
                  GRB.INF_OR_UNBD: "INF_OR_UNBD", GRB.UNBOUNDED: "UNBOUNDED",
                  GRB.TIME_LIMIT: "TIME_LIMIT", GRB.INTERRUPTED: "INTERRUPTED",
                  GRB.SUBOPTIMAL: "SUBOPTIMAL", GRB.NUMERIC: "NUMERIC"}
        info = {
            "province": province, "status": labels.get(model.Status, str(model.Status)),
            "status_code": int(model.Status), "solution_count": int(model.SolCount),
            "has_solution": bool(model.SolCount), "runtime_seconds": float(model.Runtime),
            "num_variables": int(model.NumVars), "num_binary_variables": int(model.NumBinVars),
            "num_constraints": int(model.NumConstrs), "num_quadratic_constraints": int(model.NumQConstrs),
            "quadratic_objective_terms": int(model.NumQNZs), "objective_unit": "CNY/year",
            "line_capex_cny_per_mw_km": float(opt["line_capex"]), "capital_recovery_factor": float(opt["crf"]),
        }
        if model.SolCount:
            info["objective_cny"] = float(model.ObjVal) * 1_000_000.0
            info["objective"] = info["objective_cny"]
            info["mip_gap"] = float(model.MIPGap) if model.IsMIP else 0.0
            tables = extract_results(model, context, p)
        else:
            info["objective_cny"] = None
            info["objective"] = None
            info["mip_gap"] = None
            tables = {}
        return tables, info
    finally:
        if model is not None:
            model.dispose()
