#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CRAFT-hourly. Load Xinjiang data and build one hourly chemical optimisation model.

The caller selects an electricity exchange or firm capacity scenario. The workbook
contains provincial production requirements for each model year. Input validation
can run independently of the solver.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Minimal grid-connection assumptions. Each AMM/METH/H2 run builds and pays
# for its own bidirectional transmission line.
GRID_LINE_CAPEX_CNY_PER_MW_KM = 5500.0
GRID_LINE_LIFE_YEARS = 50


# PRICE_E contains a full year of prices. A workflow process may solve
# several products from the same workbook, so cache the parsed sheet
# and invalidate it automatically when the workbook changes.
_PRICE_E_FRAME_CACHE: Dict[Tuple[str, int, int], pd.DataFrame] = {}


SHEETS_SKIP_REMARK = {
    "PRICE_E", "PRICE_Q", "CF", "DEMAND", "PROC_COEF",
    "COST_CAP", "COST_FOM", "VOM_OTHER", "INIT_COHORT",
    "WS_POT", "LOAD_MW", "GRID_DISTANCE"
}


def _read_sheet(xls: pd.ExcelFile, sheet_name: str) -> pd.DataFrame:
    """
    Workbook convention:
      Row 1: header
      Row 2: remark (units/notes)
      Row 3+: data
    For selected sheets, skip only the remark row (row index 1).
    """
    if sheet_name in SHEETS_SKIP_REMARK:
        return pd.read_excel(xls, sheet_name, skiprows=[1])
    return pd.read_excel(xls, sheet_name)


def _require_cols(df: pd.DataFrame, cols: List[str], sheet: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Sheet '{sheet}' missing columns: {missing}")


def _read_kv_sheet(df: pd.DataFrame, key_col="key", val_col="value") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for _, r in df.iterrows():
        if pd.isna(r[key_col]):
            continue
        k = str(r[key_col]).strip()
        out[k] = r[val_col]
    return out


def _filter_province(df: pd.DataFrame, province: Optional[str], sheet: str, required: bool) -> pd.DataFrame:
    """
    Province filter:
      - If province is None: return df
      - If province is not None:
          - If 'province' exists: filter and require non-empty
          - If 'province' does not exist:
              - if required=True: raise
              - else: keep df (global parameter)
    """
    if province is None:
        return df

    if "province" not in df.columns:
        if required:
            raise ValueError(f"Sheet '{sheet}' requires column 'province' when province='{province}' is requested.")
        return df

    out = df[df["province"] == province].copy()
    if out.empty:
        raise ValueError(f"Sheet '{sheet}': no rows found for province='{province}'.")
    return out


def _to_numeric_cols(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Coerce given columns to numeric; non-convertible becomes NaN."""
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _strip_str_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    df[col] = df[col].astype(str).str.strip()
    return df


def _read_price_e_cached(filepath: str, xls: pd.ExcelFile) -> pd.DataFrame:
    """Read the large PRICE_E sheet once per workbook version and process."""
    resolved = str(Path(filepath).resolve())
    stat = Path(filepath).stat()
    cache_key = (resolved, int(stat.st_mtime_ns), int(stat.st_size))
    cached = _PRICE_E_FRAME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Discard stale versions of the same workbook to keep memory bounded.
    for key in list(_PRICE_E_FRAME_CACHE):
        if key[0] == resolved:
            del _PRICE_E_FRAME_CACHE[key]
    frame = _read_sheet(xls, "PRICE_E")
    _PRICE_E_FRAME_CACHE[cache_key] = frame
    return frame


# -----------------------------
# Main loader
# -----------------------------
def load_inputs_from_excel(filepath: str, province: str = "Xinjiang") -> Dict[str, Any]:
    """
    Load all parameters for Xinjiang.
    Returns a dict suitable to feed build_chemical_model(...).

    Key conventions enforced:
      - PRICE_E/PRICE_Q/CF/DEMAND/PROC_COEF/COST_CAP/COST_FOM/VOM_OTHER/INIT_COHORT:
          row 1 header, row 2 remark, row 3+ data (skiprows=[1])
      - Avoid itertuples/getattr completely (safe for column names like 'MeOH-CH')
      - Heat price pi_Q is YEARLY only: pi_Q[y]
      - CF is hourly and read from columns: province, r, y, m, d, s, cf
      - If CF sheet only contains year 2025, it will be automatically copied to all model years in Y
    """
    if province != "Xinjiang":
        raise ValueError("This example covers Xinjiang only.")
    xls = pd.ExcelFile(filepath)

    # ---------- SET ----------
    df_set = _read_sheet(xls, "SET")
    _require_cols(df_set, ["key", "value"], "SET")
    kv = _read_kv_sheet(df_set)

    y0 = 2030
    y_end = int(kv["y_end"])
    y_step = 10
    Delta_h = float(kv.get("Delta_h", 4.0))

    R = [x.strip() for x in str(kv.get("R", "W,PV")).split(",") if x.strip()]
    K = [x.strip() for x in str(kv.get("K", "NH3,MeOH-CH,MeOH-CO2")).split(",") if x.strip()]

    M = list(range(1, 13))
    S = list(range(1, int(24 / Delta_h) + 1))
    Y = list(range(y0, y_end + 1, y_step))
    I = ["W", "PV", "EL", "HS", "BAT", "HCCGT"] + K

    # ---------- hourly calendar helper for CF ----------
    days_in_month = {
        1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
        7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31,
    }

    def _mdh_to_t(mm: int, dd: int, hh: int) -> int:
        if mm not in days_in_month:
            raise ValueError(f"CF month m={mm} is invalid.")
        if dd < 1 or dd > days_in_month[mm]:
            raise ValueError(f"CF day d={dd} is invalid for month m={mm}.")
        if hh < 1 or hh > 24:
            raise ValueError(f"CF hour s={hh} must be in 1..24.")
        day_of_year = sum(days_in_month[m0] for m0 in range(1, mm)) + dd
        return (day_of_year - 1) * 24 + hh

    # ---------- WEIGHT ----------
    df_w = _read_sheet(xls, "WEIGHT")
    _require_cols(df_w, ["m", "w_m"], "WEIGHT")
    df_w = _to_numeric_cols(df_w, ["m", "w_m"]).dropna(subset=["m", "w_m"]).copy()
    w_m = dict(zip(df_w["m"].astype(int), df_w["w_m"].astype(float)))

    # ---------- PRICE_E (365 days x six 4-hour anchors; province-required) ----------
    df_pe = _read_price_e_cached(filepath, xls)
    df_pe = _filter_province(df_pe, province, "PRICE_E", required=True)
    _require_cols(df_pe, ["y", "m", "d", "h", "buy", "sell"], "PRICE_E")
    df_pe = _to_numeric_cols(df_pe, ["y", "m", "d", "h", "buy", "sell"]).dropna(
        subset=["y", "m", "d", "h", "buy", "sell"]
    ).copy()

    # The same energy price applies to both imports and exports.
    price_spread = df_pe["buy"] - df_pe["sell"]
    if not np.allclose(
        price_spread.to_numpy(dtype=float),
        0.0,
        rtol=0.0,
        atol=1e-6,
    ):
        bad_rows = df_pe.loc[
            price_spread.abs() > 1e-6,
            ["y", "m", "d", "h", "buy", "sell"],
        ].head(5)
        raise ValueError(
            "PRICE_E must satisfy buy = sell. "
            "Example mismatches: "
            f"{bad_rows.to_dict(orient='records')}"
        )

    int_cols = ["y", "m", "d", "h"]
    if any(not np.allclose(df_pe[c], np.round(df_pe[c]), rtol=0.0, atol=0.0) for c in int_cols):
        raise ValueError("PRICE_E columns y/m/d/h must contain integers.")
    for c in int_cols:
        df_pe[c] = df_pe[c].astype(int)

    duplicate = df_pe.duplicated(["y", "m", "d", "h"], keep=False)
    if duplicate.any():
        examples = df_pe.loc[duplicate, ["y", "m", "d", "h"]].head(5)
        raise ValueError(
            "PRICE_E has duplicate province-year timepoints. Examples: "
            f"{examples.to_dict(orient='records')}"
        )

    pi_buy: Dict[Tuple[int, int], float] = {}
    pi_sell: Dict[Tuple[int, int], float] = {}
    expected_hours = [0, 4, 8, 12, 16, 20]
    expected_month_days = {
        (mm, dd)
        for mm, day_count in days_in_month.items()
        for dd in range(1, day_count + 1)
    }
    for y in Y:
        year_rows = df_pe.loc[df_pe["y"].eq(y)].copy()
        if len(year_rows) != 365 * 6:
            raise ValueError(
                f"PRICE_E must contain 2,190 four-hour rows for province={province!r}, "
                f"y={y}; found {len(year_rows):,}."
            )

        actual_month_days = set(zip(year_rows["m"], year_rows["d"]))
        if actual_month_days != expected_month_days:
            missing_days = sorted(expected_month_days - actual_month_days)[:5]
            extra_days = sorted(actual_month_days - expected_month_days)[:5]
            raise ValueError(
                f"PRICE_E must use the fixed 365-day calendar for province={province!r}, "
                f"y={y}; missing dates={missing_days}, extra dates={extra_days}."
            )

        year_rows["date"] = pd.to_datetime(
            {"year": year_rows["y"], "month": year_rows["m"], "day": year_rows["d"]},
            errors="raise",
        )
        daily_hours = year_rows.groupby("date", sort=False)["h"].apply(
            lambda values: sorted(values.astype(int).tolist())
        )
        bad_days = daily_hours[daily_hours.apply(lambda values: values != expected_hours)]
        if len(daily_hours) != 365 or not bad_days.empty:
            raise ValueError(
                f"PRICE_E must contain all 365 dates and hours {expected_hours} for "
                f"province={province!r}, y={y}. Bad/missing days: "
                f"{bad_days.head(5).to_dict()}"
            )

        # Every investment year uses the model's fixed 365-day calendar, even
        # when its label (for example 2040) is a Gregorian leap year.
        month_start_day = {
            mm: sum(days_in_month[m0] for m0 in range(1, mm))
            for mm in days_in_month
        }
        year_rows["hour_of_year"] = (
            (year_rows["m"].map(month_start_day) + year_rows["d"] - 1) * 24
            + year_rows["h"]
        )
        year_rows = year_rows.sort_values("hour_of_year")
        anchor_hours = year_rows["hour_of_year"].to_numpy(dtype=float)
        if anchor_hours[0] != 0 or anchor_hours[-1] != 8756:
            raise ValueError(
                f"PRICE_E has invalid first/last anchor for province={province!r}, y={y}: "
                f"{anchor_hours[0]}..{anchor_hours[-1]}."
            )

        buy_values = year_rows["buy"].to_numpy(dtype=float)
        sell_values = year_rows["sell"].to_numpy(dtype=float)
        # Close each model year cyclically: Dec-31 20:00 interpolates toward
        # that same model year's Jan-01 00:00 at the virtual hour 8760.
        cyclic_hours = np.append(anchor_hours, 8760.0)
        target_hours = np.arange(8760, dtype=float)
        hourly_buy = np.interp(target_hours, cyclic_hours, np.append(buy_values, buy_values[0]))
        hourly_sell = np.interp(target_hours, cyclic_hours, np.append(sell_values, sell_values[0]))
        pi_buy.update({(y, t + 1): float(value) for t, value in enumerate(hourly_buy)})
        pi_sell.update({(y, t + 1): float(value) for t, value in enumerate(hourly_sell)})

    # ---------- LOAD_MW (province-specific) ----------
    df_load = _read_sheet(xls, "LOAD_MW")
    _require_cols(df_load, ["province", "y", "m", "s", "load_mw"], "LOAD_MW")

    df_load = _to_numeric_cols(df_load, ["y", "m", "s", "load_mw"]).dropna(
        subset=["province", "y", "m", "s", "load_mw"]
    ).copy()
    df_load = _strip_str_col(df_load, "province")

    if province is None:
        raise ValueError("LOAD_MW is province-specific; please call load_inputs_from_excel(..., province='<name>').")

    sub = df_load[df_load["province"] == province].copy()
    if sub.empty:
        raise ValueError(f"Sheet 'LOAD_MW': no rows found for province='{province}'.")
    sub = sub[["y", "m", "s", "load_mw"]].copy()

    LOAD_MW = {(int(y), int(m), int(s)): float(v)
               for y, m, s, v in zip(sub["y"], sub["m"], sub["s"], sub["load_mw"])}

    # ---------- PRICE_Q (YEARLY heat price; province-required) ----------
    df_pq = _read_sheet(xls, "PRICE_Q")
    df_pq = _filter_province(df_pq, province, "PRICE_Q", required=True)
    _require_cols(df_pq, ["y", "price_Q"], "PRICE_Q")

    if any(c in df_pq.columns for c in ["m", "s"]):
        raise ValueError("Sheet 'PRICE_Q' must be YEARLY only: columns (province optional), y, price_Q. Do NOT include m/s.")

    df_pq = _to_numeric_cols(df_pq, ["y", "price_Q"]).dropna(subset=["y", "price_Q"]).copy()
    pi_Q = dict(zip(df_pq["y"].astype(int), df_pq["price_Q"].astype(float)))

    # ---------- CF (province-required; hourly m,d,s; allow only 2025 then copy to all years) ----------
    df_cf = _read_sheet(xls, "CF")
    df_cf = _filter_province(df_cf, province, "CF", required=True)
    _require_cols(df_cf, ["r", "y", "m", "d", "s", "cf"], "CF")

    df_cf = _strip_str_col(df_cf, "r")
    df_cf = _to_numeric_cols(df_cf, ["y", "m", "d", "s", "cf"]).dropna(
        subset=["r", "y", "m", "d", "s", "cf"]
    ).copy()

    cf_years_in_file = sorted(pd.unique(df_cf["y"].astype(int)).tolist())

    # Case A: only 2025 is provided -> replicate to all Y
    if cf_years_in_file == [2025]:
        df_cf_base = df_cf.copy()
        replicated = []
        for yy in Y:
            tmp = df_cf_base.copy()
            tmp["y"] = int(yy)
            replicated.append(tmp)
        df_cf = pd.concat(replicated, ignore_index=True)

    # Case B: some other single year only -> also replicate from that single year
    elif len(cf_years_in_file) == 1:
        base_year = cf_years_in_file[0]
        df_cf_base = df_cf.copy()
        replicated = []
        for yy in Y:
            tmp = df_cf_base.copy()
            tmp["y"] = int(yy)
            replicated.append(tmp)
        df_cf = pd.concat(replicated, ignore_index=True)

    # Case C: multiple years provided -> keep as is, but later validate full coverage
    # Build CF[(r,y,t)]
    cf_rows = []
    for _, row in df_cf.iterrows():
        r = str(row["r"]).strip()
        y = int(row["y"])
        mm = int(row["m"])
        dd = int(row["d"])
        ss = int(row["s"])
        cf = float(row["cf"])
        # Exclude 29 February on the 365-day calendar.
        if mm == 2 and dd == 29:
            continue
        t = _mdh_to_t(mm, dd, ss)
        cf_rows.append((r, y, t, cf))

    seen_cf_keys = set()
    for r, y, t, _ in cf_rows:
        key = (r, y, t)
        if key in seen_cf_keys:
            raise ValueError(f"CF has duplicate row for key (r,y,t)=({r},{y},{t}).")
        seen_cf_keys.add(key)

    CF = {(r, y, t): cf for r, y, t, cf in cf_rows}

    # ---------- DEMAND (province-required) ----------
    df_dem = _read_sheet(xls, "DEMAND")
    df_dem = _filter_province(df_dem, province, "DEMAND", required=True)
    _require_cols(df_dem, ["y", "NH3", "MeOH-CH", "MeOH-CO2", "REFH2"], "DEMAND")

    df_dem = _to_numeric_cols(df_dem, ["y", "NH3", "MeOH-CH", "MeOH-CO2", "REFH2"]).dropna(
        subset=["y", "NH3", "MeOH-CH", "MeOH-CO2", "REFH2"]
    ).copy()

    y_dem = df_dem["y"].astype(int)
    D_NH3 = dict(zip(y_dem, df_dem["NH3"].astype(float)))
    D_MeOH_CH = dict(zip(y_dem, df_dem["MeOH-CH"].astype(float)))
    D_MeOH_CO2 = dict(zip(y_dem, df_dem["MeOH-CO2"].astype(float)))
    D_REFH2 = dict(zip(y_dem, df_dem["REFH2"].astype(float)))

    # ---------- PROC_COEF ----------
    df_pc = _read_sheet(xls, "PROC_COEF")
    df_pc = _filter_province(df_pc, province, "PROC_COEF", required=False)
    _require_cols(df_pc, ["k", "aE", "aQ", "aH2"], "PROC_COEF")

    df_pc = _strip_str_col(df_pc, "k")
    df_pc = _to_numeric_cols(df_pc, ["aE", "aQ", "aH2"]).dropna(subset=["k", "aE", "aQ", "aH2"]).copy()
    df_pc = df_pc[df_pc["k"].isin(K)].copy()

    aE = dict(zip(df_pc["k"], df_pc["aE"].astype(float)))
    aQ = dict(zip(df_pc["k"], df_pc["aQ"].astype(float)))
    aH2 = dict(zip(df_pc["k"], df_pc["aH2"].astype(float)))

    missing_k = [kk for kk in K if kk not in aE or kk not in aQ or kk not in aH2]
    if missing_k:
        raise ValueError(f"PROC_COEF missing numeric coefficients for k(s): {missing_k}")

    # ---------- VOM_OTHER ----------
    df_vom = _read_sheet(xls, "VOM_OTHER")
    df_vom = _filter_province(df_vom, province, "VOM_OTHER", required=False)
    _require_cols(df_vom, ["k", "y", "c_vom_other"], "VOM_OTHER")

    df_vom = _strip_str_col(df_vom, "k")
    df_vom = _to_numeric_cols(df_vom, ["y", "c_vom_other"]).dropna(subset=["k", "y", "c_vom_other"]).copy()
    df_vom = df_vom[df_vom["k"].isin(K)].copy()

    c_vom_other = {(str(k), int(y)): float(v)
                   for k, y, v in zip(df_vom["k"], df_vom["y"], df_vom["c_vom_other"])}

    # ---------- TECH_PARAM ----------
    df_tp = _read_sheet(xls, "TECH_PARAM")
    _require_cols(df_tp, ["name", "key1", "value"], "TECH_PARAM")
    df_tp["key1"] = df_tp["key1"].fillna("").astype(str).str.strip()

    def _get_scalar(name: str) -> float:
        sub = df_tp[(df_tp["name"] == name) & (df_tp["key1"] == "")]
        if sub.empty:
            raise ValueError(f"Missing scalar parameter '{name}' in TECH_PARAM.")
        return float(pd.to_numeric(sub["value"].iloc[0], errors="raise"))

    eta_EL = _get_scalar("eta_EL")
    eta_ch_HS = _get_scalar("eta_ch_HS")
    eta_dis_HS = _get_scalar("eta_dis_HS")
    gamma_ch_HS = _get_scalar("gamma_ch_HS")
    gamma_dis_HS = _get_scalar("gamma_dis_HS")
    eta_c_BAT = _get_scalar("eta_c_BAT")
    eta_d_BAT = _get_scalar("eta_d_BAT")
    RU_EL = _get_scalar("RU_EL")
    RD_EL = _get_scalar("RD_EL")
    eta_HCCGT = _get_scalar("eta_HCCGT")
    RU_HCCGT = _get_scalar("RU_HCCGT")
    RD_HCCGT = _get_scalar("RD_HCCGT")

    RU_k: Dict[str, float] = {}
    RD_k: Dict[str, float] = {}
    df_ramp = df_tp[df_tp["name"].isin(["RU_k", "RD_k"])][["name", "key1", "value"]].copy()
    df_ramp["value"] = pd.to_numeric(df_ramp["value"], errors="coerce")
    df_ramp = df_ramp.dropna(subset=["value"]).copy()
    for name, key1, val in zip(df_ramp["name"], df_ramp["key1"], df_ramp["value"]):
        kname = str(key1).strip()
        if name == "RU_k":
            RU_k[kname] = float(val)
        else:
            RD_k[kname] = float(val)

    # ---------- COST_CAP ----------
    df_cc = _read_sheet(xls, "COST_CAP")
    df_cc = _filter_province(df_cc, province, "COST_CAP", required=True)
    _require_cols(df_cc, ["i", "y", "c_cap"], "COST_CAP")

    df_cc = _strip_str_col(df_cc, "i")
    df_cc = _to_numeric_cols(df_cc, ["y", "c_cap"]).dropna(subset=["i", "y", "c_cap"]).copy()
    c_cap = {(str(i), int(y)): float(v) for i, y, v in zip(df_cc["i"], df_cc["y"], df_cc["c_cap"])}

    # ---------- COST_FOM ----------
    df_cfom = _read_sheet(xls, "COST_FOM")
    df_cfom = _filter_province(df_cfom, province, "COST_FOM", required=True)
    _require_cols(df_cfom, ["i", "y", "c_fom"], "COST_FOM")

    df_cfom = _strip_str_col(df_cfom, "i")
    df_cfom = _to_numeric_cols(df_cfom, ["y", "c_fom"]).dropna(subset=["i", "y", "c_fom"]).copy()
    c_fom = {(str(i), int(y)): float(v) for i, y, v in zip(df_cfom["i"], df_cfom["y"], df_cfom["c_fom"])}

    # ---------- LIFE ----------
    df_life = _read_sheet(xls, "LIFE")
    _require_cols(df_life, ["i", "L"], "LIFE")
    df_life = _filter_province(df_life, province, "LIFE", required=False)
    df_life = _strip_str_col(df_life, "i")
    df_life["L"] = pd.to_numeric(df_life["L"], errors="coerce")
    df_life = df_life.dropna(subset=["i", "L"]).copy()
    L = {str(i): int(Li) for i, Li in zip(df_life["i"], df_life["L"])}

    # ---------- DISCOUNT ----------
    df_disc = _read_sheet(xls, "DISCOUNT")
    if set(["key", "value"]).issubset(df_disc.columns):
        kvd = _read_kv_sheet(df_disc)
        r_disc = float(kvd["r_disc"])
        delta_y = {y: (1.0 + r_disc) ** (-(y - y0)) for y in Y}
    elif set(["y", "delta"]).issubset(df_disc.columns):
        r_disc = None
        df_disc = _to_numeric_cols(df_disc, ["y", "delta"]).dropna(subset=["y", "delta"]).copy()
        delta_y = dict(zip(df_disc["y"].astype(int), df_disc["delta"].astype(float)))
    else:
        raise ValueError("Sheet 'DISCOUNT' must be key/value with r_disc OR columns (y, delta).")

    # ---------- INIT_COHORT ----------
    V0: List[int] = []
    A_init: Dict[Tuple[str, int], float] = {}
    if "INIT_COHORT" in xls.sheet_names:
        df_init = _read_sheet(xls, "INIT_COHORT")
        df_init = _filter_province(df_init, province, "INIT_COHORT", required=True)
        _require_cols(df_init, ["i", "tau", "A_init"], "INIT_COHORT")

        df_init = _strip_str_col(df_init, "i")
        df_init = _to_numeric_cols(df_init, ["tau", "A_init"]).dropna(subset=["i", "tau", "A_init"]).copy()

        V0 = sorted(pd.unique(df_init["tau"].astype(int)))
        A_init = {(str(i), int(tau)): float(v)
                  for i, tau, v in zip(df_init["i"], df_init["tau"], df_init["A_init"])}

    # -----------------------------
    # Validation
    # -----------------------------
    missing_y_pq = [y for y in Y if y not in pi_Q]
    if missing_y_pq:
        raise ValueError(f"PRICE_Q missing yearly heat price for y={missing_y_pq}")

    for y in Y:
        for t in range(1, 8761):
            if (y, t) not in pi_buy or (y, t) not in pi_sell:
                raise ValueError(f"PRICE_E missing interpolated hourly price (y,t)=({y},{t})")

    # Validate full CF hourly coverage after replication
    T = list(range(1, 8760 + 1))
    for y in Y:
        for r in R:
            for t in T:
                if (str(r), y, t) not in CF:
                    raise ValueError(f"CF missing (r,y,t)=({r},{y},{t})")

    for i in I:
        if i not in L:
            raise ValueError(f"LIFE missing lifetime for i='{i}'")
        for y in Y:
            if (i, y) not in c_cap:
                raise ValueError(f"COST_CAP missing (i,y)=({i},{y})")
            if (i, y) not in c_fom:
                raise ValueError(f"COST_FOM missing (i,y)=({i},{y})")

    for y in Y:
        if y not in D_NH3 or y not in D_MeOH_CH or y not in D_MeOH_CO2 or y not in D_REFH2:
            raise ValueError(f"DEMAND missing some product demand for y={y}")

    # ---------- WS_POT + WS_POT_ratio ----------
    df_wspot = _read_sheet(xls, "WS_POT")
    df_wspot_ratio = _read_sheet(xls, "WS_POT_ratio")

    _require_cols(df_wspot, ["PROVINCE", "Solar", "Wind"], "WS_POT")
    _require_cols(df_wspot_ratio, ["province", "AMM", "METH", "H2"], "WS_POT_ratio")

    df_wspot = _strip_str_col(df_wspot, "PROVINCE")
    df_wspot_ratio = _strip_str_col(df_wspot_ratio, "province")

    if province is None:
        raise ValueError("WS_POT is province-specific; please call load_inputs_from_excel(..., province='<name>').")

    sub_pot = df_wspot[df_wspot["PROVINCE"] == province].copy()
    if sub_pot.empty:
        raise ValueError(f"Sheet 'WS_POT': no rows found for PROVINCE='{province}'.")

    sub_pot = _to_numeric_cols(sub_pot, ["Solar", "Wind"]).dropna(subset=["Solar", "Wind"]).copy()
    if sub_pot.empty:
        raise ValueError(f"Sheet 'WS_POT': Solar/Wind is NaN for PROVINCE='{province}'.")

    ws_solar_mw = float(sub_pot.iloc[0]["Solar"]) * 1000.0
    ws_wind_mw = float(sub_pot.iloc[0]["Wind"]) * 1000.0

    sub_ratio = df_wspot_ratio[df_wspot_ratio["province"] == province].copy()
    if sub_ratio.empty:
        raise ValueError(f"Sheet 'WS_POT_ratio': no rows found for province='{province}'.")

    sub_ratio = _to_numeric_cols(sub_ratio, ["AMM", "METH", "H2"]).dropna(subset=["AMM", "METH", "H2"]).copy()
    if sub_ratio.empty:
        raise ValueError(f"Sheet 'WS_POT_ratio': AMM/METH/H2 is NaN for province='{province}'.")

    r_amm = float(sub_ratio.iloc[0]["AMM"])
    r_meth = float(sub_ratio.iloc[0]["METH"])
    r_h2 = float(sub_ratio.iloc[0]["H2"])

    r_sum = r_amm + r_meth + r_h2
    if r_sum == 0:
        r_amm = 0.33333333
        r_meth = 0.33333333
        r_h2 = 0.33333333
    elif not (abs(r_sum - 1.0) <= 1e-6):
        raise ValueError(
            f"Sheet 'WS_POT_ratio': ratios for province='{province}' do not sum to 1. "
            f"Got AMM={r_amm}, METH={r_meth}, H2={r_h2}, sum={r_sum}."
        )

    WS_POT = {
        "PV": {
            "AMM": ws_solar_mw * r_amm,
            "METH": ws_solar_mw * r_meth,
            "H2": ws_solar_mw * r_h2,
        },
        "W": {
            "AMM": ws_wind_mw * r_amm,
            "METH": ws_wind_mw * r_meth,
            "H2": ws_wind_mw * r_h2,
        },
    }

    # ---------- GRID_DISTANCE ----------
    # One distance is used for all three independently solved chemical projects
    # in Xinjiang.
    if "GRID_DISTANCE" not in xls.sheet_names:
        raise ValueError(
            "Workbook is missing required sheet 'GRID_DISTANCE' with columns "
            "['province', 'distance_km']."
        )

    df_grid_distance = _read_sheet(xls, "GRID_DISTANCE")
    _require_cols(df_grid_distance, ["province", "distance_km"], "GRID_DISTANCE")
    df_grid_distance = _strip_str_col(df_grid_distance, "province")
    df_grid_distance = _to_numeric_cols(df_grid_distance, ["distance_km"]).dropna(
        subset=["province", "distance_km"]
    ).copy()

    distance_rows = df_grid_distance[df_grid_distance["province"] == province]
    if distance_rows.empty:
        raise ValueError(
            f"Sheet 'GRID_DISTANCE': no row found for province='{province}'."
        )
    grid_distance_km = float(distance_rows.iloc[0]["distance_km"])

    if not np.isfinite(grid_distance_km) or grid_distance_km < 0.0:
        raise ValueError(
            f"GRID_DISTANCE distance_km must be finite and non-negative; "
            f"got {grid_distance_km!r} for province='{province}'."
        )

    return {
        "Y": Y, "M": M, "S": S, "R": R, "K": K, "I": I,
        "Delta_h": Delta_h,
        "w_m": w_m,
        "CF": CF,  # CF[(r,y,t)] after 2025 replication if needed
        "pi_buy": pi_buy, "pi_sell": pi_sell, "pi_Q": pi_Q,
        "D_NH3": D_NH3, "D_MeOH_CH": D_MeOH_CH, "D_MeOH_CO2": D_MeOH_CO2, "D_REFH2": D_REFH2,
        "aE": aE, "aQ": aQ, "aH2": aH2,
        "c_vom_other": c_vom_other,
        "eta_EL": eta_EL, "eta_HCCGT": eta_HCCGT,
        "eta_ch_HS": eta_ch_HS, "eta_dis_HS": eta_dis_HS,
        "gamma_ch_HS": gamma_ch_HS, "gamma_dis_HS": gamma_dis_HS,
        "eta_c_BAT": eta_c_BAT, "eta_d_BAT": eta_d_BAT,
        "RU_k": RU_k, "RD_k": RD_k, "RU_EL": RU_EL, "RD_EL": RD_EL,
        "RU_HCCGT": RU_HCCGT, "RD_HCCGT": RD_HCCGT,
        "c_cap": c_cap, "c_fom": c_fom,
        "L": L,
        "r_disc": r_disc,
        "delta_y": delta_y,
        "V0": V0,
        "A_init": A_init,
        "WS_POT": WS_POT,
        "LOAD_MW": LOAD_MW,
        "grid_distance_km": grid_distance_km,
    }


def build_chemical_model(
    Y, M, S, R, K, I,
    Delta_h,
    w_m,
    CF, WS_POT, WS_POT_upper, LOAD_MW, grid_distance_km,
    pi_buy, pi_sell, pi_Q,
    D_NH3, D_MeOH_CH, D_MeOH_CO2, D_REFH2,
    aE, aQ, aH2,
    c_vom_other,
    eta_EL, eta_HCCGT, eta_ch_HS, eta_dis_HS, gamma_ch_HS, gamma_dis_HS,
    eta_c_BAT, eta_d_BAT,
    RU_k, RD_k, RU_EL, RD_EL, RU_HCCGT, RD_HCCGT,
    c_cap, c_fom,
    L,
    r_disc, delta_y,
    max_load_interact, buy_equal_sale, HCCGT_open,
    annual_grid_export_share_max,
    annual_demand_only: bool,
    coup: bool,
    green_match_mode: str,
    V0=None, A_init=None,
    model_name="chemical_operations",
    c="AMM",                  # "AMM" / "METH" / "H2"
    capacity_mode: bool = False,
    capacity_price=None,
    annual_capacity_price=None,
    capacity_contract_resolution: str = "monthly",
    capacity_event_blocks=None,
    capacity_reference_net_load=None,
    capacity_reference_raw_net_load=None,
):
    """
    8760-hour version.

    Key assumptions:
    1) CF and electricity prices are hourly:
         CF[(r,y,t)], pi_buy[(y,t)], pi_sell[(y,t)] for t = 1..8760.
       PRICE_E stores 365-day four-hour anchors; the loader linearly expands
       them to hourly values and closes Dec-31 back to Jan-01 within each year.
    2) LOAD_MW remains monthly-typical-day and is mapped to each hour t by:
         m = month_of_t[t], s = seg6_of_t[t]
    3) Heat price is yearly:    pi_Q[y]
       (backward-compatible fallback to pi_Q[(y,m,s)] if provided that way)
    4) Internal model step is 1 hour
    5) Continuity is broken ONLY at seasonal boundaries:
         Mar-1 00:00, Jun-1 00:00, Sep-1 00:00, Dec-1 00:00
       for battery SOC, electrolyzer load, H2 storage, HCCGT load, reactor load.
    6) Ramping parameters RU/RD are defined on the original segment length Delta_h,
       so hourly ramp coefficients are RU/Delta_h and RD/Delta_h.
    7) The whole project's electricity demand (electrolyzer + process load) is
       matched 100% by on-site wind/PV and traceable green-battery discharge.
       Green battery attributes may move within a model year but not across years.
    8) Grid purchases and sales share one independently built connection whose
       annualized cost is based on MW capacity and province-specific distance.
       The existing 30%-of-grid-load hourly safeguards remain active.
    """

    # -----------------------------
    # basic setup
    # -----------------------------
    import gurobipy as gp
    from gurobipy import GRB

    V0 = V0 or []
    A_init = A_init or {}

    c = str(c).upper().strip()
    if c not in {"AMM", "METH", "H2"}:
        raise ValueError("Argument c must be one of {'AMM','METH','H2'}.")

    green_match_mode = str(green_match_mode).lower().strip()
    valid_green_match_modes = {"hourly", "monthly", "annual"}
    if green_match_mode not in valid_green_match_modes:
        raise ValueError(
            "green_match_mode must be one of "
            f"{sorted(valid_green_match_modes)}; got {green_match_mode!r}."
        )

    # Annual grid-export share may be provided as one scalar for all years or
    # as a year-specific mapping such as {2030: 0.20, 2040: 0.10, ...}.
    if isinstance(annual_grid_export_share_max, dict):
        normalized_export_share = {
            int(year): float(value)
            for year, value in annual_grid_export_share_max.items()
        }
        missing_export_years = [
            int(y) for y in Y if int(y) not in normalized_export_share
        ]
        if missing_export_years:
            raise ValueError(
                "annual_grid_export_share_max is missing model years: "
                f"{missing_export_years}"
            )
        annual_grid_export_share_max_by_year = {
            y: normalized_export_share[int(y)] for y in Y
        }
    else:
        export_share = float(annual_grid_export_share_max)
        annual_grid_export_share_max_by_year = {y: export_share for y in Y}

    invalid_export_shares = {
        int(y): value
        for y, value in annual_grid_export_share_max_by_year.items()
        if not np.isfinite(value) or value < 0.0 or value > 1.0
    }
    if invalid_export_shares:
        raise ValueError(
            "annual_grid_export_share_max values must be within [0, 1]; "
            f"got {invalid_export_shares}"
        )

    # RFNBO matching ratio is fixed at 100% for every model year.
    GREEN_MATCH_RATIO = 1.0

    # active chemical products
    if c == "AMM":
        K_active = ["NH3"]
        demand_prod = {"NH3": D_NH3}
        refinery_active = False
    elif c == "METH":
        K_active = ["MeOH-CH", "MeOH-CO2"]
        demand_prod = {"MeOH-CH": D_MeOH_CH, "MeOH-CO2": D_MeOH_CO2}
        refinery_active = False
    else:  # c == "H2"
        K_active = []
        demand_prod = {}
        refinery_active = True

    K_inactive = [k for k in K if k not in K_active]

    # Length of the original model segment (e.g. 4 h)
    Delta_h_seg = float(Delta_h)

    # The operating model uses one-hour time steps.
    Delta_h = 1.0

    # Annualize the all-in line investment with the model's existing discount
    # rate. No substation, FOM, cost-sharing, or capacity-payment parameters are
    # added in this minimal formulation.
    if r_disc is None:
        raise ValueError(
            "The MW-based grid-line cost requires scalar r_disc in the DISCOUNT "
            "sheet so the 50-year line investment can be annualized."
        )
    r_disc = float(r_disc)
    if not np.isfinite(r_disc) or r_disc < 0.0:
        raise ValueError(f"r_disc must be finite and non-negative; got {r_disc!r}.")

    grid_distance_km = float(grid_distance_km)
    if not np.isfinite(grid_distance_km) or grid_distance_km < 0.0:
        raise ValueError(
            f"grid_distance_km must be finite and non-negative; got {grid_distance_km!r}."
        )

    if r_disc == 0.0:
        grid_line_crf = 1.0 / GRID_LINE_LIFE_YEARS
    else:
        growth = (1.0 + r_disc) ** GRID_LINE_LIFE_YEARS
        grid_line_crf = r_disc * growth / (growth - 1.0)

    grid_line_annual_cost_cny_per_mw = (
        GRID_LINE_CAPEX_CNY_PER_MW_KM * grid_distance_km * grid_line_crf
    )

    # non-leap-year calendar
    days_in_month = {
        1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
        7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31,
    }

    # 8760 hour index
    T = list(range(1, 8760 + 1))
    D = list(range(1, 365 + 1))

    # -----------------------------
    # calendar mappings
    # -----------------------------
    month_of_t = {}
    day_of_t = {}
    hour_of_day = {}
    seg6_of_t = {}
    day_of_month_of_t = {}

    hours_in_month = {m: [] for m in M}
    days_in_month_idx = {m: [] for m in M}
    hours_in_day = {d: [] for d in D}
    month_of_day = {}
    day_of_month = {}

    t_counter = 1
    d_counter = 1
    seg_len_hours = int(Delta_h_seg)

    for mm in range(1, 13):
        for dom in range(1, days_in_month[mm] + 1):
            month_of_day[d_counter] = mm
            day_of_month[d_counter] = dom
            days_in_month_idx[mm].append(d_counter)

            for hh in range(1, 25):
                month_of_t[t_counter] = mm
                day_of_t[t_counter] = d_counter
                hour_of_day[t_counter] = hh
                seg6_of_t[t_counter] = (hh - 1) // seg_len_hours + 1
                day_of_month_of_t[t_counter] = dom

                hours_in_month[mm].append(t_counter)
                hours_in_day[d_counter].append(t_counter)
                t_counter += 1

            d_counter += 1

    # -----------------------------
    # seasonal-boundary breakpoints
    # only active when annual_demand_only == True
    # -----------------------------
    if annual_demand_only:
        seasonal_break_ts = set()
        for tt in T:
            mm = month_of_t[tt]
            dom = day_of_month_of_t[tt]
            hh = hour_of_day[tt]
            if hh == 1 and (
                (mm == 3 and dom == 1) or
                (mm == 6 and dom == 1) or
                (mm == 9 and dom == 1) or
                (mm == 12 and dom == 1)
            ):
                seasonal_break_ts.add(tt)
    else:
        seasonal_break_ts = set()

    # -----------------------------
    # helpers
    # -----------------------------
    def alive_taus(i, y):
        Li = L[i]
        return [tau for tau in Y if (y - Li) < tau <= y]

    def alive_init_taus(i, y):
        Li = L[i]
        return [tau for tau in V0 if (y - Li) < tau <= y]

    def get_month_seg(tt):
        mm = month_of_t[tt]
        ss = seg6_of_t[tt]
        return mm, ss

    def get_pi_buy(y, tt):
        return float(pi_buy[(y, tt)])

    def get_pi_sell(y, tt):
        return float(pi_sell[(y, tt)])

    def get_load_mw(y, tt):
        mm, ss = get_month_seg(tt)
        return float(LOAD_MW[(y, mm, ss)])

    def get_pi_Q(y, tt):
        if isinstance(pi_Q, dict):
            if y in pi_Q:
                return float(pi_Q[y])
            mm, ss = get_month_seg(tt)
            if (y, mm, ss) in pi_Q:
                return float(pi_Q[(y, mm, ss)])
        mm, ss = get_month_seg(tt)
        raise KeyError(
            f"Heat price missing for y={y}; also missing fallback key (y,m,s)=({y},{mm},{ss})."
        )

    # convert segment-ramping to hourly-ramping
    RU_EL_h = RU_EL / Delta_h_seg
    RD_EL_h = RD_EL / Delta_h_seg
    RU_HCCGT_h = RU_HCCGT / Delta_h_seg
    RD_HCCGT_h = RD_HCCGT / Delta_h_seg
    RU_k_h = {k: RU_k[k] / Delta_h_seg for k in K}
    RD_k_h = {k: RD_k[k] / Delta_h_seg for k in K}

    SEASONS = {
        "WIN": [12, 1, 2],
        "SPR": [3, 4, 5],
        "SUM": [6, 7, 8],
        "AUT": [9, 10, 11],
    }

    # -----------------------------
    # model
    # -----------------------------
    m = gp.Model(model_name)

    # -----------------------------
    # decision variables
    # -----------------------------
    # capacity
    A = m.addVars(I, Y, lb=0.0, name="A")
    Kcap = m.addVars(I, Y, lb=0.0, name="K")

    # Each chemical run owns one independent bidirectional grid connection.
    A_grid = m.addVars(Y, lb=0.0, name="A_grid")
    K_grid = m.addVars(Y, lb=0.0, name="K_grid")

    # hourly operation
    g = m.addVars(R, Y, T, lb=0.0, name="g")
    e_buy = m.addVars(Y, T, lb=0.0, name="e_buy")
    e_sell = m.addVars(Y, T, lb=0.0, name="e_sell")
    # EEO fixes capacity at zero. MFC has independent monthly levels.
    # AFC uses one annual variable per model year. Each active native four-hour
    # power block is settled against its average support relative to the
    # eligible reference supplied by run_chemical.py. There is
    # deliberately no within-block hourly floor in any scenario.
    capacity_price = {} if capacity_price is None else dict(capacity_price)
    annual_capacity_price = (
        {} if annual_capacity_price is None else dict(annual_capacity_price)
    )
    capacity_contract_resolution = str(capacity_contract_resolution).lower()
    if capacity_contract_resolution not in {"monthly", "annual"}:
        raise ValueError("Capacity contract resolution must be monthly or annual")
    capacity_event_blocks = set() if capacity_event_blocks is None else set(capacity_event_blocks)
    capacity_reference_net_load = {} if capacity_reference_net_load is None else dict(capacity_reference_net_load)
    capacity_reference_raw_net_load = (
        dict(capacity_reference_net_load)
        if capacity_reference_raw_net_load is None
        else dict(capacity_reference_raw_net_load)
    )
    expected_capacity_price_keys = {(y, mm) for y in Y for mm in M}
    expected_annual_capacity_price_keys = set(Y)
    capacity_calendar_hours = set(T)
    if not capacity_mode:
        capacity_price = {key: 0.0 for key in expected_capacity_price_keys}
        annual_capacity_price = {y: 0.0 for y in Y}
        capacity_event_blocks = set()
    else:
        if set(capacity_price) != expected_capacity_price_keys:
            raise ValueError("Capacity prices must cover every chemical model year and month")
        if any(y not in Y or start not in capacity_calendar_hours or
               start + 3 not in capacity_calendar_hours or (start - 1) % 4
               for y, start in capacity_event_blocks):
            raise ValueError("Invalid four-hour capacity event outside the chemical calendar")
        if any(not np.isfinite(v) or v < 0 for v in capacity_price.values()):
            raise ValueError("Capacity prices must be finite and nonnegative")
        if capacity_contract_resolution == "annual":
            if set(annual_capacity_price) != expected_annual_capacity_price_keys:
                raise ValueError("Annual capacity prices must cover every chemical model year")
            if any(not np.isfinite(v) or v < 0 for v in annual_capacity_price.values()):
                raise ValueError("Annual capacity prices must be finite and nonnegative")
            for y in Y:
                monthly_sum = sum(capacity_price[y, mm] for mm in M)
                if not np.isclose(annual_capacity_price[y], monthly_sum, rtol=1e-9, atol=1e-6):
                    raise ValueError("Annual capacity price must equal the sum of monthly prices")
        else:
            annual_capacity_price = {
                y: sum(capacity_price[y, mm] for mm in M) for y in Y
            }

    K_IND_ANNUAL = None
    if capacity_contract_resolution == "annual":
        K_IND_ANNUAL = m.addVars(Y, lb=0.0, name="K_IND_ANNUAL")
        # Compatibility view used by existing monthly reporting and the Power
        # exchange schema. All twelve keys point to the same annual variable.
        K_IND = {(y, mm): K_IND_ANNUAL[y] for y in Y for mm in M}
        for y in Y:
            blocks = sorted(start for yy, start in capacity_event_blocks if yy == y)
            if not capacity_mode or annual_capacity_price[y] == 0 or not blocks:
                K_IND_ANNUAL[y].UB = 0.0
            for start in blocks:
                hours = range(start, start + 4)
                references = []
                for hour in hours:
                    ref = capacity_reference_net_load.get((y, hour))
                    if ref is None or not np.isfinite(ref):
                        raise ValueError(f"Missing capacity reference at {(y, hour)}")
                    references.append(float(ref))
                m.addConstr(
                    gp.quicksum(e_buy[y, hour] - e_sell[y, hour] for hour in hours)
                    + 4.0 * K_IND_ANNUAL[y]
                    <= sum(references),
                    name=f"capacity_delivery_4h_annual[{y},{start}]",
                )
    else:
        K_IND = m.addVars(Y, M, lb=0.0, name="K_IND")
        for y in Y:
            for mm in M:
                blocks = sorted(
                    start for yy, start in capacity_event_blocks
                    if yy == y and month_of_t[start] == mm
                )
                if not capacity_mode or capacity_price[y, mm] == 0 or not blocks:
                    K_IND[y, mm].UB = 0.0
                for start in blocks:
                    hours = range(start, start + 4)
                    references = []
                    for hour in hours:
                        ref = capacity_reference_net_load.get((y, hour))
                        if ref is None or not np.isfinite(ref):
                            raise ValueError(f"Missing capacity reference at {(y, hour)}")
                        references.append(float(ref))
                    m.addConstr(
                        gp.quicksum(e_buy[y, hour] - e_sell[y, hour] for hour in hours)
                        + 4.0 * K_IND[y, mm]
                        <= sum(references),
                        name=f"capacity_delivery_4h[{y},{mm},{start}]",
                    )

    # battery
    p_c = m.addVars(Y, T, lb=0.0, name="p_c")
    p_d = m.addVars(Y, T, lb=0.0, name="p_d")
    SOC = m.addVars(Y, T, lb=0.0, name="SOC")

    # Traceable renewable-electricity attributes stored in the battery.
    # All variables are continuous, so the model remains a linear program.
    p_c_green = m.addVars(Y, T, lb=0.0, name="p_c_green")
    p_d_green = m.addVars(Y, T, lb=0.0, name="p_d_green")
    SOC_green = m.addVars(Y, T, lb=0.0, name="SOC_green")

    # electrolyzer + H2
    p_EL = m.addVars(Y, T, lb=0.0, name="p_EL")
    h_EL = m.addVars(Y, T, lb=0.0, name="h_EL")

    h_ch = m.addVars(Y, T, lb=0.0, name="h_ch")
    h_dis = m.addVars(Y, T, lb=0.0, name="h_dis")
    S_H2 = m.addVars(Y, T, lb=0.0, name="S_H2")

    h_ref = m.addVars(Y, T, lb=0.0, name="h_ref")

    # HCCGT
    p_HCCGT = m.addVars(Y, T, lb=0.0, name="p_HCCGT")
    h_HCCGT = m.addVars(Y, T, lb=0.0, name="h_HCCGT")

    # reactors
    x = m.addVars(K, Y, T, lb=0.0, name="x")

    # derived loads
    L_E = m.addVars(Y, T, lb=0.0, name="L_E")
    H = m.addVars(Y, T, lb=0.0, name="H")

    # -----------------------------
    # separate optimization enforcement
    # -----------------------------
    for k0 in K_inactive:
        for y in Y:
            if k0 in I:
                m.addConstr(A[k0, y] == 0.0, name=f"forbid_A_inactive[{k0},{y}]")
            for tt in T:
                m.addConstr(x[k0, y, tt] == 0.0, name=f"zero_x_inactive[{k0},{y},{tt}]")

    if not refinery_active:
        for y in Y:
            for tt in T:
                m.addConstr(h_ref[y, tt] == 0.0, name=f"zero_href[{y},{tt}]")

    # -----------------------------
    # capacity mapping by survival window
    # -----------------------------
    for i in I:
        for y in Y:
            expr = gp.quicksum(A[i, tau] for tau in alive_taus(i, y))
            if V0:
                expr += gp.quicksum(A_init.get((i, tau), 0.0) for tau in alive_init_taus(i, y))
            m.addConstr(Kcap[i, y] == expr, name=f"cap_alive[{i},{y}]")

    # The 50-year grid line outlives the 2030-2060 model horizon, but retain the
    # general survival-window form so the formulation stays valid if Y changes.
    for y in Y:
        alive_grid_taus = [
            tau for tau in Y
            if (y - GRID_LINE_LIFE_YEARS) < tau <= y
        ]
        m.addConstr(
            K_grid[y] == gp.quicksum(A_grid[tau] for tau in alive_grid_taus),
            name=f"grid_cap_alive[{y}]",
        )

    # -----------------------------
    # VRE generation
    # -----------------------------
    for r in R:
        for y in Y:
            for tt in T:
                m.addConstr(
                    g[r, y, tt] <= CF[(r, y, tt)] * Kcap[r, y],
                    name=f"gen_ub[{r},{y},{tt}]"
                )
            m.addConstr(
                Kcap[r, y] <= WS_POT[r][c] * WS_POT_upper,
                name=f"WS_POT_{r}[{y}]"
            )

    # -----------------------------
    # battery
    # -----------------------------
    eligible_green_sources = [r for r in R if str(r).upper() in {"W", "PV"}]
    if not eligible_green_sources:
        raise ValueError("RFNBO matching requires at least one eligible source in R: W or PV.")

    for y in Y:
        for tt in T:
            m.addConstr(p_c[y, tt] <= Kcap["BAT", y], name=f"bat_pc_ub[{y},{tt}]")
            m.addConstr(p_d[y, tt] <= Kcap["BAT", y], name=f"bat_pd_ub[{y},{tt}]")
            m.addConstr(SOC[y, tt] <= 4.0 * Kcap["BAT", y], name=f"bat_soc_ub[{y},{tt}]")

            renewable_generation = gp.quicksum(g[r, y, tt] for r in eligible_green_sources)
            m.addConstr(p_c_green[y, tt] <= p_c[y, tt], name=f"green_bat_pc_total[{y},{tt}]")
            m.addConstr(p_d_green[y, tt] <= p_d[y, tt], name=f"green_bat_pd_total[{y},{tt}]")
            m.addConstr(SOC_green[y, tt] <= SOC[y, tt], name=f"green_bat_soc_total[{y},{tt}]")
            m.addConstr(
                p_c_green[y, tt] <= renewable_generation,
                name=f"green_bat_charge_source[{y},{tt}]",
            )

        # SOC dynamics only within season blocks
        for tt in T[1:]:
            if tt in seasonal_break_ts:
                continue
            tt_prev = tt - 1
            m.addConstr(
                SOC[y, tt] == SOC[y, tt_prev]
                + eta_c_BAT * p_c[y, tt]
                - (1.0 / eta_d_BAT) * p_d[y, tt],
                name=f"bat_soc_dyn[{y},{tt}]"
            )

        # Green attributes remain continuous through the existing seasonal
        # operating breakpoints. Start/end at zero prevents cross-year carryover
        # and prevents a free initial stock of green electricity.
        first_t = T[0]
        m.addConstr(
            SOC_green[y, first_t]
            == eta_c_BAT * p_c_green[y, first_t]
            - (1.0 / eta_d_BAT) * p_d_green[y, first_t],
            name=f"green_bat_soc_initial[{y}]",
        )
        for tt in T[1:]:
            tt_prev = tt - 1
            m.addConstr(
                SOC_green[y, tt] == SOC_green[y, tt_prev]
                + eta_c_BAT * p_c_green[y, tt]
                - (1.0 / eta_d_BAT) * p_d_green[y, tt],
                name=f"green_bat_soc_dyn[{y},{tt}]",
            )
        m.addConstr(SOC_green[y, T[-1]] == 0.0, name=f"green_bat_year_end[{y}]")

    # -----------------------------
    # electrolyzer
    # -----------------------------
    for y in Y:
        for tt in T:
            m.addConstr(p_EL[y, tt] <= Kcap["EL", y], name=f"el_ub[{y},{tt}]")
            m.addConstr(h_EL[y, tt] == eta_EL * p_EL[y, tt], name=f"h_el[{y},{tt}]")

        # ramp only within season blocks
        for tt in T[1:]:
            if tt in seasonal_break_ts:
                continue
            tt_prev = tt - 1
            m.addConstr(
                p_EL[y, tt] - p_EL[y, tt_prev] <= RU_EL_h * Kcap["EL", y],
                name=f"el_rup[{y},{tt}]"
            )
            m.addConstr(
                p_EL[y, tt_prev] - p_EL[y, tt] <= RD_EL_h * Kcap["EL", y],
                name=f"el_rdn[{y},{tt}]"
            )

    # -----------------------------
    # HCCGT
    # -----------------------------
    for y in Y:
        for tt in T:
            m.addConstr(p_HCCGT[y, tt] <= Kcap["HCCGT", y], name=f"hccgt_ub[{y},{tt}]")
            m.addConstr(
                h_HCCGT[y, tt] == p_HCCGT[y, tt] / eta_HCCGT,
                name=f"hccgt_fuel[{y},{tt}]"
            )

        # ramp only within season blocks
        for tt in T[1:]:
            if tt in seasonal_break_ts:
                continue
            tt_prev = tt - 1
            m.addConstr(
                p_HCCGT[y, tt] - p_HCCGT[y, tt_prev] <= RU_HCCGT_h * Kcap["HCCGT", y],
                name=f"hccgt_rup[{y},{tt}]"
            )
            m.addConstr(
                p_HCCGT[y, tt_prev] - p_HCCGT[y, tt] <= RD_HCCGT_h * Kcap["HCCGT", y],
                name=f"hccgt_rdn[{y},{tt}]"
            )

    # -----------------------------
    # hydrogen storage
    # -----------------------------
    for y in Y:
        for tt in T:
            m.addConstr(S_H2[y, tt] <= Kcap["HS", y], name=f"hs_stock_ub[{y},{tt}]")
            m.addConstr(h_ch[y, tt] <= gamma_ch_HS * Kcap["HS", y], name=f"hs_ch_ub[{y},{tt}]")
            m.addConstr(h_dis[y, tt] <= gamma_dis_HS * Kcap["HS", y], name=f"hs_dis_ub[{y},{tt}]")


        # stock dynamics only within season blocks
        for tt in T[1:]:
            if tt in seasonal_break_ts:
                continue
            tt_prev = tt - 1
            m.addConstr(
                S_H2[y, tt] == S_H2[y, tt_prev]
                + eta_ch_HS * h_ch[y, tt]
                - (1.0 / eta_dis_HS) * h_dis[y, tt],
                name=f"hs_dyn[{y},{tt}]"
            )
        # Close the cycle between the last and first hours.
        m.addConstr(
            S_H2[y, T[-1]] == S_H2[y, T[0]],
            name=f"hs_annual_closure[{y}]"
            )



    # -----------------------------
    # minimum load requirement for synthesis reactors
    # -----------------------------
    MINLOAD_REACTORS = {"NH3", "MeOH-CH", "MeOH-CO2"}
    MINLOAD_FRAC = 0.40

    # Sort model years and define previous-year mapping
    Y_sorted = sorted(list(Y))
    prev_y_map = {
        y: (Y_sorted[idx - 1] if idx > 0 else None)
        for idx, y in enumerate(Y_sorted)
    }

    def _get_annual_demand(k, y):
        """
        Get annual demand for product k in year y.
        If k is not active in the current run, return 0.
        """
        if k not in demand_prod:
            return 0.0

        Ddict = demand_prod[k]

        if hasattr(Ddict, "get"):
            return float(Ddict.get(y, 0.0))

        return float(Ddict[y])

    # Demand-adjusted minimum-load coefficient:
    # theta[k,y] = 1 if demand is increasing or unchanged;
    # theta[k,y] = current demand / previous demand if demand is decreasing;
    # theta[k,y] = 0 if both current and previous demand are zero.
    minload_scale = {}

    for k in K:
        if (k in MINLOAD_REACTORS) and (k in K_active):
            for y in Y:
                y_prev = prev_y_map[y]
                D_curr = _get_annual_demand(k, y)

                if y_prev is None:
                    # First model year: no previous year for comparison
                    theta = 1.0 if D_curr > 0.0 else 0.0
                else:
                    D_prev = _get_annual_demand(k, y_prev)

                    if D_prev <= 0.0:
                        # If previous demand is zero:
                        # - current > 0 means demand is rising from zero, use 1
                        # - current = 0 means no production, use 0
                        theta = 1.0 if D_curr > 0.0 else 0.0
                    else:
                        if D_curr >= D_prev:
                            theta = 1.0
                        else:
                            theta = D_curr / D_prev

                minload_scale[(k, y)] = float(theta)

    # -----------------------------
    # reactor capacity and ramping
    # -----------------------------
    for k in K:
        for y in Y:
            for tt in T:
                # upper bound: reactor hourly load cannot exceed installed capacity
                m.addConstr(
                    x[k, y, tt] <= Kcap[k, y],
                    name=f"rx_ub[{k},{y},{tt}]"
                )

                # lower bound:
                # active synthesis reactors must operate at
                # >= 40% * demand-adjustment coefficient * installed capacity
                #
                # If annual demand falls to zero, theta becomes 0,
                # so the lower bound becomes x >= 0 and will not cause infeasibility.
                if (k in MINLOAD_REACTORS) and (k in K_active):
                    theta = minload_scale[(k, y)]
                    m.addConstr(
                        x[k, y, tt] >= MINLOAD_FRAC * theta * Kcap[k, y],
                        name=f"rx_minload_scaled[{k},{y},{tt}]"
                    )

            # ramp only within season blocks
            for tt in T[1:]:
                if tt in seasonal_break_ts:
                    continue
                tt_prev = tt - 1

                m.addConstr(
                    x[k, y, tt] - x[k, y, tt_prev] <= RU_k_h[k] * Kcap[k, y],
                    name=f"rx_rup[{k},{y},{tt}]"
                )

                m.addConstr(
                    x[k, y, tt_prev] - x[k, y, tt] <= RD_k_h[k] * Kcap[k, y],
                    name=f"rx_rdn[{k},{y},{tt}]"
                )

    # -----------------------------
    # derived electric load and heat demand
    # -----------------------------
    for y in Y:
        for tt in T:
            m.addConstr(
                L_E[y, tt] == gp.quicksum(aE[k] * x[k, y, tt] for k in K),
                name=f"load_e_def[{y},{tt}]"
            )
            m.addConstr(
                H[y, tt] == gp.quicksum(aQ[k] * x[k, y, tt] for k in K),
                name=f"heat_def[{y},{tt}]"
            )

    # -----------------------------
    # hydrogen balance
    # -----------------------------
    for y in Y:
        for tt in T:
            m.addConstr(
                h_EL[y, tt] + h_dis[y, tt]
                == h_ch[y, tt]
                + gp.quicksum(aH2[k] * x[k, y, tt] for k in K)
                + h_ref[y, tt]
                + h_HCCGT[y, tt],
                name=f"h2_bal[{y},{tt}]"
            )

    # -----------------------------
    # power balance
    # -----------------------------
    for y in Y:
        for tt in T:
            m.addConstr(
                gp.quicksum(g[r, y, tt] for r in R)
                + e_buy[y, tt]
                + p_d[y, tt]
                + p_HCCGT[y, tt]
                == p_EL[y, tt]
                + L_E[y, tt]
                + p_c[y, tt]
                + e_sell[y, tt],
                name=f"pwr_bal[{y},{tt}]"
            )

    # -----------------------------
    # RFNBO temporal matching (100% whole-project electricity demand)
    # -----------------------------
    def _green_match_lhs(y, time_block):
        return gp.quicksum(
            gp.quicksum(g[r, y, tt] for r in eligible_green_sources)
            + p_d_green[y, tt]
            - p_c_green[y, tt]
            - e_sell[y, tt]
            for tt in time_block
        )

    def _green_match_rhs(y, time_block):
        return GREEN_MATCH_RATIO * gp.quicksum(
            p_EL[y, tt] + L_E[y, tt]
            for tt in time_block
        )

    for y in Y:
        if green_match_mode == "hourly":
            for tt in T:
                m.addConstr(
                    _green_match_lhs(y, [tt]) >= _green_match_rhs(y, [tt]),
                    name=f"green_match_hourly[{y},{tt}]",
                )
        elif green_match_mode == "monthly":
            for mm in M:
                m.addConstr(
                    _green_match_lhs(y, hours_in_month[mm])
                    >= _green_match_rhs(y, hours_in_month[mm]),
                    name=f"green_match_monthly[{y},{mm}]",
                )
        else:  # annual
            m.addConstr(
                _green_match_lhs(y, T) >= _green_match_rhs(y, T),
                name=f"green_match_annual[{y}]",
            )

    # -----------------------------
    # demand satisfaction
    # -----------------------------
    for y in Y:
        if annual_demand_only:
            # =========================================================
            # Case 1: annual_demand_only = True
            #
            # Chemical products:
            #   1) annual total demand must be satisfied
            #   2) within each season, the three months have equal MONTHLY total output
            #   3) between seasons, monthly output can differ
            #
            # Refinery H2:
            #   1) annual total refinery H2 demand must be satisfied
            #   2) within each season, every hour has the same h_ref
            #   3) between seasons, h_ref can differ
            # =========================================================

            # chemical products: annual demand + in-season equal monthly total
            for kk, Ddict in demand_prod.items():
                # annual total
                m.addConstr(
                    gp.quicksum(x[kk, y, tt] for tt in T) == float(Ddict[y]),
                    name=f"dem_{kk}[{y}]"
                )

                # monthly total production
                month_total = {}
                for mm in M:
                    month_total[mm] = gp.quicksum(
                        x[kk, y, tt] for tt in hours_in_month[mm]
                    )

                # within each season, the three months have equal monthly total output
                for seas, months in SEASONS.items():
                    m1, m2, m3 = months
                    m.addConstr(
                        month_total[m1] == month_total[m2],
                        name=f"month_eq_{kk}[{y},{seas},{m1}={m2}]"
                    )
                    m.addConstr(
                        month_total[m1] == month_total[m3],
                        name=f"month_eq_{kk}[{y},{seas},{m1}={m3}]"
                    )

            # refinery H2: annual demand + in-season fully flat hourly demand
            if refinery_active:
                # annual total
                m.addConstr(
                    gp.quicksum(h_ref[y, tt] for tt in T) == float(D_REFH2[y]),
                    name=f"dem_REFH2[{y}]"
                )

                # within each season, every hour has the same refinery H2 demand
                # between seasons, the hourly level can differ
                for seas, months in SEASONS.items():
                    season_hours = []
                    for mm in months:
                        season_hours.extend(hours_in_month[mm])

                    if len(season_hours) >= 2:
                        tt0 = season_hours[0]
                        for tt in season_hours[1:]:
                            m.addConstr(
                                h_ref[y, tt] == h_ref[y, tt0],
                                name=f"flat_REFH2_season[{y},{seas},{tt}]"
                            )

        else:
            # =========================================================
            # Case 2: annual_demand_only = False
            #
            # Chemical products:
            #   1) no seasonal variation
            #   2) every month has equal total output
            #   3) daily output does not need to be equal
            #
            # Refinery H2:
            #   1) fully rigid
            #   2) every hour in the whole year has the same h_ref
            # =========================================================

            # chemical products: equal monthly total output across all months
            for kk, Ddict in demand_prod.items():
                monthly_dem = float(Ddict[y]) / 12.0

                for mm in M:
                    m.addConstr(
                        gp.quicksum(x[kk, y, tt] for tt in hours_in_month[mm]) == monthly_dem,
                        name=f"dem_month_{kk}[{y},{mm}]"
                    )

            # refinery H2: fully flat hourly demand across the whole year
            if refinery_active:
                hourly_ref = float(D_REFH2[y]) / 8760.0

                for tt in T:
                    m.addConstr(
                        h_ref[y, tt] == hourly_ref,
                        name=f"dem_hour_REFH2[{y},{tt}]"
                    )

    # -----------------------------
    # annual net electricity purchase = sale
    # -----------------------------
    if buy_equal_sale is True:
        for y in Y:
            m.addConstr(
                gp.quicksum(e_buy[y, tt] - e_sell[y, tt] for tt in T) == 0.0,
                name=f"net_grid[{y}]"
            )

    # -----------------------------
    # annual electricity sale cap
    # -----------------------------
    load_max = max_load_interact

    for y in Y:
        m.addConstr(
            gp.quicksum(e_sell[y, tt] for tt in T)
            <=
            annual_grid_export_share_max_by_year[y]
            * gp.quicksum(g[r, y, tt] for r in R for tt in T),
            name=f"sell_cap_annual[{y}]"
        )

    # -----------------------------
    # annual wind and PV generation cap
    # total VRE generation must not exceed 120% of whole-project electricity use
    # (electrolyzer electricity + all other project electricity; battery charging excluded)
    # -----------------------------
    annual_vre_to_project_load_max = 1.20

    for y in Y:
        m.addConstr(
            gp.quicksum(g[r, y, tt] for r in R for tt in T)
            <=
            annual_vre_to_project_load_max * gp.quicksum(
                p_EL[y, tt] + L_E[y, tt]
                for tt in T
            ),
            name=f"vre_generation_cap_annual[{y}]"
        )

    # -----------------------------
    # Optional hydrogen-fired generation
    if HCCGT_open is False:
        for y in Y:
            m.addConstr(
                Kcap["HCCGT", y] == 0.0,
                name=f"disable_HCCGT[{y}]"
            )

    # -----------------------------
    # shared bidirectional grid-connection capacity
    # -----------------------------
    for y in Y:
        for tt in T:
            m.addConstr(
                e_buy[y, tt] + e_sell[y, tt] <= K_grid[y],
                name=f"grid_connection_cap[{y},{tt}]",
            )

    # -----------------------------
    # hourly electricity buy/sell safeguard using mapped typical-day load
    # This original 30%-of-load limit is deliberately retained in addition to
    # the new physical grid-connection capacity.
    # -----------------------------
    for y in Y:
        for tt in T:
            load_cap = get_load_mw(y, tt)
            m.addConstr(
                e_sell[y, tt] <= load_max * load_cap,
                name=f"sell_cap_hour[{y},{tt}]"
            )
            m.addConstr(
                e_buy[y, tt] <= load_max * load_cap,
                name=f"buy_cap_hour[{y},{tt}]"
            )

    # -----------------------------
    # global no-coupling switch
    # -----------------------------
    if not coup:
        for y in Y:
            for tt in T:
                m.addConstr(e_sell[y, tt] == 0.0, name=f"sell_zero[{y},{tt}]")
                m.addConstr(e_buy[y, tt] == 0.0, name=f"buy_zero[{y},{tt}]")

    # -----------------------------
    # objective
    # -----------------------------
    obj = gp.LinExpr()

    for y in Y:
        disc = delta_y[y]

        fixed_cost_y = gp.quicksum(
            (c_cap[(i, y)] + c_fom[(i, y)]) * Kcap[i, y]
            for i in I
        )
        fixed_cost_y += grid_line_annual_cost_cny_per_mw * K_grid[y]

        op_cost_y = gp.LinExpr()
        for tt in T:
            buy_price = get_pi_buy(y, tt)
            sell_price = get_pi_sell(y, tt)
            heat_price = get_pi_Q(y, tt)

            op_cost_y += (
                buy_price * e_buy[y, tt]
                - sell_price * e_sell[y, tt]
                + heat_price * H[y, tt]
                + gp.quicksum(c_vom_other[(k, y)] * x[k, y, tt] for k in K)
            )

        if capacity_contract_resolution == "annual":
            capacity_revenue_y = annual_capacity_price.get(y, 0.0) * K_IND_ANNUAL[y]
        else:
            capacity_revenue_y = gp.quicksum(
                capacity_price.get((y, mm), 0.0) * K_IND[y, mm] for mm in M
            )
        obj += disc * (fixed_cost_y + op_cost_y - capacity_revenue_y)

    m.setObjective(obj, GRB.MINIMIZE)
    m.Params.OutputFlag = 1
    solver_threads_raw = os.environ.get(
        "CHEM_GUROBI_THREADS",
        os.environ.get("SLURM_CPUS_PER_TASK", "60"),
    )
    try:
        solver_threads = int(solver_threads_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid CHEM_GUROBI_THREADS/SLURM_CPUS_PER_TASK value: {solver_threads_raw!r}"
        ) from exc
    if solver_threads <= 0:
        raise ValueError(f"Gurobi thread count must be positive; got {solver_threads}")
    m.Params.Threads = solver_threads
    m.Params.Method = 2
    m.Params.Crossover = 0
    m.Params.BarConvTol = 0.1
    m.Params.BarIterLimit = 200
    m.Params.Presolve = 2
    m.Params.NumericFocus = 2
    m.Params.BarHomogeneous = 1
    m.Params.FeasibilityTol = 0.01
    m.Params.OptimalityTol = 0.01

    vars_out = {
        # capacities
        "Kcap": Kcap,
        "A": A,
        "K_grid": K_grid,
        "K_IND": K_IND,
        "K_IND_ANNUAL": K_IND_ANNUAL,
        "capacity_mode": capacity_mode,
        "capacity_price": capacity_price,
        "annual_capacity_price": annual_capacity_price,
        "capacity_event_blocks": capacity_event_blocks,
        "capacity_reference_net_load": capacity_reference_net_load,
        "capacity_reference_raw_net_load": capacity_reference_raw_net_load,
        "capacity_contract_resolution": f"{capacity_contract_resolution}_4h_average",
        "A_grid": A_grid,

        # power system
        "g": g,
        "e_buy": e_buy,
        "e_sell": e_sell,

        # MW-based grid-line parameters for post-processing
        "grid_distance_km": grid_distance_km,
        "grid_line_capex_cny_per_mw_km": GRID_LINE_CAPEX_CNY_PER_MW_KM,
        "grid_line_life_years": GRID_LINE_LIFE_YEARS,
        "grid_line_crf": grid_line_crf,
        "grid_line_annual_cost_cny_per_mw": grid_line_annual_cost_cny_per_mw,
        "annual_grid_export_share_max_by_year": {
            int(y): float(annual_grid_export_share_max_by_year[y]) for y in Y
        },
        "solver_threads": solver_threads,

        # battery
        "p_c": p_c,
        "p_d": p_d,
        "SOC": SOC,
        "p_c_green": p_c_green,
        "p_d_green": p_d_green,
        "SOC_green": SOC_green,

        # fixed RFNBO matching configuration
        "green_match_mode": green_match_mode,
        "green_match_ratio": GREEN_MATCH_RATIO,
        "eligible_green_sources": eligible_green_sources,

        # electrolyzer & hydrogen
        "p_EL": p_EL,
        "h_EL": h_EL,

        # hydrogen storage
        "h_ch": h_ch,
        "h_dis": h_dis,
        "S_H2": S_H2,

        # refinery H2
        "h_ref": h_ref,

        # HCCGT
        "p_HCCGT": p_HCCGT,
        "h_HCCGT": h_HCCGT,

        # chemical production
        "x": x,

        # derived loads
        "L_E": L_E,
        "H": H,

        # calendar maps for post-processing
        "T": T,
        "D": D,
        "month_of_t": month_of_t,
        "day_of_t": day_of_t,
        "hour_of_day": hour_of_day,
        "seg6_of_t": seg6_of_t,
        "hours_in_month": hours_in_month,
        "hours_in_day": hours_in_day,
        "days_in_month": days_in_month,
        "seasonal_break_ts": seasonal_break_ts,
    }

    return m, vars_out
