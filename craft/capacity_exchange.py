"""Energy and firm capacity exchange between the power and chemical models.

Net imports are positive. The calendar has 365 days in each model year.
MFC and AFC both credit reductions in positive EEO net imports and net exports.
They use the same EEO periods, with monthly (MFC) or annual (AFC) delivery.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import CHEMICAL_SCENARIOS, POWER_SCENARIOS, exchange_inputs
from .power_workflow import validate_model_contract

IM_PARTS = ("East_Inner_Mongolia", "West_Inner_Mongolia")
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
CHEM_YEARS = (2030, 2040, 2050, 2060)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_energy_template(template_path, metadata_path):
    """Read the electricity price metadata supplied with the chemical workbook."""
    template_path = Path(template_path)
    metadata_path = Path(metadata_path)
    if not template_path.is_file():
        raise FileNotFoundError(f"Energy-price workbook is missing: {template_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Energy-price metadata is missing: {metadata_path}")
    return read_json(metadata_path)


def currency_to_cny(power_inputs):
    frame = pd.read_csv(Path(power_inputs) / "financials.csv")
    value = float(frame["currency_to_cny"].iloc[0]) if "currency_to_cny" in frame else 7.0
    if not np.isfinite(value) or value <= 0:
        raise ValueError("currency_to_cny must be finite and positive")
    return value


def checked_csv(path, columns, keys):
    frame = pd.read_csv(path)
    missing = set(columns) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Empty or invalid file {path}; missing columns: {missing}")
    if frame[list(columns)].isna().any().any() or frame.duplicated(list(keys)).any():
        raise ValueError(f"Missing values or duplicate keys in {path}")
    return frame


def timepoint_parts(value):
    y, m, d, h = map(int, str(value).split("."))
    if not 1 <= m <= 12 or not 1 <= d <= MONTH_DAYS[m - 1] or h not in range(0, 24, 4):
        raise ValueError(f"Invalid 365-day four-hour timepoint: {value}")
    hour = (sum(MONTH_DAYS[:m - 1]) + d - 1) * 24 + h + 1
    return y, hour


def hour_to_month(hour):
    """Map the chemical model's one-based 8760-hour index to calendar month."""
    hour = int(hour)
    if hour < 1 or hour > 8760:
        raise ValueError(f"Hour must be in 1..8760; received {hour}")
    day = (hour - 1) // 24 + 1
    cumulative = 0
    for month, days in enumerate(MONTH_DAYS, 1):
        cumulative += days
        if day <= cumulative:
            return month
    raise AssertionError("Unreachable calendar mapping")


def load_zone_map(power_inputs):
    path = Path(power_inputs) / "loads.csv"
    frame = checked_csv(path, ["load_zone", "TIMEPOINT", "zone_demand_mw"], ["load_zone", "TIMEPOINT"])
    parts = frame.TIMEPOINT.map(timepoint_parts)
    frame["period"] = [p[0] for p in parts]
    frame["hour"] = [p[1] for p in parts]
    frame["month"] = frame.hour.map(hour_to_month)
    if not np.isfinite(frame.zone_demand_mw).all() or (frame.zone_demand_mw < 0).any():
        raise ValueError("Base loads must be finite and nonnegative")
    counts = frame.groupby(["load_zone", "period"]).size()
    if not counts.eq(2190).all():
        raise ValueError("Each power zone/period must contain 2,190 timepoints")
    frame["province"] = frame.load_zone.str.replace("_", " ", regex=False)
    im = frame.load_zone.isin(IM_PARTS)
    frame.loc[im, "province"] = "Inner Mongolia"
    frame["allocation_share"] = 1.0
    if im.any():
        sub = frame.loc[im]
        if not sub.groupby("TIMEPOINT").size().eq(2).all():
            raise ValueError("Both Inner Mongolia zones are required at every timepoint")
        total = sub.groupby("TIMEPOINT").zone_demand_mw.transform("sum")
        frame.loc[im, "allocation_share"] = np.where(total > 0, sub.zone_demand_mw / total, 0.5)
    return frame


def read_hourly(root, province, chemical, years=CHEM_YEARS):
    path = Path(root) / province / f"{chemical}_grid_exchange.csv"
    frame = checked_csv(path, ["year", "hour", "net_mw"], ["year", "hour"])
    expected = pd.MultiIndex.from_product([years, range(1, 8761)], names=["year", "hour"])
    actual = pd.MultiIndex.from_frame(frame[["year", "hour"]])
    if len(actual) != len(expected) or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Incomplete hourly results: {path}")
    if not np.isfinite(frame.net_mw).all():
        raise ValueError(f"Non-finite exchange in {path}")
    return frame.sort_values(["year", "hour"]).reset_index(drop=True)


def load_capacity_contract(signal_dir, reference_dir, province, chemical, years,
                           expected_source_scenario="EEO",
                           reference_mode="chemical_result",
                           contract_resolution="monthly"):
    signal_dir = Path(signal_dir)
    expected_source_scenario = str(expected_source_scenario).upper()
    if expected_source_scenario not in {"POWER_ONLY", "EEO"}:
        raise ValueError("Chemical capacity signals must originate from POWER_ONLY or EEO")
    if reference_mode not in {"chemical_result", "zero", "positive_import_from_EEO"}:
        raise ValueError(f"Unknown capacity reference mode: {reference_mode}")
    contract_resolution = str(contract_resolution).lower()
    if contract_resolution not in {"monthly", "annual"}:
        raise ValueError(f"Unknown capacity contract resolution: {contract_resolution}")
    validate_signals(signal_dir, expected_source_scenario)
    prices = checked_csv(signal_dir / "monthly_capacity_price.csv",
        ["province", "period", "month", "SP_CNY_per_MW_month"],
        ["province", "period", "month"])
    selected = prices[prices.province.eq(province) & prices.period.isin(years)].copy()
    expected_price_keys = {(int(y), m) for y in years for m in range(1, 13)}
    actual_price_keys = set(zip(selected.period.astype(int), selected.month.astype(int)))
    if actual_price_keys != expected_price_keys:
        missing = sorted(expected_price_keys - actual_price_keys)[:5]
        extra = sorted(actual_price_keys - expected_price_keys)[:5]
        raise ValueError(
            f"Incomplete monthly capacity prices for {province}; missing={missing}, extra={extra}"
        )
    sp = {
        (int(r.period), int(r.month)): float(r.SP_CNY_per_MW_month)
        for r in selected.itertuples()
    }
    annual_prices = checked_csv(signal_dir / "annual_capacity_price.csv",
        ["province", "period", "SP_CNY_per_MW_year"],
        ["province", "period"])
    selected_annual = annual_prices[
        annual_prices.province.eq(province) & annual_prices.period.isin(years)
    ].copy()
    expected_annual_keys = {int(y) for y in years}
    actual_annual_keys = set(selected_annual.period.astype(int))
    if actual_annual_keys != expected_annual_keys:
        raise ValueError(f"Incomplete annual capacity prices for {province}")
    annual_sp = {
        int(r.period): float(r.SP_CNY_per_MW_year)
        for r in selected_annual.itertuples()
    }
    allocation = checked_csv(signal_dir / "capacity_allocation.csv",
        ["load_zone", "TIMEPOINT", "province", "period", "hour", "allocation_share", "alpha"],
        ["load_zone", "TIMEPOINT"])
    rows = allocation[allocation.province.eq(province) & allocation.period.isin(years) & allocation.alpha.eq(1)]
    event_blocks = {(int(r.period), int(r.hour)) for r in rows.itertuples()}
    if any(start < 1 or start + 3 > 8760 or (start - 1) % 4 for _, start in event_blocks):
        raise ValueError(f"Invalid four-hour capacity-event block for {province}")
    raw_ref = None
    if reference_mode in {"chemical_result", "positive_import_from_EEO"}:
        if not reference_dir:
            raise ValueError("Chemical-result capacity reference requires reference_dir")
        reference = read_hourly(reference_dir, province, chemical, years)
        raw_ref = {
            (int(r.year), int(r.hour)): float(r.net_mw)
            for r in reference.itertuples()
        }
        if reference_mode == "positive_import_from_EEO":
            # Power operates on native four-hour blocks. Use the positive part
            # of the EEO block-average net import as the eligible load-reduction
            # baseline, replicated across the four chemical hours so the
            # common delivery constraint retains its existing linear form.
            reference = reference.copy()
            reference["block_start"] = ((reference.hour - 1) // 4) * 4 + 1
            block_average = reference.groupby(
                ["year", "block_start"]
            ).net_mw.transform("mean")
            reference["eligible_reference_mw"] = block_average.clip(lower=0.0)
            ref = {
                (int(r.year), int(r.hour)): float(r.eligible_reference_mw)
                for r in reference.itertuples()
            }
        else:
            ref = raw_ref.copy()
    else:
        if reference_dir:
            raise ValueError("Zero capacity reference must not use reference_dir")
        ref = {(int(year), hour): 0.0 for year in years for hour in range(1, 8761)}
        raw_ref = ref.copy()
    for year, month in sorted(expected_price_keys):
        if not np.isfinite(sp[year, month]) or sp[year, month] < 0:
            raise ValueError(f"Invalid monthly capacity price: {province}/{year}/{month}")
        has_event = any(
            y == year and hour_to_month(start) == month for y, start in event_blocks
        )
        if sp[year, month] > 0 and not has_event:
            raise ValueError(
                f"Positive monthly capacity price without events: {province}/{year}/{month}"
            )
    for year in sorted(expected_annual_keys):
        if not np.isfinite(annual_sp[year]) or annual_sp[year] < 0:
            raise ValueError(f"Invalid annual capacity price: {province}/{year}")
        if not np.isclose(
                annual_sp[year], sum(sp[year, month] for month in range(1, 13)),
                rtol=1e-9, atol=1e-6):
            raise ValueError(f"Annual capacity price differs from monthly sum: {province}/{year}")
    return dict(capacity_mode=True, capacity_price=sp,
                annual_capacity_price=annual_sp,
                capacity_contract_resolution=contract_resolution,
                capacity_event_blocks=event_blocks,
                capacity_reference_net_load=ref,
                capacity_reference_raw_net_load=raw_ref)


def validate_signals(folder, expected_source_scenario="EEO"):
    folder = Path(folder)
    manifest = read_json(folder / "capacity_signal_manifest.json")
    expected_source_scenario = str(expected_source_scenario).upper()
    if manifest["source_scenario"] != expected_source_scenario:
        raise ValueError(
            f"Capacity signals must originate from {expected_source_scenario}; "
            f"received {manifest['source_scenario']}"
        )
    validate_model_contract(manifest)
    for name, digest in manifest["files"].items():
        if file_hash(folder / name) != digest:
            raise ValueError(f"Capacity signal changed after pricing: {name}")
    return manifest


def export_chemical_contract(root, province, chemical, model, variables, data, metadata):
    """Write the chemical model's exchange and capacity records."""
    folder = Path(root) / province
    rows = [{"year": y, "hour": h,
             "net_mw": variables["e_buy"][y, h].X - variables["e_sell"][y, h].X}
            for y in data["Y"] for h in variables["T"]]
    grid = pd.DataFrame(rows)
    write_csv(folder / f"{chemical}_grid_exchange.csv", grid)
    contracts, hourly_performance, block_performance = [], [], []
    for y in data["Y"]:
        for month in data["M"]:
            k = float(variables["K_IND"][y, month].X)
            sp = float(variables["capacity_price"].get((y, month), 0.0))
            contracts.append({
                "province": province,
                "chemical": chemical,
                "period": y,
                "month": month,
                "K_IND_MW": k,
                "SP_CNY_per_MW_month": sp,
                "capacity_revenue_CNY_month": sp * k,
            })
    for y, block_start in sorted(variables["capacity_event_blocks"]):
        month = hour_to_month(block_start)
        k = float(variables["K_IND"][y, month].X)
        support, actual_values, eligible_references, raw_references = [], [], [], []
        for hour in range(block_start, block_start + 4):
            actual = float(variables["e_buy"][y, hour].X - variables["e_sell"][y, hour].X)
            ref = float(variables["capacity_reference_net_load"][y, hour])
            raw_ref = float(variables["capacity_reference_raw_net_load"][y, hour])
            support_mw = ref - actual
            support.append(support_mw)
            actual_values.append(actual)
            eligible_references.append(ref)
            raw_references.append(raw_ref)
            hourly_performance.append({
                "year": y,
                "month": month,
                "block_start_hour": block_start,
                "hour": hour,
                "reference_mw": ref,
                "raw_reference_mw": raw_ref,
                "actual_mw": actual,
                "support_mw": support_mw,
                "K_IND_MW": k,
            })
        average_support = float(np.mean(support))
        average_actual = float(np.mean(actual_values))
        average_reference = float(np.mean(eligible_references))
        average_raw_reference = float(np.mean(raw_references))
        block_performance.append({
            "year": y,
            "month": month,
            "block_start_hour": block_start,
            "K_IND_MW": k,
            "block_raw_reference_net_mw": average_raw_reference,
            "block_eligible_reference_mw": average_reference,
            "block_actual_net_mw": average_actual,
            "block_net_export_mw": max(-average_actual, 0.0),
            "block_load_reduction_mw": max(
                average_reference - max(average_actual, 0.0), 0.0
            ),
            "block_average_support_mw": average_support,
            "block_min_hourly_support_mw": float(np.min(support)),
            "block_max_hourly_support_mw": float(np.max(support)),
            "block_average_slack_mw": average_support - k,
        })
    write_csv(folder / f"{chemical}_capacity.csv", pd.DataFrame(contracts))
    annual_capacity_path = None
    if variables.get("capacity_contract_resolution") == "annual_4h_average":
        annual_capacity_path = folder / f"{chemical}_capacity_annual.csv"
        annual_rows = []
        for y in data["Y"]:
            k = float(variables["K_IND_ANNUAL"][y].X)
            price = float(variables["annual_capacity_price"].get(y, 0.0))
            annual_rows.append({
                "province": province,
                "chemical": chemical,
                "period": y,
                "K_IND_ANNUAL_MW": k,
                "SP_CNY_per_MW_year": price,
                "capacity_revenue_CNY_year": k * price,
            })
        write_csv(annual_capacity_path, pd.DataFrame(annual_rows))
    write_csv(folder / f"{chemical}_capacity_performance.csv", pd.DataFrame(
        hourly_performance,
        columns=["year", "month", "block_start_hour", "hour", "reference_mw",
                 "raw_reference_mw", "actual_mw", "support_mw", "K_IND_MW"],
    ))
    write_csv(folder / f"{chemical}_capacity_performance_4h.csv", pd.DataFrame(
        block_performance,
        columns=["year", "month", "block_start_hour", "K_IND_MW",
                 "block_raw_reference_net_mw", "block_eligible_reference_mw",
                 "block_actual_net_mw", "block_net_export_mw",
                 "block_load_reduction_mw",
                 "block_average_support_mw", "block_min_hourly_support_mw",
                 "block_max_hourly_support_mw", "block_average_slack_mw"],
    ))
    metadata = dict(metadata, complete=True, solver_status=int(model.Status),
                    grid_sha256=file_hash(folder / f"{chemical}_grid_exchange.csv"),
                    capacity_sha256=file_hash(folder / f"{chemical}_capacity.csv"))
    if annual_capacity_path is not None:
        metadata["capacity_annual_sha256"] = file_hash(annual_capacity_path)
    write_json(folder / f"{chemical}_run.json", metadata)


def prepare_exchange(power_inputs, results_dir, scenario, actual_dir, provinces, chemicals,
                     reference_dir=None, signal_dir=None,
                     capacity_reference_mode=None,
                     capacity_signal_source_scenario=None,
                     capacity_contract_resolution=None):
    scenario = scenario.upper()
    if scenario not in CHEMICAL_SCENARIOS:
        raise ValueError("Exchange preparation requires EEO, MFC or AFC")
    if not provinces or not chemicals or len(set(provinces)) != len(provinces) or len(set(chemicals)) != len(chemicals):
        raise ValueError("Expected provinces/chemicals must be nonempty and unique")
    technical_defaults = {
        "EEO": ("self", None, "monthly"),
        "MFC": ("positive_import_from_EEO", "EEO", "monthly"),
        "AFC": ("positive_import_from_EEO", "EEO", "annual"),
    }
    default_reference_mode, default_signal_scenario, default_resolution = technical_defaults[scenario]
    capacity_reference_mode = capacity_reference_mode or default_reference_mode
    capacity_signal_source_scenario = (
        str(capacity_signal_source_scenario).upper()
        if capacity_signal_source_scenario is not None else default_signal_scenario
    )
    capacity_contract_resolution = str(
        capacity_contract_resolution or default_resolution
    ).lower()
    if (capacity_reference_mode, capacity_signal_source_scenario,
            capacity_contract_resolution) != technical_defaults[scenario]:
        raise ValueError(f"Capacity accounting contract does not match {scenario}")
    if scenario in {"MFC", "AFC"} and (not reference_dir or not signal_dir):
        raise ValueError(f"{scenario} requires EEO reference results and EEO capacity signals")
    reference_dir = actual_dir if scenario == "EEO" else reference_dir
    signals = None
    if scenario in ("MFC", "AFC"):
        signals = validate_signals(signal_dir, capacity_signal_source_scenario)
        if not (Path(signal_dir) / "reference_grid_exchange.csv").is_file():
            raise ValueError(
                "The bundled Xinjiang signals support standalone chemical solves. "
                "To export MFC or AFC power inputs, use --capacity-signal-dir with "
                "the signals from your EEO power run for both solve and prepare-inputs."
            )
        if not np.isclose(signals["currency_to_cny"], currency_to_cny(power_inputs)):
            raise ValueError(f"Currency conversion differs from {capacity_signal_source_scenario} signals")
        if signals["base_load_sha256"] != file_hash(Path(power_inputs) / "loads.csv"):
            raise ValueError(f"Base loads differ from {capacity_signal_source_scenario} signals")
    mapping = load_zone_map(power_inputs)
    unknown = set(provinces) - set(mapping.province)
    if unknown:
        raise ValueError(f"Unknown chemical provinces: {unknown}")
    profiles, contracts = [], []
    fingerprints, templates, energy_metadata_hashes = set(), set(), set()
    for province in provinces:
        combined = None
        for chemical in chemicals:
            actual = read_hourly(actual_dir, province, chemical)
            meta = read_json(Path(actual_dir) / province / f"{chemical}_run.json")
            if not meta.get("complete"):
                raise ValueError(f"Incomplete chemical solve: {province}/{chemical}")
            if meta["scenario"] != scenario:
                raise ValueError("Chemical result scenario mismatch")
            if scenario in {"MFC", "AFC"} and (
                    meta.get("capacity_accounting_mode") != "full_export_plus_reduction_from_EEO" or
                    meta.get("capacity_reference_mode") != "positive_import_from_EEO" or
                    meta.get("capacity_signal_source_scenario") != "EEO"):
                raise ValueError(
                    f"{scenario} result does not use the full-export-plus-EEO-reduction contract: "
                    f"{province}/{chemical}"
                )
            expected_resolution_label = f"{capacity_contract_resolution}_4h_average"
            if meta.get("capacity_contract_resolution", "monthly_4h_average") != expected_resolution_label:
                raise ValueError(
                    f"{scenario} result uses the wrong capacity-contract resolution: "
                    f"{province}/{chemical}"
                )
            fingerprints.add(meta["config_fingerprint"])
            templates.add(meta["template_sha256"])
            energy_metadata_hashes.add(meta.get("energy_price_metadata_sha256"))
            if file_hash(Path(actual_dir) / province / f"{chemical}_grid_exchange.csv") != meta["grid_sha256"]:
                raise ValueError("Chemical exchange changed after solve")
            ref = read_hourly(reference_dir, province, chemical)
            ref_meta = read_json(Path(reference_dir) / province / f"{chemical}_run.json")
            if not ref_meta.get("complete"):
                raise ValueError(f"Incomplete chemical reference: {province}/{chemical}")
            if ref_meta["scenario"] != "EEO":
                raise ValueError("Chemical reference scenario mismatch")
            for field in ("template_sha256", "config_fingerprint"):
                if meta[field] != ref_meta[field]:
                    raise ValueError(f"EEO/{scenario} {field} differs: {province}/{chemical}")
            if meta.get("energy_price_metadata_sha256") != ref_meta.get("energy_price_metadata_sha256"):
                raise ValueError(f"EEO/{scenario} energy-price provenance differs: {province}/{chemical}")
            if file_hash(Path(reference_dir) / province / f"{chemical}_grid_exchange.csv") != ref_meta["grid_sha256"]:
                raise ValueError("EEO reference changed after solve")
            values = actual[["year", "hour", "net_mw"]].rename(columns={"net_mw": "actual"})
            values["reference"] = ref.net_mw.to_numpy()
            combined = values if combined is None else combined.assign(
                actual=combined.actual + values.actual, reference=combined.reference + values.reference)
            cap_path = Path(actual_dir) / province / f"{chemical}_capacity.csv"
            if file_hash(cap_path) != meta["capacity_sha256"]:
                raise ValueError("Capacity results changed after solve")
            cap = checked_csv(cap_path,
                ["province", "chemical", "period", "month", "K_IND_MW",
                 "SP_CNY_per_MW_month", "capacity_revenue_CNY_month"],
                ["province", "chemical", "period", "month"])
            expected_contract_keys = {(y, m) for y in CHEM_YEARS for m in range(1, 13)}
            actual_contract_keys = set(zip(cap.period.astype(int), cap.month.astype(int)))
            if (actual_contract_keys != expected_contract_keys or
                    not cap.province.eq(province).all() or not cap.chemical.eq(chemical).all()):
                raise ValueError("Capacity contract keys do not match chemical result")
            if scenario in ("MFC", "AFC"):
                if meta["capacity_signal_sha256"] != file_hash(Path(signal_dir) / "capacity_signal_manifest.json"):
                    raise ValueError("Chemical result uses a different capacity signal vintage")
                contract = load_capacity_contract(
                    signal_dir,
                    reference_dir,
                    province,
                    chemical,
                    CHEM_YEARS,
                    expected_source_scenario=capacity_signal_source_scenario,
                    reference_mode=capacity_reference_mode,
                    contract_resolution=capacity_contract_resolution,
                )
                k_by_month = cap.set_index(["period", "month"]).K_IND_MW.to_dict()
                # Delivery is enforced inside the optimization model. Do not
                # reject exported barrier solutions here for small numerical
                # residuals introduced by the configured solver tolerances.
                for y, month in expected_contract_keys:
                    if (capacity_contract_resolution == "monthly" and
                            contract["capacity_price"][y, month] == 0 and
                            abs(k_by_month[y, month]) > 0.011):
                        raise ValueError("Monthly K must be zero without a capacity price")
                if capacity_contract_resolution == "annual":
                    spread = cap.groupby("period").K_IND_MW.agg(lambda values: values.max() - values.min())
                    if (spread > 1e-7).any():
                        raise ValueError("AFC annual K must be identical in all twelve monthly rows")
                    annual_path = Path(actual_dir) / province / f"{chemical}_capacity_annual.csv"
                    if (not meta.get("capacity_annual_sha256") or
                            file_hash(annual_path) != meta["capacity_annual_sha256"]):
                        raise ValueError("AFC annual capacity results changed after solve")
                    annual_chem = checked_csv(
                        annual_path,
                        ["province", "chemical", "period", "K_IND_ANNUAL_MW",
                         "SP_CNY_per_MW_year", "capacity_revenue_CNY_year"],
                        ["province", "chemical", "period"],
                    )
                    if (set(annual_chem.period.astype(int)) != set(CHEM_YEARS) or
                            not annual_chem.province.eq(province).all() or
                            not annual_chem.chemical.eq(chemical).all()):
                        raise ValueError("AFC annual capacity contract keys do not match chemical result")
                    annual_monthly_k = cap.groupby("period").K_IND_MW.first()
                    for row in annual_chem.itertuples():
                        year = int(row.period)
                        if (not np.isclose(row.K_IND_ANNUAL_MW, annual_monthly_k.loc[year]) or
                                not np.isclose(row.SP_CNY_per_MW_year,
                                               contract["annual_capacity_price"][year]) or
                                not np.isclose(row.capacity_revenue_CNY_year,
                                               row.K_IND_ANNUAL_MW * row.SP_CNY_per_MW_year,
                                               rtol=1e-9, atol=1e-5)):
                            raise ValueError("AFC annual capacity contract is internally inconsistent")
            contracts.append(cap)
        combined["hour"] = ((combined.hour - 1) // 4) * 4 + 1
        blocks = combined.groupby(["year", "hour"], as_index=False)[["actual", "reference"]].mean()
        blocks["province"] = province
        profiles.append(blocks.rename(columns={"year": "period"}))
    if (len(fingerprints) != 1 or len(templates) != 1 or
            len(energy_metadata_hashes) != 1 or None in energy_metadata_hashes):
        raise ValueError("Mixed chemical configurations, workbooks, or energy-price provenance in aggregation")
    profiles = pd.concat(profiles, ignore_index=True)
    joined = mapping.merge(profiles, on=["province", "period", "hour"], how="left", validate="many_to_one")
    required = joined.province.isin(provinces) & joined.period.isin(CHEM_YEARS)
    if joined.loc[required, ["actual", "reference"]].isna().any().any():
        raise ValueError("Missing expected chemical exchanges")
    joined[["actual", "reference"]] = joined[["actual", "reference"]].fillna(0.0)
    exchange = joined[["load_zone", "TIMEPOINT"]].copy()
    exchange["chemical_net_actual_mw"] = joined.actual * joined.allocation_share
    exchange["chemical_net_reference_mw"] = joined.reference * joined.allocation_share
    cap = pd.concat(contracts, ignore_index=True)
    numeric_contract_columns = ["K_IND_MW", "SP_CNY_per_MW_month", "capacity_revenue_CNY_month"]
    if (not np.isfinite(cap[numeric_contract_columns]).all().all() or
            (cap.K_IND_MW < -0.01).any() or (cap.SP_CNY_per_MW_month < 0).any()):
        raise ValueError("Invalid capacity contract values")
    cap["K_IND_MW"] = cap.K_IND_MW.clip(lower=0)
    # Recompute settlement from the clipped nonnegative capacity instead of
    # rejecting harmless barrier-solution residuals in the exported sidecar.
    cap["capacity_revenue_CNY_month"] = cap.K_IND_MW * cap.SP_CNY_per_MW_month
    if scenario == "EEO" and ((cap.K_IND_MW.abs() > 0.01).any() or
                           (cap.SP_CNY_per_MW_month != 0).any()):
        raise ValueError("EEO cannot supply capacity")
    if cap.groupby(["province", "period", "month"]).SP_CNY_per_MW_month.nunique().gt(1).any():
        raise ValueError("Chemicals must use the same provincial monthly capacity price")
    monthly = cap.groupby(["province", "period", "month"], as_index=False).agg(
        K_IND_MW=("K_IND_MW", "sum"),
        SP_CNY_per_MW_month=("SP_CNY_per_MW_month", "first"))
    monthly["capacity_payment_CNY_month"] = (
        monthly.K_IND_MW * monthly.SP_CNY_per_MW_month
    )
    annual = monthly.groupby(["province", "period"], as_index=False).agg(
        capacity_payment_CNY_year=("capacity_payment_CNY_month", "sum"),
        SP_CNY_per_MW_year=("SP_CNY_per_MW_month", "sum"),
        K_IND_MW_min=("K_IND_MW", "min"),
        K_IND_MW_max=("K_IND_MW", "max"),
        K_IND_MW_mean=("K_IND_MW", "mean"),
    )
    availability = joined[["load_zone", "TIMEPOINT", "province", "period", "month",
                           "allocation_share"]].merge(
        monthly, on=["province", "period", "month"], how="left", validate="many_to_one")
    availability[["K_IND_MW", "SP_CNY_per_MW_month", "capacity_payment_CNY_month"]] = availability[
        ["K_IND_MW", "SP_CNY_per_MW_month", "capacity_payment_CNY_month"]].fillna(0.0)
    availability["alpha"] = 0
    if scenario in ("MFC", "AFC"):
        signal_dir = Path(signal_dir)
        frozen = checked_csv(signal_dir / "reference_grid_exchange.csv",
            ["load_zone", "TIMEPOINT", "chemical_net_reference_mw"], ["load_zone", "TIMEPOINT"])
        compare = exchange.merge(frozen, on=["load_zone", "TIMEPOINT"], suffixes=("", "_frozen"), validate="one_to_one")
        if len(compare) != len(exchange) or not np.allclose(compare.chemical_net_reference_mw,
                compare.chemical_net_reference_mw_frozen, atol=1e-7, rtol=1e-9):
            raise ValueError(f"{scenario} reference does not match the load used to price EEO")
        allocation = pd.read_csv(signal_dir / "capacity_allocation.csv")
        availability = availability.drop(columns="alpha").merge(
            allocation[["load_zone", "TIMEPOINT", "allocation_share", "alpha"]],
            on=["load_zone", "TIMEPOINT"], suffixes=("", "_signal"), validate="one_to_one")
        if len(availability) != len(exchange) or not np.allclose(availability.allocation_share, availability.allocation_share_signal):
            raise ValueError(f"Capacity allocation differs from {capacity_signal_source_scenario}")
        availability = availability.drop(columns="allocation_share_signal")
        prices = checked_csv(signal_dir / "monthly_capacity_price.csv",
            ["province", "period", "month", "SP_CNY_per_MW_month"],
            ["province", "period", "month"])
        check = monthly.merge(
            prices, on=["province", "period", "month"], suffixes=("", "_signal"),
            validate="one_to_one",
        )
        if (len(check) != len(monthly) or not np.allclose(
                check.SP_CNY_per_MW_month, check.SP_CNY_per_MW_month_signal)):
            raise ValueError(
                f"Monthly capacity settlement price differs from {capacity_signal_source_scenario}"
            )
    availability["credited_capacity_mw"] = availability.K_IND_MW * availability.allocation_share * availability.alpha
    target = exchange_inputs(results_dir, scenario)
    if (target / "exchange_manifest.json").exists() and read_json(target / "exchange_manifest.json")["scenario"] != scenario:
        raise ValueError("Exchange directory already belongs to another scenario")
    # Only these exchange products are updated; no directory deletion or base-load copying.
    write_csv(target / "chemical_grid_exchange.csv", exchange)
    write_csv(target / "industrial_reliable_capacity_monthly.csv", monthly)
    write_csv(target / "industrial_reliable_capacity.csv", annual)
    write_csv(target / "industrial_capacity_availability.csv", availability)
    accounting_mode = {
        "EEO": "none",
        "MFC": "full_export_plus_reduction_from_EEO",
        "AFC": "full_export_plus_reduction_from_EEO",
    }[scenario]
    write_json(target / "exchange_manifest.json", dict(scenario=scenario, provinces=list(provinces), chemicals=list(chemicals),
        capacity_accounting_mode=accounting_mode,
        capacity_reference_mode=capacity_reference_mode,
        capacity_signal_source_scenario=capacity_signal_source_scenario,
        capacity_contract_resolution=f"{capacity_contract_resolution}_4h_average",
        base_load_sha256=file_hash(Path(power_inputs) / "loads.csv"),
        energy_price_metadata_sha256=next(iter(energy_metadata_hashes)),
        template_sha256=next(iter(templates)),
        config_fingerprint=next(iter(fingerprints)),
        files={name: file_hash(target / name) for name in ("chemical_grid_exchange.csv",
               "industrial_reliable_capacity_monthly.csv", "industrial_reliable_capacity.csv",
               "industrial_capacity_availability.csv")}))
    return target


def validate_power_exchange(power_inputs, results_dir, scenario):
    """Fail before Julia starts if the selected scenario's exchange is incomplete/stale."""
    scenario = str(scenario).upper()
    if scenario not in POWER_SCENARIOS:
        raise ValueError(f"Unknown Power exchange scenario: {scenario}")
    if scenario == "POWER_ONLY":
        return
    folder = exchange_inputs(results_dir, scenario)
    manifest = read_json(folder / "exchange_manifest.json")
    if manifest["scenario"] != scenario or manifest["base_load_sha256"] != file_hash(Path(power_inputs) / "loads.csv"):
        raise ValueError("Exchange scenario or base-load provenance mismatch")
    if not manifest.get("energy_price_metadata_sha256"):
        raise ValueError("Exchange manifest lacks frozen energy-price provenance")
    for name, digest in manifest["files"].items():
        if file_hash(folder / name) != digest:
            raise ValueError(f"Exchange file changed: {name}")
    mapping = load_zone_map(power_inputs)
    exchange = checked_csv(folder / "chemical_grid_exchange.csv",
        ["load_zone", "TIMEPOINT", "chemical_net_actual_mw", "chemical_net_reference_mw"], ["load_zone", "TIMEPOINT"])
    if set(map(tuple, exchange[["load_zone", "TIMEPOINT"]].to_numpy())) != set(map(tuple, mapping[["load_zone", "TIMEPOINT"]].to_numpy())):
        raise ValueError("Exchange keys do not match base loads")
    availability = checked_csv(folder / "industrial_capacity_availability.csv",
        ["load_zone", "TIMEPOINT", "period", "month", "K_IND_MW", "allocation_share",
         "alpha", "credited_capacity_mw"], ["load_zone", "TIMEPOINT"])
    if len(availability) != len(exchange) or not availability.alpha.isin([0, 1]).all():
        raise ValueError("Invalid capacity availability")
    if set(map(tuple, availability[["load_zone", "TIMEPOINT"]].to_numpy())) != set(map(tuple, mapping[["load_zone", "TIMEPOINT"]].to_numpy())):
        raise ValueError("Capacity availability keys do not match base loads")
    if not availability.allocation_share.between(0, 1).all() or (availability.K_IND_MW < 0).any():
        raise ValueError("Negative capacity or invalid allocation share")
    expected = availability.K_IND_MW * availability.allocation_share * availability.alpha
    if not np.allclose(expected, availability.credited_capacity_mw, atol=1e-7, rtol=1e-9):
        raise ValueError("Incorrect credited capacity")
    if not np.isfinite(exchange[["chemical_net_actual_mw", "chemical_net_reference_mw"]]).all().all():
        raise ValueError("Non-finite chemical exchange")
    if scenario == "EEO" and (not np.allclose(exchange.chemical_net_actual_mw, exchange.chemical_net_reference_mw)
                           or not np.allclose(availability.credited_capacity_mw, 0)):
        raise ValueError("EEO must use actual=reference and zero capacity")
    if scenario in {"MFC", "AFC"}:
        if manifest.get("capacity_accounting_mode") != "full_export_plus_reduction_from_EEO":
            raise ValueError(f"{scenario} exchange must use full-export-plus-EEO-reduction accounting")
        if (manifest.get("capacity_reference_mode") != "positive_import_from_EEO" or
                manifest.get("capacity_signal_source_scenario") != "EEO"):
            raise ValueError(f"{scenario} exchange must use an EEO import baseline and EEO power signals")
        expected_resolution = "annual_4h_average" if scenario == "AFC" else "monthly_4h_average"
        if manifest.get("capacity_contract_resolution", "monthly_4h_average") != expected_resolution:
            raise ValueError(f"{scenario} exchange uses the wrong capacity-contract resolution")
    monthly = checked_csv(folder / "industrial_reliable_capacity_monthly.csv",
        ["province", "period", "month", "K_IND_MW", "SP_CNY_per_MW_month",
         "capacity_payment_CNY_month"], ["province", "period", "month"])
    if not np.allclose(
            monthly.capacity_payment_CNY_month,
            monthly.K_IND_MW * monthly.SP_CNY_per_MW_month,
            atol=1e-5, rtol=1e-9):
        raise ValueError("Monthly capacity payment mismatch")
    annual = checked_csv(folder / "industrial_reliable_capacity.csv",
        ["province", "period", "capacity_payment_CNY_year", "SP_CNY_per_MW_year",
         "K_IND_MW_min", "K_IND_MW_max", "K_IND_MW_mean"], ["province", "period"])
    annual_check = monthly.groupby(["province", "period"], as_index=False).agg(
        capacity_payment_CNY_year=("capacity_payment_CNY_month", "sum"))
    annual_check = annual_check.merge(
        annual[["province", "period", "capacity_payment_CNY_year"]],
        on=["province", "period"], suffixes=("_monthly", "_annual"), validate="one_to_one")
    if not np.allclose(
            annual_check.capacity_payment_CNY_year_monthly,
            annual_check.capacity_payment_CNY_year_annual,
            atol=1e-5, rtol=1e-9):
        raise ValueError("Annual capacity payment is not the sum of monthly payments")
    mapped = availability.merge(monthly[["province", "period", "month", "K_IND_MW"]],
                               on=["province", "period", "month"], how="left",
                               suffixes=("", "_contract"), validate="many_to_one")
    if not np.allclose(mapped.K_IND_MW, mapped.K_IND_MW_contract.fillna(0)):
        raise ValueError("Credited capacity differs from monthly contract")
    if scenario == "AFC":
        annual_spread = monthly.groupby(["province", "period"]).K_IND_MW.agg(
            lambda values: values.max() - values.min()
        )
        if (annual_spread > 1e-7).any():
            raise ValueError("AFC annual K differs across monthly compatibility rows")
