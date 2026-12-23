"""Disaggregate the Xinjiang land solution to 1 km pixels.

The reference input covers the 49 occupied blocks and their four adjacent
30-pixel strips. The original sector competition, merit order and residual
potential rules apply throughout the candidate area.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


BLOCK_SIZE = 50
DEFAULT_BUFFER_CELLS = 30
DEFAULT_PROVINCES = ["Xinjiang"]
PIXEL_COLUMNS = [
    "id", "lon", "lat", "lcoe_solar", "lcoe_wind", "solar_suitable",
    "wind_suitable", "solar_pot", "wind_pot",
]
ALLOCATION_COLUMNS = [
    "id", "lon", "lat", "grid_id_50km", "host_grid_id_50km", "sector",
    "tech", "allocated_capacity_mw",
]
SUMMARY_COLUMNS = [
    "province", "grid_id_50km", "sector", "tech", "target_capacity_mw",
    "allocated_capacity_mw", "unallocated_capacity_mw", "core_pixel_count",
    "extension_pixel_count", "competition_removed_count", "eligible_pixel_count",
    "eligible_pot_sum_mw", "disabled_buffer_sides",
]
_GRID_PATTERN = re.compile(r"^R(\d+)_C(\d+)$")
_EMPTY_INDEX = np.array([], dtype=np.int64)


def _parse_grid(grid_id: str) -> Tuple[int, int]:
    match = _GRID_PATTERN.fullmatch(str(grid_id))
    if match is None:
        raise ValueError("Land grid_id must have the form R<row>_C<col>: " + str(grid_id))
    return int(match.group(1)), int(match.group(2))


def _grid_code(row: int, col: int) -> int:
    return (int(row) << 32) | int(col)


def _neighbours(row: int, col: int) -> List[Tuple[str, int, int]]:
    result = []
    if row > 1:
        result.append(("top", row - 1, col))
    result.append(("bottom", row + 1, col))
    if col > 1:
        result.append(("left", row, col - 1))
    result.append(("right", row, col + 1))
    return result


def _normalize_tech(value: str) -> Optional[str]:
    return {"wind_land": "wind", "wind": "wind", "pv": "pv", "solar": "pv"}.get(
        str(value).strip().lower())


def _read_capacities(result_dir: Path, provinces: Optional[Iterable[str]]):
    requested = list(provinces) if provinces is not None else list(DEFAULT_PROVINCES)
    ordered = [p for p in DEFAULT_PROVINCES if p in requested]
    ordered.extend(p for p in requested if p not in ordered)
    available = []
    frames = []
    required = ["province", "grid_type", "grid_id", "sector", "tech", "capacity_mw"]
    for province in ordered:
        source = result_dir / province / "grid_capacity.csv"
        if not source.is_file():
            continue
        data = pd.read_csv(source)
        missing = set(required).difference(data.columns)
        if missing:
            raise ValueError("{} is missing {}".format(source, sorted(missing)))
        available.append(province)
        data = data.loc[data.grid_type.eq("land"), required].copy()
        data["capacity_mw"] = pd.to_numeric(data.capacity_mw, errors="coerce")
        data["tech_norm"] = data.tech.map(_normalize_tech)
        data = data.loc[data.capacity_mw.gt(0) & data.tech_norm.notna()].copy()
        if not data.empty:
            frames.append(data)
    columns = required + ["tech_norm"]
    return available, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def _load_candidate_pixels(source: Path, candidate_codes: Iterable[int],
                           chunksize: int, progress: bool) -> Tuple[pd.DataFrame, int]:
    wanted = np.asarray(sorted(candidate_codes), dtype=np.int64)
    frames = []
    scanned = 0
    retained = 0
    for chunk in pd.read_csv(source, usecols=PIXEL_COLUMNS, chunksize=chunksize):
        coords = chunk.id.astype(str).str.extract(r"^r(\d+)_c(\d+)$")
        if coords.isna().any().any():
            bad = chunk.loc[coords.isna().any(axis=1), "id"].iloc[0]
            raise ValueError("Pixel id must have the form r<row>_c<col>: " + str(bad))
        rows = coords[0].to_numpy(dtype=np.int32)
        cols = coords[1].to_numpy(dtype=np.int32)
        grid_rows = ((rows - 1) // BLOCK_SIZE + 1).astype(np.int64)
        grid_cols = ((cols - 1) // BLOCK_SIZE + 1).astype(np.int64)
        codes = (grid_rows << 32) | grid_cols
        chosen = np.isin(codes, wanted)
        if chosen.any():
            selected = chunk.loc[chosen].copy()
            selected["row"] = rows[chosen]
            selected["col"] = cols[chosen]
            selected["grid_code"] = codes[chosen]
            for name in PIXEL_COLUMNS[1:]:
                selected[name] = pd.to_numeric(selected[name], errors="coerce")
            retained += len(selected)
            frames.append(selected)
        scanned += len(chunk)
        if progress and scanned % (chunksize * 4) == 0:
            print("[1km] Scanned {:,} pixels; retained {:,}.".format(scanned, retained), flush=True)
    columns = PIXEL_COLUMNS + ["row", "col", "grid_code"]
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    if not result.empty and result.id.duplicated().any():
        raise ValueError("Candidate 1 km pixel ids are not unique in " + str(source))
    return result, scanned


def _core_and_extension(grid_id: str, occupied: set, grid_to_pixels: Dict,
                        row_values: np.ndarray, col_values: np.ndarray,
                        buffer_cells: int):
    row, col = _parse_grid(grid_id)
    core = grid_to_pixels.get(_grid_code(row, col), _EMPTY_INDEX)
    row_min, row_max = (row - 1) * BLOCK_SIZE + 1, row * BLOCK_SIZE
    col_min, col_max = (col - 1) * BLOCK_SIZE + 1, col * BLOCK_SIZE
    extension = []
    disabled = []
    for side, nr, nc in _neighbours(row, col):
        code = _grid_code(nr, nc)
        if code in occupied:
            disabled.append(side)
            continue
        indices = grid_to_pixels.get(code, _EMPTY_INDEX)
        if not len(indices) or buffer_cells == 0:
            continue
        rr, cc = row_values[indices], col_values[indices]
        if side == "top":
            mask = ((rr >= row_min - buffer_cells) & (rr < row_min)
                    & (cc >= col_min) & (cc <= col_max))
        elif side == "bottom":
            mask = ((rr > row_max) & (rr <= row_max + buffer_cells)
                    & (cc >= col_min) & (cc <= col_max))
        elif side == "left":
            mask = ((rr >= row_min) & (rr <= row_max)
                    & (cc >= col_min - buffer_cells) & (cc < col_min))
        else:
            mask = ((rr >= row_min) & (rr <= row_max)
                    & (cc > col_max) & (cc <= col_max + buffer_cells))
        extension.append(indices[mask])
    ext = np.unique(np.concatenate(extension)) if extension else _EMPTY_INDEX
    return core, ext, disabled


def _greedy_amounts(available: np.ndarray, target: float) -> np.ndarray:
    """Original ordered greedy fill, expressed as a vector operation."""
    if not len(available):
        return np.array([], dtype=float)
    previous = np.r_[0.0, np.cumsum(available)[:-1]]
    remaining = np.maximum(0.0, target - previous)
    amounts = np.minimum(available, remaining)
    amounts[amounts <= 1e-12] = 0.0
    return amounts


def downscale_results(result_dir, all_data_csv, provinces=None,
                      buffer_cells=DEFAULT_BUFFER_CELLS, chunksize=250000,
                      progress=True) -> pd.DataFrame:
    """Allocate the Xinjiang targets, preserving the allocation order of the 2060 MFC reference layout."""
    result_dir = Path(result_dir)
    all_data_csv = Path(all_data_csv)
    buffer_cells = int(buffer_cells)
    if buffer_cells < 0:
        raise ValueError("buffer_cells must be nonnegative")
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")
    available_provinces, capacity = _read_capacities(result_dir, provinces)
    if not available_provinces:
        raise FileNotFoundError("No province grid_capacity.csv files in " + str(result_dir))

    occupied = {_grid_code(*_parse_grid(g)) for g in capacity.grid_id.unique()}
    candidate_codes = set(occupied)
    if buffer_cells > 0:
        for grid_id in capacity.grid_id.unique():
            for _, nr, nc in _neighbours(*_parse_grid(grid_id)):
                candidate_codes.add(_grid_code(nr, nc))
    if candidate_codes:
        pixels, scanned = _load_candidate_pixels(all_data_csv, candidate_codes, chunksize, progress)
    else:
        pixels = pd.DataFrame(columns=PIXEL_COLUMNS + ["row", "col", "grid_code"])
        scanned = 0
    if progress:
        print("[1km] Candidate pixels retained: {:,}.".format(len(pixels)), flush=True)

    grid_to_pixels = pixels.groupby("grid_code", sort=False).indices
    rows = pixels.row.to_numpy(dtype=np.int32)
    cols = pixels.col.to_numpy(dtype=np.int32)
    ids = pixels.id.to_numpy(dtype=str)
    residual = {
        "wind": np.maximum(0.0, pixels.wind_pot.fillna(0).to_numpy(dtype=float)),
        "pv": np.maximum(0.0, pixels.solar_pot.fillna(0).to_numpy(dtype=float)),
    }
    lcoe = {"wind": pixels.lcoe_wind.to_numpy(dtype=float),
            "pv": pixels.lcoe_solar.to_numpy(dtype=float)}
    suitable = {"wind": pixels.wind_suitable.to_numpy(dtype=float),
                "pv": pixels.solar_suitable.to_numpy(dtype=float)}
    core_map, extension_map, disabled_map = {}, {}, {}
    sector_extension = {"power": np.zeros(len(pixels), dtype=bool),
                        "chem": np.zeros(len(pixels), dtype=bool)}
    sources = capacity[["province", "grid_id", "sector"]].drop_duplicates()
    for province, grid_id, sector in sources.itertuples(index=False, name=None):
        key = (str(province), str(grid_id), str(sector))
        core, ext, disabled = _core_and_extension(
            str(grid_id), occupied, grid_to_pixels, rows, cols, buffer_cells)
        core_map[key], extension_map[key], disabled_map[key] = core, ext, disabled
        if sector in sector_extension:
            sector_extension[sector][ext] = True
    competition = sector_extension["power"] & sector_extension["chem"]
    removed_map = {}
    for key, ext in extension_map.items():
        removed_map[key] = int(competition[ext].sum())
        extension_map[key] = ext[~competition[ext]]

    all_summaries = []
    for province in available_provinces:
        cap = capacity.loc[capacity.province.eq(province)].sort_values(
            ["grid_id", "sector", "tech_norm"])
        allocation_frames = []
        summary_rows = []
        for item in cap.itertuples(index=False):
            grid_id, sector, tech = str(item.grid_id), str(item.sector), str(item.tech_norm)
            target = float(item.capacity_mw)
            key = (province, grid_id, sector)
            core = core_map.get(key, _EMPTY_INDEX)
            extension = extension_map.get(key, _EMPTY_INDEX)
            candidates = np.unique(np.r_[core, extension]) if len(extension) else core
            valid = ((suitable[tech][candidates] == 0)
                     & np.isfinite(lcoe[tech][candidates])
                     & (residual[tech][candidates] > 1e-12))
            eligible = candidates[valid]
            if len(eligible):
                eligible = eligible[np.lexsort((ids[eligible], lcoe[tech][eligible]))]
            available = residual[tech][eligible]
            potential = float(available.sum())
            amounts = _greedy_amounts(available, target)
            positive = amounts > 1e-12
            used, used_amounts = eligible[positive], amounts[positive]
            if len(used):
                residual[tech][used] = np.maximum(0.0, residual[tech][used] - used_amounts)
                selected = pixels.iloc[used][["id", "lon", "lat"]].copy()
                selected["grid_id_50km"] = grid_id
                selected["host_grid_id_50km"] = [
                    "R{}_C{}".format((int(r) - 1) // BLOCK_SIZE + 1,
                                     (int(c) - 1) // BLOCK_SIZE + 1)
                    for r, c in zip(rows[used], cols[used])]
                selected["sector"] = sector
                selected["tech"] = tech
                selected["allocated_capacity_mw"] = used_amounts
                allocation_frames.append(selected[ALLOCATION_COLUMNS])
            allocated = float(used_amounts.sum())
            summary_rows.append({
                "province": province, "grid_id_50km": grid_id, "sector": sector,
                "tech": tech, "target_capacity_mw": target,
                "allocated_capacity_mw": allocated,
                "unallocated_capacity_mw": max(0.0, target - allocated),
                "core_pixel_count": len(core), "extension_pixel_count": len(extension),
                "competition_removed_count": removed_map.get(key, 0),
                "eligible_pixel_count": len(eligible), "eligible_pot_sum_mw": potential,
                "disabled_buffer_sides": "|".join(disabled_map.get(key, [])),
            })
        allocated_frame = (pd.concat(allocation_frames, ignore_index=True) if allocation_frames
                           else pd.DataFrame(columns=ALLOCATION_COLUMNS))
        if not allocated_frame.empty:
            allocated_frame = allocated_frame.groupby(ALLOCATION_COLUMNS[:-1], as_index=False)[
                "allocated_capacity_mw"].sum().sort_values(["grid_id_50km", "sector", "tech", "id"])
        summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
        if not summary.empty:
            summary = summary.sort_values(["grid_id_50km", "sector", "tech"])
        folder = result_dir / province
        allocated_frame.to_csv(folder / "grid_capacity_1km_allocated.csv", index=False, encoding="utf-8-sig")
        summary.to_csv(folder / "grid_capacity_1km_allocation_summary.csv", index=False, encoding="utf-8-sig")
        all_summaries.append(summary)
        if progress:
            print("[1km] {}: allocated {:,.3f} MW; unallocated {:,.3f} MW.".format(
                province, summary.allocated_capacity_mw.sum(), summary.unallocated_capacity_mw.sum()), flush=True)

    return pd.concat(all_summaries, ignore_index=True)
