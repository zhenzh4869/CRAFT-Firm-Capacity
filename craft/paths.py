"""Shared paths and public scenario identifiers for the CRAFT workflows."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POWER_INPUTS = ROOT / "data" / "power"
CHEMICAL_INPUTS = ROOT / "data" / "chemical"
GRID_INPUTS = ROOT / "data" / "grid"
RESULTS_DIR = ROOT / "results"

CHEMICAL_SCENARIOS = ("EEO", "MFC", "AFC")
POWER_SCENARIOS = ("POWER_ONLY", *CHEMICAL_SCENARIOS)


def add_workflow_arguments(parser, *, default, chemical=False):
    """Use the same scenario names and path options at every entry point."""
    parser.add_argument("--scenario", type=str.upper, default=default,
                        choices=CHEMICAL_SCENARIOS if chemical else POWER_SCENARIOS,
                        help="Model scenario (default: %(default)s).")
    parser.add_argument("--power-inputs", type=Path, default=POWER_INPUTS,
                        help="Directory of national power CSV files (default: data/power).")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="Shared output directory for this experiment (default: results).")


def power_results(root, scenario):
    return Path(root) / "power" / scenario


def chemical_results(root, scenario):
    return Path(root) / "chemical" / scenario


def exchange_inputs(root, scenario):
    return Path(root) / "exchange" / scenario
