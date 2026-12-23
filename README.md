# CRAFT | Industrial firm capacity

This repository contains the national power-system model for China and two Xinjiang examples. The first example optimises chemical production, energy use and electricity exchange over 8,760 hours per model year. The second locates renewable generation and grid connections, then allocates capacity to 1 km cells.

## Repository layout

| Model | Entry point | Source | Inputs |
| --- | --- | --- | --- |
| National power planning and dispatch | [run_power.py](run_power.py) | [Julia model](craft/power_model.jl), [memory helpers](craft/power_memory.jl) | [data/power](data/power/) |
| CRAFT-hourly | [run_chemical.py](run_chemical.py) | [Chemical model](craft/chemical_model.py) | [data/chemical](data/chemical/) |
| CRAFT-grid | [run_grid.py](run_grid.py) | [Siting](craft/grid_siting.py), [1 km allocation](craft/grid_downscaling.py) | [data/grid](data/grid/) |

[Electricity pricing](calculate_electricity_prices.py) uses the power balance. [Capacity pricing](calculate_capacity_prices.py) uses the planning reserve constraints. [Capacity exchange](craft/capacity_exchange.py) passes net electricity purchases and firm capacity from the chemical model to the power model. The entry points share [scenario names and paths](craft/paths.py).

The Xinjiang examples include their own prices and resource inputs. They can run independently of the national power model. The national model requires [two additional time series](#national-power-inputs). Reproducing the full national study also requires chemical data for the other provinces. Production requirements are already in the hourly workbook.

## Quick start

Run the commands from the repository root in a clean Python environment. Python 3.10 or 3.11 is recommended. These input checks and the reference allocation need neither Julia nor a solver licence.

```sh
python -m pip install "numpy>=1.24,<2" "pandas>=2.1,<3" "openpyxl>=3.1,<4"
python run_chemical.py --steps check-inputs
python run_grid.py --check-inputs
python run_grid.py --steps downscale
```

The chemical check reads 35,040 hourly electricity prices over four model years. The grid check reports 621 candidate blocks and 309,125 candidate pixels. The reference allocation writes 61,369 records to `results/grid/reference_1km/Xinjiang/grid_capacity_1km_allocated.csv`.

For chemical and siting optimisation, install `gurobipy` as specified in [requirements.txt](requirements.txt) and configure a Gurobi licence that supports models of this size. Keep licence files and credentials outside the repository.

## Scenarios

| `--scenario` | Meaning | Role |
| --- | --- | --- |
| `POWER_ONLY` | Power system alone | Supplies electricity prices and the monthly interprovincial transmission baseline |
| `EEO` | Electricity Exchange Only | Allows bidirectional electricity exchange without a firm capacity delivery requirement |
| `MFC` | Monthly Firm Capacity | Sets the firm capacity level independently for each month |
| `AFC` | Annual Firm Capacity | Sets one firm capacity level for the year |

## Xinjiang hourly model

The model covers 2030, 2040, 2050 and 2060. The chemical scenarios share a technical configuration. Run EEO first. MFC and AFC both use EEO as the reference and can then run in either order.

```sh
python run_chemical.py --scenario EEO
python run_chemical.py --scenario MFC
python run_chemical.py --scenario AFC
```

For a single product, append the same option to each command, for example `--chemicals AMM`. The available product groups are ammonia (`AMM`), methanol (`METH`) and refinery hydrogen (`H2`). Results go to `results/chemical/<scenario>/Xinjiang/`. Files ending in `_assets.csv`, `_grid_exchange.csv` and `_capacity.csv` report installed capacity, hourly net imports and monthly firm capacity, respectively. Positive net imports denote purchases.

- The [hourly workbook](data/chemical/xinjiang_hourly.xlsx) contains Xinjiang records and shared technology parameters. The model interpolates the four-hour electricity prices in `PRICE_E` to hourly values. The [price metadata](data/chemical/electricity_price_metadata.json) record the units and conversion.
- The [capacity signals](data/chemical/capacity_signals/) contain Xinjiang prices and scarcity periods from the study's EEO power run. Four-hour activation flags were expanded from the EEO intervals and verified against the MFC and AFC inputs. Annual prices equal the sum of monthly prices.
- MFC and AFC measure delivery over each designated four-hour period. Eligible support equals the positive part of EEO average net imports minus actual average net imports. This credits both load reductions and net exports.

## Xinjiang siting and 1 km allocation

The [2060 MFC inputs](data/grid/) include a joint siting workbook, monthly capacity levels, electricity exchange data and a reference land allocation. These fixed inputs are independent of the hourly example.

```sh
python run_grid.py --steps solve
```

Siting results go to `results/grid/MFC_2060/Xinjiang/`. The output `GRID_DISTANCE.csv` gives the connection-capacity-weighted mean distance between chemical and power load centres. The hourly example retains its original input distance of 220.50 km. The 2060 reference layout gives 233.58 km under this weighting. To test a new distance, update the `GRID_DISTANCE` sheet in a copy of the hourly workbook. Use `--input-template` to select that copy for EEO and both capacity scenarios.

The compressed pixel file covers the 49 occupied reference blocks and neighbouring cells used by the allocation algorithm. Use `--steps downscale` for the supplied reference layout. Use `--steps solve downscale` when the new layout occupies the same blocks. Other layouts may require additional pixel data.

## National power inputs

The national model uses six four-hour periods per day over 365 days. The [power input directory](data/power/) contains 28 of the 30 CSV files listed in the [input manifest](data/power/required_inputs.txt). Due to size constraints, two time series are omitted from this release.

| File | Contents |
| --- | --- |
| `variable_capacity_factors.csv` | Wind and solar capacity factors for each generating project and four-hour period |
| `hydro_timeseries.csv` | Daily average and minimum water inflows per MW of conventional hydropower capacity |

**Data access.** Both files are available from the corresponding author upon request. Place them in `data/power/` under the exact filenames above. Run this check before starting the national model.

```sh
python run_power.py --scenario POWER_ONLY --preflight-only
```

To use an external directory containing all 30 CSV files, pass `--power-inputs PATH` to each power, pricing and chemical command in the coupled workflow.

## Coupled workflow

After restoring the national inputs, install the Python packages with `python -m pip install -r requirements.txt`. The national model also requires Julia, JuMP, Gurobi and PyJulia. Set `JULIA_PROJECT` to the absolute repository path, run `julia --project=. -e "using Pkg; Pkg.instantiate()"` and configure PyCall for the active Python environment with `python -c "import julia; julia.install()"`. Julia must be on the executable search path.

Use a fresh working copy or a separate results directory to keep these outputs separate from standalone runs. The national grid retains all power zones. This release models chemical exchange in Xinjiang only.

### 1. Establish the power-only baseline

Solve the power model, copy the chemical workbook into the results directory and write the electricity prices to that copy. The original workbook remains unchanged.

```sh
python run_power.py --scenario POWER_ONLY
python -c "from shutil import copyfile; copyfile('data/chemical/xinjiang_hourly.xlsx', 'results/xinjiang_hourly.xlsx')"
python calculate_electricity_prices.py --scenario POWER_ONLY --write-price-e --template results/xinjiang_hourly.xlsx
```

### 2. Determine the EEO reference

Solve the chemical model with the new electricity prices, prepare Xinjiang net imports for the power model and calculate EEO capacity signals.

```sh
python run_chemical.py --scenario EEO --steps solve prepare-inputs --input-template results/xinjiang_hourly.xlsx --energy-price-metadata results/power/POWER_ONLY/electricity_price_metadata.json
python run_power.py --scenario EEO
python calculate_capacity_prices.py --scenario EEO
```

### 3. Evaluate monthly and annual delivery

Use the new EEO signals for both scenarios. They include the full power-zone reference exchange required by `prepare-inputs`. The bundled standalone signals contain only Xinjiang data.

```sh
python run_chemical.py --scenario MFC --steps solve prepare-inputs --input-template results/xinjiang_hourly.xlsx --energy-price-metadata results/power/POWER_ONLY/electricity_price_metadata.json --capacity-signal-dir results/power/EEO/capacity_signals
python run_power.py --scenario MFC
python run_chemical.py --scenario AFC --steps solve prepare-inputs --input-template results/xinjiang_hourly.xlsx --energy-price-metadata results/power/POWER_ONLY/electricity_price_metadata.json --capacity-signal-dir results/power/EEO/capacity_signals
python run_power.py --scenario AFC
```

Power outputs go to `results/power/<scenario>/` and the chemical inputs to the power model go to `results/exchange/<scenario>/`. For another experiment, use `--results-dir PATH` consistently across the coupled commands and change the explicit `results/` paths above to match. The standalone grid workflow accepts `--output-dir PATH`.
