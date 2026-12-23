# ===========================================================
#                 CHEER/Power Source Code
# ===========================================================
# This script contains the source code for the CHEER/Power 
# project, which focuses on modeling power system transition 
# pathways of China's provinces.
#
# Author: Kangxin An
# Date: 2025.01.11
# Version: 1.0
# ===========================================================

using JuMP, Gurobi, CSV, DataFrames, Serialization
include(joinpath(@__DIR__, "power_memory.jl"))

# Capacity accreditation helpers are kept scalar/affine so the planning
# reserve formulation remains linear.
function hydro_4h_capacity_factor(avg_flow_per_mw, min_flow_per_mw,
        blocks_in_timeseries, generator_availability)
    blocks_in_timeseries >= 1 || error("Hydro timeseries must contain at least one timepoint")
    # One Power timepoint represents a four-hour capacity event. Water needed
    # for minimum generation in the other blocks cannot be reused in the event.
    event_energy_per_mw = (
        avg_flow_per_mw * blocks_in_timeseries
        - min_flow_per_mw * (blocks_in_timeseries - 1)
    )
    return min(generator_availability, max(0.0, event_energy_per_mw))
end

function accredited_capacity_after_ccs(availability_factor,
        non_ccs_capacity, ccs_capacity, ccs_energy_load)
    return availability_factor * (
        non_ccs_capacity + (1 - ccs_energy_load) * ccs_capacity
    )
end

# Read large CSV inputs once, then reuse a Julia-native cache on later runs.
# Set CRAFT_DISABLE_INPUT_CACHE=1 to force CSV parsing (for diagnostics only).
function read_input_table(path::AbstractString)
    isfile(path) || error("Input file does not exist: $(path)")
    cache_enabled = get(ENV, "CRAFT_DISABLE_INPUT_CACHE", "0") != "1"
    cache_path = path * ".julia$(VERSION.major).$(VERSION.minor).cache"
    source_stat = stat(path)
    signature = (size=source_stat.size, mtime=source_stat.mtime)

    if cache_enabled && isfile(cache_path)
        try
            cached = open(deserialize, cache_path)
            if cached.signature == signature
                println("Input cache hit: ", basename(path))
                return cached.table
            end
        catch err
            println("Warning: ignoring invalid input cache $(cache_path): $(sprint(showerror, err))")
        end
    end

    table = CSV.read(path, DataFrames.DataFrame, header=1)
    if cache_enabled
        temp_path = cache_path * ".$(getpid()).tmp"
        try
            open(temp_path, "w") do io
                serialize(io, (signature=signature, table=table))
            end
            mv(temp_path, cache_path; force=true)
        catch err
            isfile(temp_path) && rm(temp_path; force=true)
            println("Warning: could not write input cache $(cache_path): $(sprint(showerror, err))")
        end
    end
    return table
end

"""Optimise power investment and dispatch for one national scenario.

The power-only run determines the monthly transmission baseline. EEO, MFC
and AFC use that baseline and the matching chemical exchange inputs.
"""
function run_model(input_dir, output_dir, exchange_dir, baseline_dir, scenario, min_capacity_factor=0)
scenario = uppercase(String(scenario))
scenario in ("POWER_ONLY", "EEO", "MFC", "AFC") ||
    error("Expected one of POWER_ONLY, EEO, MFC or AFC")
println("Power scenario: ", scenario)
run_started_at = time()
phase_started_at = Ref(run_started_at)
mkpath(output_dir)
memory_log = joinpath(output_dir, "memory_profile.csv")
CSV.write(memory_log, DataFrame(phase=String[], elapsed_s=Float64[], total_s=Float64[],
    rss_gib=Float64[], peak_rss_gib=Float64[]))
function finish_phase(label)
    GC.gc()
    now = time()
    println("TIMING | $(label): $(round(now - phase_started_at[], digits=2)) s | total: $(round(now - run_started_at, digits=2)) s")
    mem = memory_snapshot()
    println("MEMORY | ", label, " | RSS GiB=", round(mem.rss_gib, digits=3),
            " | peak RSS GiB=", round(mem.peak_rss_gib, digits=3))
    CSV.write(memory_log, DataFrame([(phase=label, elapsed_s=now-phase_started_at[],
        total_s=now-run_started_at, rss_gib=mem.rss_gib, peak_rss_gib=mem.peak_rss_gib)]);
        append=true)
    flush(stdout)
    phase_started_at[] = now
end
monthly_tx_lock_active = scenario != "POWER_ONLY"

# -------------------------------------
# declare the model
# -------------------------------------
use_direct_model = get(ENV, "CRAFT_DIRECT_MODEL", "1") != "0"
mod = use_direct_model ? direct_model(Gurobi.Optimizer()) : Model(Gurobi.Optimizer)
set_string_names_on_creation(mod, false)
println("JuMP direct model: ", use_direct_model)

# -------------------------------------
# read parameters and DataFrame
# -------------------------------------
loc_periods = joinpath(input_dir, "periods.csv")
df_periods = read_input_table(loc_periods)
loc_timeseries = joinpath(input_dir, "timeseries.csv")
df_timeseries = read_input_table(loc_timeseries)
loc_timepoints = joinpath(input_dir, "timepoints.csv")
df_timepoints = read_input_table(loc_timepoints)
loc_financials = joinpath(input_dir, "financials.csv")
df_financials = read_input_table(loc_financials)
loc_non_fuel_energy_sources = joinpath(input_dir, "non_fuel_energy_sources.csv")
df_non_fuel_energy_sources = read_input_table(loc_non_fuel_energy_sources)
loc_gen_build_predetermined = joinpath(input_dir, "gen_build_predetermined.csv")
df_gen_build_predetermined = read_input_table(loc_gen_build_predetermined)
loc_ccs_install_predetermined = joinpath(input_dir, "ccs_install_predetermined.csv")
df_ccs_install_predetermined = read_input_table(loc_ccs_install_predetermined)
loc_ccs_new_predetermined = joinpath(input_dir, "ccs_new_predetermined.csv")
df_ccs_new_predetermined = read_input_table(loc_ccs_new_predetermined)
loc_gen_build_costs = joinpath(input_dir, "gen_build_costs.csv")
df_gen_build_costs = read_input_table(loc_gen_build_costs)
loc_ccs_install_costs = joinpath(input_dir, "ccs_install_costs.csv")
df_ccs_install_costs = read_input_table(loc_ccs_install_costs)
loc_load_zones = joinpath(input_dir, "load_zones.csv")
df_load_zones = read_input_table(loc_load_zones)
# All scenarios use the same base load. Chemical exchange is read separately.
loc_loads = joinpath(input_dir, "loads.csv")
# loads.csv is streamed into a dense Float64 matrix after the axes are known.
loc_zone_coincident_peak_demand = joinpath(input_dir, "zone_coincident_peak_demand.csv")
df_zone_coincident_peak_demand = read_input_table(loc_zone_coincident_peak_demand)
loc_fuels = joinpath(input_dir, "fuels.csv")
df_fuels = read_input_table(loc_fuels)
loc_gen_info = joinpath(input_dir, "gen_info.csv")
df_gen_info = read_input_table(loc_gen_info)
loc_variable_capacity_factors = joinpath(input_dir, "variable_capacity_factors.csv")
# Capacity factors are streamed later; avoid retaining a multi-million-row DataFrame.
loc_hydro_timeseries = joinpath(input_dir, "hydro_timeseries.csv")
df_hydro_timeseries = read_input_table(loc_hydro_timeseries)
loc_regional_fuel_markets = joinpath(input_dir, "regional_fuel_markets.csv")
df_regional_fuel_markets = read_input_table(loc_regional_fuel_markets)
loc_fuel_cost = joinpath(input_dir, "fuel_cost.csv")
df_fuel_cost = read_input_table(loc_fuel_cost)
loc_fuel_supply_curves = joinpath(input_dir, "fuel_supply_curves.csv")
df_fuel_supply_curves = read_input_table(loc_fuel_supply_curves)
loc_zone_to_regional_fuel_market = joinpath(input_dir, "zone_to_regional_fuel_market.csv")
df_zone_to_regional_fuel_market = read_input_table(loc_zone_to_regional_fuel_market)
loc_planning_reserve_requirements = joinpath(input_dir, "planning_reserve_requirements.csv")
df_planning_reserve_requirements = read_input_table(loc_planning_reserve_requirements)
loc_planning_reserve_requirement_zones = joinpath(input_dir, "planning_reserve_requirement_zones.csv")
df_planning_reserve_requirement_zones = read_input_table(loc_planning_reserve_requirement_zones)
loc_transmission_lines = joinpath(input_dir, "transmission_lines.csv")
df_transmission_lines = read_input_table(loc_transmission_lines)
loc_trans_params = joinpath(input_dir, "trans_params.csv")
df_trans_params = read_input_table(loc_trans_params)
loc_carbon_policies = joinpath(input_dir, "carbon_policies.csv")
df_carbon_policies = read_input_table(loc_carbon_policies)
loc_total_capacity_limits = joinpath(input_dir, "total_capacity_limits.csv")
df_total_capacity_limits = read_input_table(loc_total_capacity_limits)
loc_capacity_plans = joinpath(input_dir, "capacity_plans.csv")
df_capacity_plans = read_input_table(loc_capacity_plans)
loc_build_tx_limits = joinpath(input_dir, "build_tx_limits.csv")
df_build_tx_limits = read_input_table(loc_build_tx_limits)
loc_gen_ccs_energy_load = joinpath(input_dir, "gen_ccs_energy_load.csv")
df_gen_ccs_energy_load = read_input_table(loc_gen_ccs_energy_load)
println("Finished to read data")
finish_phase("CSV/native-cache input loading")

# -------------------------------------
# sets, parameters and model components
# -------------------------------------
# 1. timescales
# -------------------------------------
hours_per_year = 8760

# PERIODS represented investment period, which indicates the range between period_start and period_end, period_prev is the previous period of PERIODS, start_period is the start period of modeling
PERIODS = df_periods.INVESTMENT_PERIOD
period_start = Dict(a => df_periods.period_start[i] for (i, a) in enumerate(PERIODS))
period_end = Dict(a => df_periods.period_end[i] for (i, a) in enumerate(PERIODS))
period_prev = Dict(a => df_periods.period_prev[i] for (i, a) in enumerate(PERIODS))
start_period = PERIODS[1]

length(unique(PERIODS)) == length(PERIODS) || error("periods.csv contains duplicate investment periods")
issorted(PERIODS) || error("Investment periods must be in ascending order")
for (i, p) in enumerate(PERIODS)
    period_end[p] >= period_start[p] || error("Period $(p) has an invalid year range")
    if i > 1
        prior = PERIODS[i - 1]
        period_prev[p] == prior || error("period_prev for $(p) must be $(prior)")
        period_start[p] == period_end[prior] + 1 || error("Year ranges for $(prior) and $(p) are not contiguous")
    end
end

# Each TIMESERIES represents one of the 365 consecutive days in a model year.
TIMESERIES = df_timeseries.TIMESERIES
ts_period = Dict(a => df_timeseries.ts_period[i] for (i, a) in enumerate(TIMESERIES))
ts_duration_of_tp = Dict(a => df_timeseries.ts_duration_of_tp[i] for (i, a) in enumerate(TIMESERIES))
ts_num_tps = Dict(a => df_timeseries.ts_num_tps[i] for (i, a) in enumerate(TIMESERIES))
ts_scale_to_period = Dict(a => df_timeseries.ts_scale_to_period[i] for (i, a) in enumerate(TIMESERIES))

# TIMEPOINTS are ordered operating intervals within each investment period.
TIMEPOINTS = df_timepoints.timepoint_id
TP_INDEX = Dict(t => i for (i, t) in enumerate(TIMEPOINTS))
tp_ts = Dict(a => df_timepoints.timeseries[i] for (i, a) in enumerate(TIMEPOINTS))
tp_timestamp = Dict(a => df_timepoints.timestamp[i] for (i, a) in enumerate(TIMEPOINTS))
tp_duration_hrs = Dict(a => ts_duration_of_tp[tp_ts[a]] for a in TIMEPOINTS)
tp_weight = Dict(a => tp_duration_hrs[a] * ts_scale_to_period[tp_ts[a]] for a in TIMEPOINTS)
TPS_IN_TS = Dict(ts => eltype(TIMEPOINTS)[] for ts in TIMESERIES)
for t in TIMEPOINTS
    push!(TPS_IN_TS[tp_ts[t]], t)
end
tp_period = Dict(t => ts_period[tp_ts[t]] for t in TIMEPOINTS)
TS_IN_PERIOD = Dict(p => [ts for ts in TIMESERIES if ts_period[ts] == p] for p in PERIODS)
TPS_IN_PERIOD = Dict(p => [t for t in TIMEPOINTS if tp_period[t] == p] for p in PERIODS)
MONTHS = 1:12
function timestamp_month(value)
    parts = split(String(value), "-")
    length(parts) >= 2 || error("Cannot extract month from timestamp $(value)")
    result = parse(Int, parts[2])
    result in MONTHS || error("Invalid month $(result) in timestamp $(value)")
    return result
end
tp_month = Dict(t => timestamp_month(tp_timestamp[t]) for t in TIMEPOINTS)
TPS_IN_PERIOD_MONTH = Dict((p, m) => [t for t in TPS_IN_PERIOD[p] if tp_month[t] == m]
    for p in PERIODS for m in MONTHS)
TP_POSITION_IN_TS = Dict(t => i for ts in TIMESERIES for (i, t) in enumerate(TPS_IN_TS[ts]))
TP_POSITION_IN_PERIOD = Dict(t => i for p in PERIODS for (i, t) in enumerate(TPS_IN_PERIOD[p]))
period_length_years = Dict(p => period_end[p] - period_start[p] + 1 for p in PERIODS)
period_length_hours = Dict(p => period_length_years[p] * hours_per_year for p in PERIODS)
CURRENT_AND_PRIOR_PERIODS_FOR_PERIOD = Dict(p => [p2 for p2 in PERIODS if p2 <= p] for p in PERIODS)
ts_scale_to_year = Dict(ts => ts_scale_to_period[ts] / period_length_years[ts_period[ts]] for ts in TIMESERIES)
ts_duration_hrs = Dict(ts => ts_num_tps[ts] * ts_duration_of_tp[ts] for ts in TIMESERIES)
tp_weight_in_year = Dict(t => tp_weight[t] / period_length_years[tp_period[t]] for t in TIMEPOINTS)

length(unique(TIMESERIES)) == length(TIMESERIES) || error("timeseries.csv contains duplicate TIMESERIES values")
length(unique(TIMEPOINTS)) == length(TIMEPOINTS) || error("timepoints.csv contains duplicate timepoint_id values")
all(ts_period[ts] in PERIODS for ts in TIMESERIES) || error("timeseries.csv refers to an unknown investment period")
for ts in TIMESERIES
    ts_duration_of_tp[ts] > 0 || error("Timeseries $(ts) has a non-positive timepoint duration")
    ts_scale_to_period[ts] > 0 || error("Timeseries $(ts) has a non-positive period weight")
    length(TPS_IN_TS[ts]) == ts_num_tps[ts] || error("Timeseries $(ts) contains $(length(TPS_IN_TS[ts])) timepoints, expected $(ts_num_tps[ts])")
end
for p in PERIODS
    isempty(TPS_IN_PERIOD[p]) && error("No timepoints found for investment period $(p)")
    represented_hours = sum(tp_weight[t] for t in TPS_IN_PERIOD[p])
    isapprox(represented_hours, period_length_hours[p]; rtol=1e-9, atol=1e-6) ||
        error("Timepoint weights for period $(p) represent $(represented_hours) hours, expected $(period_length_hours[p])")
end
days_in_month = Dict(m => d for (m, d) in enumerate((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)))
monthly_hours_in_year = Dict((p, m) => sum(tp_weight_in_year[t] for t in TPS_IN_PERIOD_MONTH[p, m])
    for p in PERIODS for m in MONTHS)
for p in PERIODS, m in MONTHS
    expected_hours = 24 * days_in_month[m]
    isapprox(monthly_hours_in_year[p, m], expected_hours; rtol=1e-9, atol=1e-6) ||
        error("Timepoints for period $(p), month $(m) represent $(monthly_hours_in_year[p, m]) hours, expected $(expected_hours)")
end

# Chronological constraints use the complete representative year by default.
# discrete=true is retained for any component that explicitly needs to wrap
# within an individual day.
function prevw(t, gap, discrete=false)
if discrete == true
    tps = TPS_IN_TS[tp_ts[t]]
    id_t = TP_POSITION_IN_TS[t]
else
    tps = TPS_IN_PERIOD[tp_period[t]]
    id_t = TP_POSITION_IN_PERIOD[t]
end
return tps[mod1(id_t - gap, length(tps))]
end

tp_previous = Dict(t => prevw(t, 1) for t in TIMEPOINTS)
tp_previous_commit = Dict(t => prevw(t, 1) for t in TIMEPOINTS)

# -------------------------------------
# 2. financial parameters
# -------------------------------------
base_financial_year = df_financials.base_financial_year[1]
interest_rate = df_financials.interest_rate[1]
discount_rate = df_financials.discount_rate[1]
currency_to_cny = "currency_to_cny" in names(df_financials) ? Float64(df_financials.currency_to_cny[1]) : 7.0
isfinite(currency_to_cny) && currency_to_cny > 0 || error("Invalid currency_to_cny")

function crf(ir, t)
"""capital recovery factor
"""
t > 0 || error("Capital recovery period must be positive; received $(t)")
if ir == 0
rf = 1 / t
else
rf = ir / (1 - (1 + ir) ^ (-t))
end
return rf
end

# -------------------------------------
# 3. load zones
# -------------------------------------
LOAD_ZONES = df_load_zones.LOAD_ZONE
ZONE_PERIODS = [(r, t) for r in LOAD_ZONES for t in PERIODS]
ZONE_TIMEPOINTS = [(r, t) for r in LOAD_ZONES for t in TIMEPOINTS]
zone_demand_mw = load_time_grid(loc_loads, LOAD_ZONES, TP_INDEX,
    :load_zone, :TIMEPOINT, :zone_demand_mw; lower=0.0)
chemical_net_actual = time_grid(Float64, LOAD_ZONES, TP_INDEX; initial=0.0)
chemical_net_reference = time_grid(Float64, LOAD_ZONES, TP_INDEX; initial=0.0)
industrial_capacity_credit = time_grid(Float64, LOAD_ZONES, TP_INDEX; initial=0.0)
annual_capacity_payment_cny = Dict(p => 0.0 for p in PERIODS)
monthly_capacity_payment_cny = Dict((p, m) => 0.0 for p in PERIODS for m in MONTHS)
if scenario != "POWER_ONLY"
    exchange = read_input_table(joinpath(exchange_dir, "chemical_grid_exchange.csv"))
    Set((row.load_zone, row.TIMEPOINT) for row in eachrow(exchange)) == Set(ZONE_TIMEPOINTS) || error("Chemical exchange keys do not match power timepoints")
    nrow(exchange) == length(ZONE_TIMEPOINTS) || error("Duplicate chemical exchange keys")
    for row in eachrow(exchange)
        key = (row.load_zone, row.TIMEPOINT)
        chemical_net_actual[key] = Float64(row.chemical_net_actual_mw)
        chemical_net_reference[key] = Float64(row.chemical_net_reference_mw)
        isfinite(chemical_net_actual[key]) && isfinite(chemical_net_reference[key]) || error("Non-finite chemical exchange")
        scenario == "EEO" && !isapprox(chemical_net_actual[key], chemical_net_reference[key]; atol=1e-7) && error("EEO actual/reference mismatch")
    end
    if scenario in ("MFC", "AFC")
        availability = read_input_table(joinpath(exchange_dir, "industrial_capacity_availability.csv"))
        nrow(availability) == length(ZONE_TIMEPOINTS) || error("Incomplete capacity availability")
        Set((row.load_zone, row.TIMEPOINT) for row in eachrow(availability)) == Set(ZONE_TIMEPOINTS) || error("Invalid capacity availability keys")
        for row in eachrow(availability)
            row.alpha in (0, 1) || error("Capacity event flag must be binary")
            0 <= row.allocation_share <= 1 || error("Invalid capacity allocation share")
            expected = row.K_IND_MW * row.allocation_share * row.alpha
            isfinite(expected) && expected >= 0 || error("Invalid capacity contribution")
            isapprox(expected, row.credited_capacity_mw; atol=1e-7) || error("Capacity contribution mismatch")
            industrial_capacity_credit[(row.load_zone, row.TIMEPOINT)] = expected
        end
        monthly_contracts = read_input_table(joinpath(exchange_dir, "industrial_reliable_capacity_monthly.csv"))
        length(Set((r.province, r.period, r.month) for r in eachrow(monthly_contracts))) == nrow(monthly_contracts) || error("Duplicate monthly contracts")
        for row in eachrow(monthly_contracts)
            row.period in PERIODS || error("Unknown capacity contract period")
            row.month in MONTHS || error("Unknown capacity contract month")
            capacity = Float64(row.K_IND_MW)
            price = Float64(row.SP_CNY_per_MW_month)
            payment = Float64(row.capacity_payment_CNY_month)
            isfinite(capacity) && capacity >= 0 || error("Invalid monthly industrial capacity")
            isfinite(price) && price >= 0 || error("Invalid monthly capacity price")
            isfinite(payment) && payment >= 0 || error("Invalid monthly capacity payment")
            isapprox(payment, capacity * price; rtol=1e-9, atol=1e-5) || error("Monthly capacity payment mismatch")
            monthly_capacity_payment_cny[(row.period, row.month)] += payment
        end
        for p in PERIODS
            annual_capacity_payment_cny[p] = sum(monthly_capacity_payment_cny[(p, m)] for m in MONTHS)
        end
        annual_contracts = read_input_table(joinpath(exchange_dir, "industrial_reliable_capacity.csv"))
        length(Set((r.province, r.period) for r in eachrow(annual_contracts))) == nrow(annual_contracts) || error("Duplicate annual contracts")
        annual_contract_check = Dict(p => 0.0 for p in PERIODS)
        for row in eachrow(annual_contracts)
            row.period in PERIODS || error("Unknown annual capacity contract period")
            payment = Float64(row.capacity_payment_CNY_year)
            isfinite(payment) && payment >= 0 || error("Invalid annual capacity payment")
            annual_contract_check[row.period] += payment
        end
        for p in PERIODS
            isapprox(annual_contract_check[p], annual_capacity_payment_cny[p]; rtol=1e-9, atol=1e-5) ||
                error("Annual capacity payment is not the sum of monthly payments for period $(p)")
        end
    end
end
chemical_import_actual = time_grid(Float64, LOAD_ZONES, TP_INDEX; initial=0.0)
chemical_export_actual = time_grid(Float64, LOAD_ZONES, TP_INDEX; initial=0.0)
chemical_import_reference = time_grid(Float64, LOAD_ZONES, TP_INDEX; initial=0.0)
# MFC and AFC use positive EEO net imports as the load-reduction baseline.
# A baseline of zero when EEO exports makes total reliable exports eligible.
# Only the delivery and settlement periods differ across the two scenarios.
chemical_import_uplift = time_grid(Float64, LOAD_ZONES, TP_INDEX; initial=0.0)
for key in ZONE_TIMEPOINTS
    chemical_import_actual[key] = max(chemical_net_actual[key], 0.0)
    chemical_export_actual[key] = max(-chemical_net_actual[key], 0.0)
    chemical_import_reference[key] = max(chemical_net_reference[key], 0.0)
    chemical_import_uplift[key] = max(chemical_import_actual[key] - chemical_import_reference[key], 0.0)
end
zone_ccs_distance_km = Dict(a => df_load_zones.zone_ccs_distance_km[i] for (i, a) in enumerate(LOAD_ZONES))
zone_dbid = Dict(a => df_load_zones.zone_dbid[i] for (i, a) in enumerate(LOAD_ZONES))
EXTERNAL_COINCIDENT_PEAK_DEMAND_ZONE_PERIODS = [(r, p) for r in LOAD_ZONES for p in PERIODS]
zone_expected_coincident_peak_demand = Dict(
    (row.LOAD_ZONE, row.PERIOD) => Float64(row.zone_expected_coincident_peak_demand)
    for row in eachrow(df_zone_coincident_peak_demand)
)
length(zone_expected_coincident_peak_demand) == nrow(df_zone_coincident_peak_demand) ||
    error("zone_coincident_peak_demand.csv contains duplicate zone-period keys")
all(haskey(zone_expected_coincident_peak_demand, key) for key in EXTERNAL_COINCIDENT_PEAK_DEMAND_ZONE_PERIODS) ||
    error("zone_coincident_peak_demand.csv is missing required zone-period keys")
zone_total_demand_in_period_mwh = Dict((r, p) => sum(zone_demand_mw[r, t] * tp_weight[t] for t in TPS_IN_PERIOD[p]) for (r, p) in EXTERNAL_COINCIDENT_PEAK_DEMAND_ZONE_PERIODS)

# -------------------------------------
# 4. energy sources
# -------------------------------------
NON_FUEL_ENERGY_SOURCES = df_non_fuel_energy_sources.fuel
FUELS = df_fuels.fuel
f_co2_intensity = Dict(a => convert(Float64, replace(df_fuels.co2_intensity, "." => "0.0")[i]) for (i, a) in enumerate(FUELS))
f_upstream_co2_intensity = Dict(a => parse(Float64, replace(df_fuels.upstream_co2_intensity, "." => "0.0")[i]) for (i, a) in enumerate(FUELS))
ENERGY_SOURCES = Set([NON_FUEL_ENERGY_SOURCES; FUELS])

# -------------------------------------
# 5 capacity installation, early retirement and CCS retrofit
# -------------------------------------
GENERATION_PROJECTS = df_gen_info.GENERATION_PROJECT
gen_dbid = Dict(a => df_gen_info.gen_dbid[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_tech = Dict(a => df_gen_info.gen_tech[i] for (i, a) in enumerate(GENERATION_PROJECTS))
GENERATION_TECHNOLOGIES = Set([gen_tech[t] for t in GENERATION_PROJECTS])
gen_energy_source = Dict(a => convert(Array{String7}, df_gen_info.gen_energy_source)[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_load_zone = Dict(a => convert(Array{String31}, df_gen_info.gen_load_zone)[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_max_age = Dict(a => convert(Array{Int8}, df_gen_info.gen_max_age)[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_is_variable = Dict(a => convert(Array{Bool}, df_gen_info.gen_is_variable)[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_is_baseload = Dict(a => convert(Array{Bool}, df_gen_info.gen_is_baseload)[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_is_flexible_baseload = Dict(a => convert(Array{Bool}, df_gen_info.gen_is_flexible_baseload)[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_is_cogen = Dict(a => convert(Array{Bool}, df_gen_info.gen_is_cogen)[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_is_distributed = Dict(a => false for (i, a) in enumerate(GENERATION_PROJECTS))
gen_scheduled_outage_rate = Dict(a => convert(Array{Float16}, df_gen_info.gen_scheduled_outage_rate)[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_forced_outage_rate = Dict(a => convert(Array{Float16}, df_gen_info.gen_forced_outage_rate)[i] for (i, a) in enumerate(GENERATION_PROJECTS))

function GENS_IN_ZONE_init(LOAD_ZONES)
    GEN_IN_ZONE_dict = Dict(z => [] for z in LOAD_ZONES)
        for g in GENERATION_PROJECTS
        push!(GEN_IN_ZONE_dict[gen_load_zone[g]], g)
        end
    return GEN_IN_ZONE_dict
end
GENS_IN_ZONE = GENS_IN_ZONE_init(LOAD_ZONES)
VARIABLE_GENS = [g for g in GENERATION_PROJECTS if gen_is_variable[g]]

function VARIABLE_GENS_IN_ZONE_init(LOAD_ZONES)
VARIABLE_GEN_IN_ZONE_dict = Dict(z => [] for z in LOAD_ZONES)
for g in VARIABLE_GENS
push!(VARIABLE_GEN_IN_ZONE_dict[gen_load_zone[g]], g)
end
return VARIABLE_GEN_IN_ZONE_dict
end
VARIABLE_GENS_IN_ZONE = VARIABLE_GENS_IN_ZONE_init(LOAD_ZONES)
BASELOAD_GENS = [g for g in GENERATION_PROJECTS if gen_is_baseload[g]]

function GENS_BY_TECHNOLOGY_init(GENERATION_TECHNOLOGIES)
GENS_BY_TECH_dict = Dict(t => [] for t in GENERATION_TECHNOLOGIES)
for g in GENERATION_PROJECTS
push!(GENS_BY_TECH_dict[gen_tech[g]], g)
end
return GENS_BY_TECH_dict
end
GENS_BY_TECHNOLOGY = GENS_BY_TECHNOLOGY_init(GENERATION_TECHNOLOGIES)
CAPACITY_LIMITED_GENS = GENERATION_PROJECTS[findall(x-> x != ".", df_gen_info.gen_capacity_limit_mw)]

gen_capacity_limit_mw = Dict(a => parse(Float64, df_gen_info.gen_capacity_limit_mw[findall(x->x != ".", df_gen_info.gen_capacity_limit_mw)][i]) for (i, a) in enumerate(CAPACITY_LIMITED_GENS))

gen_min_build_capacity = Dict(a => parse(Float64, replace(df_gen_info.gen_min_build_capacity, "." => "0.0")[i]) for (i, a) in enumerate(GENERATION_PROJECTS))

gen_ccs_capture_efficiency = Dict(a => 0.90 for (i, a) in enumerate(GENERATION_PROJECTS))
gen_uses_fuel = Dict(g => gen_energy_source[g] in FUELS for g in GENERATION_PROJECTS)

NON_FUEL_BASED_GENS = [g for g in GENERATION_PROJECTS if gen_uses_fuel[g] != true]

FUEL_BASED_GENS = [g for g in GENERATION_PROJECTS if gen_uses_fuel[g]]

gen_full_load_heat_rate = Dict(a => parse(Float64, replace(df_gen_info.gen_full_load_heat_rate, "." => "0.0")[i]) for (i, a) in enumerate(GENERATION_PROJECTS))

FUELS_FOR_GEN = Dict(g => [gen_energy_source[g]] for g in FUEL_BASED_GENS)

function GENS_BY_ENERGY_SOURCE_init(ENERGY_SOURCES)
GENS_BY_ENERGY_SOURCE_dict = Dict(z => [] for z in ENERGY_SOURCES)
for g in GENERATION_PROJECTS
if g in FUEL_BASED_GENS
    for f in FUELS_FOR_GEN[g]
        push!(GENS_BY_ENERGY_SOURCE_dict[f], g)
    end
else
    push!(GENS_BY_ENERGY_SOURCE_dict[gen_energy_source[g]], g)
end
end
return GENS_BY_ENERGY_SOURCE_dict
end
GENS_BY_ENERGY_SOURCE = GENS_BY_ENERGY_SOURCE_init(ENERGY_SOURCES)
GENS_BY_NON_FUEL_ENERGY_SOURCE = Dict(g => GENS_BY_ENERGY_SOURCE[g] for g in NON_FUEL_ENERGY_SOURCES)
GENS_BY_FUEL = Dict(g => GENS_BY_ENERGY_SOURCE[g] for g in FUELS)

PREDETERMINED_GEN_BLD_YRS = [(g, p) for (g, p) in eachrow(Array(df_gen_build_predetermined[!, [:GENERATION_PROJECT, :build_year]]))]

PREDETERMINED_GEN_BLD_INST_YRS = [(g, p, pt) for (g, p, pt) in eachrow(Array(df_ccs_install_predetermined[!, [:GENERATION_PROJECT, :build_year, :install_year]]))]

GEN_BLD_YRS = [(g, p) for (g, p) in eachrow(Array(df_gen_build_costs[!, [:GENERATION_PROJECT, :build_year]]))]

GEN_BLD_INST_YRS = [(g, p, pt) for (g, p, pt) in eachrow(Array(df_ccs_install_costs[!, [:GENERATION_PROJECT, :build_year, :install_year]]))]

CCS_GENS = Set([g for (g, p, pt) in GEN_BLD_INST_YRS])
NOCCS_GENS = setdiff(GENERATION_PROJECTS, CCS_GENS)
function BLD_YRS_FOR_GENS_init(GENERATION_PROJECTS)
BLD_YRS_FOR_GENS_dict = Dict(t => [] for t in GENERATION_PROJECTS)
for (gen, bld_yr) in GEN_BLD_YRS
push!(BLD_YRS_FOR_GENS_dict[gen], bld_yr)
end
return BLD_YRS_FOR_GENS_dict
end
BLD_YRS_FOR_GENS = BLD_YRS_FOR_GENS_init(GENERATION_PROJECTS)

function BLD_YRS_FOR_CCS_GENS_init(CCS_GENS)
BLD_YRS_FOR_CCS_GENS_dict = Dict(t => [] for t in CCS_GENS)
for (gen, bld_yr, inst_yr) in GEN_BLD_INST_YRS
push!(BLD_YRS_FOR_CCS_GENS_dict[gen], bld_yr)
end
return BLD_YRS_FOR_CCS_GENS_dict
end

BLD_YRS_FOR_CCS_GENS = BLD_YRS_FOR_CCS_GENS_init(CCS_GENS)
CCS_GEN_BLD_YRS = [(g, p) for g in CCS_GENS for p in BLD_YRS_FOR_CCS_GENS[g]]
NOCCS_GEN_BLD_YRS = setdiff(GEN_BLD_YRS, CCS_GEN_BLD_YRS)
NEW_GEN_BLD_YRS = setdiff(GEN_BLD_YRS, PREDETERMINED_GEN_BLD_YRS)
NEW_GEN_BLD_INST_YRS = setdiff(GEN_BLD_INST_YRS, PREDETERMINED_GEN_BLD_INST_YRS)

build_gen_predetermined = Dict(a => df_gen_build_predetermined.build_gen_predetermined[i] for (i, a) in enumerate(PREDETERMINED_GEN_BLD_YRS))

install_ccs_predetermined = Dict(a => df_ccs_install_predetermined.install_ccs_predetermined[i] for (i, a) in enumerate(PREDETERMINED_GEN_BLD_INST_YRS))
new_ccs_predetermined = Dict(a => df_ccs_new_predetermined.new_ccs_predetermined[i] for (i, a) in enumerate(PREDETERMINED_GEN_BLD_INST_YRS))

function gen_build_can_operate_in_period(g, build_year, period)
online = build_year
retirement = online + gen_max_age[g]
return online <= period < retirement
end

PERIODS_FOR_GEN_BLD_YR = Dict((g, bld_yr) => [period for period in PERIODS if gen_build_can_operate_in_period(g, bld_yr, period)] for (g, bld_yr) in GEN_BLD_YRS)

BLD_YRS_FOR_GEN_PERIOD = Dict((g, period) => Set([bld_yr for (gen, bld_yr) in GEN_BLD_YRS if ((gen == g) & gen_build_can_operate_in_period(g, bld_yr, period))]) for g in GENERATION_PROJECTS for period in PERIODS)

function ccs_install_can_operate_in_period(g, build_year, install_year, period)
online = install_year
retirement = build_year + gen_max_age[g]
return online <= period < retirement
end

INST_YRS_FOR_GEN_BLD_YRS_PERIOD = Dict((g, bld_yr, period) => Set([inst_yr for (gen, build_yr, inst_yr) in GEN_BLD_INST_YRS if (gen == g) & (build_yr == bld_yr) & ccs_install_can_operate_in_period(g, bld_yr, inst_yr, period)]) for (g, bld_yr) in CCS_GEN_BLD_YRS for period in PERIODS)

PERIODS_FOR_GEN = Dict(g => [p for p in PERIODS if length(BLD_YRS_FOR_GEN_PERIOD[g, p]) > 0] for g in GENERATION_PROJECTS)

function bounds_BuildGen(g, bld_yr)
if (g, bld_yr) in PREDETERMINED_GEN_BLD_YRS
return (
    build_gen_predetermined[g, bld_yr],
    build_gen_predetermined[g, bld_yr],
)
elseif g in CAPACITY_LIMITED_GENS
return (0, gen_capacity_limit_mw[g])
else
return (0, Inf)
end
end

@variable(mod, BuildGen[(g, bld_yr) in GEN_BLD_YRS], start=bounds_BuildGen(g, bld_yr)[1], lower_bound=bounds_BuildGen(g, bld_yr)[1], upper_bound=bounds_BuildGen(g, bld_yr)[2])
for (g, bld_yr) in PREDETERMINED_GEN_BLD_YRS
JuMP.fix(BuildGen[(g, bld_yr)], build_gen_predetermined[g, bld_yr]; force=true)
end
GEN_PERIODS = [(g, p) for g in GENERATION_PROJECTS for p in PERIODS_FOR_GEN[g]]
gen_ccs_energy_load = Dict((t, p) => 0.0 for t in GENERATION_TECHNOLOGIES for p in PERIODS)
for row in eachrow(df_gen_ccs_energy_load)
    gen_ccs_energy_load[(row.gen_tech, row.period)] = row.gen_ccs_energy_load
end 
function bounds_CCSGen(g, bld_yr, inst_yr)
if (g, bld_yr, inst_yr) in PREDETERMINED_GEN_BLD_INST_YRS
return (
    install_ccs_predetermined[g, bld_yr, inst_yr],
    install_ccs_predetermined[g, bld_yr, inst_yr],
)
elseif g in CAPACITY_LIMITED_GENS
return (0, gen_capacity_limit_mw[g])
else
return (0, Inf)
end
end

function bounds_NewCCSGen(g, bld_yr, inst_yr)
if (g, bld_yr, inst_yr) in PREDETERMINED_GEN_BLD_INST_YRS
return (
    new_ccs_predetermined[g, bld_yr, inst_yr],
    new_ccs_predetermined[g, bld_yr, inst_yr],
)
elseif g in CAPACITY_LIMITED_GENS
return (0, gen_capacity_limit_mw[g])
else
return (0, Inf)
end
end

@variable(mod, RetireGEN[(g, bld_yr, inst_yr) in GEN_BLD_INST_YRS] >= 0)

@variable(mod, NewRetireGEN[(g, bld_yr, inst_yr) in GEN_BLD_INST_YRS] >= 0)

@constraint(mod, Kept_NewRetireGEN_GasBio[(g, bld_yr, period) in GEN_BLD_INST_YRS; gen_energy_source[g] in ["Biomass", "Gas"]], RetireGEN[(g, bld_yr, period)] == 0)

@constraint(mod, Kept_NewRetireGEN_no1yr[(g, bld_yr, period) in NEW_GEN_BLD_INST_YRS; period > max(start_period, bld_yr)], RetireGEN[(g, bld_yr, period_prev[period])] + NewRetireGEN[(g, bld_yr, period)] == RetireGEN[(g, bld_yr, period)])

@constraint(mod, Kept_NewRetireGEN_1yr[(g, bld_yr, period) in NEW_GEN_BLD_INST_YRS; period == max(start_period, bld_yr)], NewRetireGEN[(g, bld_yr, period)] == RetireGEN[(g, bld_yr, period)])

@variable(mod, CCSGEN[(g, bld_yr, inst_yr) in GEN_BLD_INST_YRS], start=bounds_CCSGen(g, bld_yr, inst_yr)[1], lower_bound=bounds_CCSGen(g, bld_yr, inst_yr)[1], upper_bound=bounds_CCSGen(g, bld_yr, inst_yr)[2])

@variable(mod, NewCCSGEN[(g, bld_yr, inst_yr) in GEN_BLD_INST_YRS], start=bounds_NewCCSGen(g, bld_yr, inst_yr)[1], lower_bound=bounds_NewCCSGen(g, bld_yr, inst_yr)[1], upper_bound=bounds_NewCCSGen(g, bld_yr, inst_yr)[2])

@constraint(mod, Kept_NewCCSGEN_no1yr[(g, bld_yr, period) in NEW_GEN_BLD_INST_YRS; period > max(start_period, bld_yr)], CCSGEN[(g, bld_yr, period_prev[period])] + NewCCSGEN[(g, bld_yr, period)] == CCSGEN[(g, bld_yr, period)])

@constraint(mod, Kept_NewCCSGEN_1yr[(g, bld_yr, period) in NEW_GEN_BLD_INST_YRS; period == max(start_period, bld_yr)], NewCCSGEN[(g, bld_yr, period)] == CCSGEN[(g, bld_yr, period)])

@constraint(mod, Kept_CCSGEN[(g, bld_yr, period) in GEN_BLD_INST_YRS], CCSGEN[(g, bld_yr, period)] + RetireGEN[(g, bld_yr, period)] <= BuildGen[(g, bld_yr)])

function GenCapacityNOCCS_func(g, period)
if length(BLD_YRS_FOR_GEN_PERIOD[g, period]) == 0
GenCapacityNOCCS = 0
else
if g in CCS_GENS
    GenCapacityNOCCS = sum(BuildGen[(g, bld_yr)] - RetireGEN[(g, bld_yr, period)] - CCSGEN[(g, bld_yr, period)] for bld_yr in BLD_YRS_FOR_GEN_PERIOD[g, period])
else
    GenCapacityNOCCS = sum(BuildGen[(g, bld_yr)] for bld_yr in BLD_YRS_FOR_GEN_PERIOD[(g, period)])
end
end
return GenCapacityNOCCS
end
@expression(mod, GenCapacityNOCCS[g in GENERATION_PROJECTS, period in PERIODS], GenCapacityNOCCS_func(g, period))

function GenCapacityCCS_func(g, period)
if length(BLD_YRS_FOR_GEN_PERIOD[g, period]) == 0
GenCapacityCCS = 0
else
if g in CCS_GENS
    GenCapacityCCS = sum(CCSGEN[(g, bld_yr, period)] for bld_yr in BLD_YRS_FOR_GEN_PERIOD[g, period])
else
    GenCapacityCCS = 0
end
end
return GenCapacityCCS
end

@expression(mod, GenCapacityCCS[g in GENERATION_PROJECTS, period in PERIODS], GenCapacityCCS_func(g, period))
@expression(mod, GenCapacity[g in GENERATION_PROJECTS, period in PERIODS], GenCapacityCCS[g, period] + GenCapacityNOCCS[g, period])

@constraint(mod, Max_Build_Potential[g in CAPACITY_LIMITED_GENS, p in PERIODS], gen_capacity_limit_mw[g] >= GenCapacity[g, p])

# The continuous model omits minimum build sizes.
# NEW_GEN_WITH_MIN_BUILD = Set([g for (g, p) in NEW_GEN_BLD_YRS if gen_min_build_capacity[g] > 0])
# NEW_GEN_WITH_MIN_BUILD_YEARS = [(g, p) for (g, p) in NEW_GEN_BLD_YRS if gen_min_build_capacity[g] > 0]
# @variable(mod, BuildMinGenCap[(g, p) in NEW_GEN_WITH_MIN_BUILD_YEARS], Bin)
# @constraint(mod, Enforce_Min_Build_Lower[(g, p) in NEW_GEN_WITH_MIN_BUILD_YEARS], BuildMinGenCap[(g, p)]  * gen_min_build_capacity[g] <= BuildGen[(g, p)])

# _gen_max_cap_for_binary_constraints = 1e9
# @constraint(mod, Enforce_Min_Build_Upper[(g, p) in NEW_GEN_WITH_MIN_BUILD_YEARS], BuildMinGenCap[(g, p)]  * _gen_max_cap_for_binary_constraints >= BuildGen[(g, p)])

# Costs
gen_variable_om = Dict(a => convert(Float64, df_gen_info.gen_variable_om[i]) for (i, a) in enumerate(GENERATION_PROJECTS))
ccs_variable_om = replace(df_gen_info.ccs_variable_om, "." => "0")
ccs_variable_om = Dict(a => parse(Float64, ccs_variable_om[i]) for (i, a) in enumerate(GENERATION_PROJECTS))
ccs_storage_cost = Dict(a => df_gen_info.ccs_storage_cost[i] for (i, a) in enumerate(GENERATION_PROJECTS))
ccs_transport_cost = Dict(a => df_gen_info.ccs_transport_cost[i] for (i, a) in enumerate(GENERATION_PROJECTS))
gen_connect_cost_per_mw = Dict(a => df_gen_info.gen_connect_cost_per_mw[i] for (i, a) in enumerate(GENERATION_PROJECTS))

gen_overnight_cost = Dict(a => df_gen_build_costs.gen_overnight_cost[i] for (i, a) in enumerate(GEN_BLD_YRS))
gen_fixed_om = Dict(a => df_gen_build_costs.gen_fixed_om[i] for (i, a) in enumerate(GEN_BLD_YRS))
ccs_overnight_cost = Dict(a => df_ccs_install_costs.ccs_overnight_cost[i] for (i, a) in enumerate(GEN_BLD_INST_YRS))
ccs_fixed_om = Dict(a => df_ccs_install_costs.ccs_fixed_om[i] for (i, a) in enumerate(GEN_BLD_INST_YRS))

gen_capital_cost_annual = Dict((g, bld_yr) => (gen_overnight_cost[(g, bld_yr)] + gen_connect_cost_per_mw[g]) * crf(interest_rate, gen_max_age[g]) for (g, bld_yr) in GEN_BLD_YRS)

ccs_capital_cost_annual = Dict((g, bld_yr, inst_yr) => ccs_overnight_cost[(g, bld_yr, inst_yr)] * crf(interest_rate, gen_max_age[g] + bld_yr - inst_yr) + ccs_fixed_om[g, bld_yr, inst_yr] for (g, bld_yr, inst_yr) in GEN_BLD_INST_YRS)

# GenCapitalCosts
@expression(mod, GenCapitalCosts[g in GENERATION_PROJECTS, p in PERIODS], sum(BuildGen[(g, bld_yr)] * gen_capital_cost_annual[(g, bld_yr)] for bld_yr in BLD_YRS_FOR_GEN_PERIOD[g, p]))

@expression(mod, GenFixedOMCosts_CCS[g in CCS_GENS, p in PERIODS], sum((BuildGen[(g, bld_yr)] - RetireGEN[(g, bld_yr, p)]) * gen_fixed_om[(g, bld_yr)] for bld_yr in BLD_YRS_FOR_GEN_PERIOD[g, p]))

@expression(mod, GenFixedOMCosts_NOCCS[g in NOCCS_GENS, p in PERIODS], sum(BuildGen[(g, bld_yr)] * gen_fixed_om[(g, bld_yr)] for bld_yr in BLD_YRS_FOR_GEN_PERIOD[g, p]))

@expression(mod, CCSFixedCosts[g in CCS_GENS, p in PERIODS], sum(sum(NewCCSGEN[(g, bld_yr, inst_yr)] * ccs_capital_cost_annual[(g, bld_yr, p)] for inst_yr in INST_YRS_FOR_GEN_BLD_YRS_PERIOD[(g, bld_yr, p)]) for bld_yr in BLD_YRS_FOR_GEN_PERIOD[g, p]))

@expression(mod, TotalGenFixedCosts[p in PERIODS], sum(GenCapitalCosts[g, p] for g in GENERATION_PROJECTS) + sum(CCSFixedCosts[g, p] + GenFixedOMCosts_CCS[g, p] for g in CCS_GENS) + sum(GenFixedOMCosts_NOCCS[g, p] for g in NOCCS_GENS))
finish_phase("sets, parameters, and investment model")

# ---------------------------------------------
# 6 economic dispatch of generators
# ---------------------------------------------
function GENS_IN_PERIOD_init(PERIODS)
GENS_IN_PERIOD_dict = Dict(p => [] for p in PERIODS)
for (gen, p) in GEN_PERIODS
push!(GENS_IN_PERIOD_dict[p], gen)
end
return GENS_IN_PERIOD_dict
end
GENS_IN_PERIOD = GENS_IN_PERIOD_init(PERIODS)
GENS_IN_ZONE_PERIOD = Dict((z,p) => eltype(GENERATION_PROJECTS)[]
    for z in LOAD_ZONES for p in PERIODS)
for g in GENERATION_PROJECTS, p in PERIODS_FOR_GEN[g]
    push!(GENS_IN_ZONE_PERIOD[(gen_load_zone[g],p)], g)
end
CENTRAL_GENS_IN_ZONE_PERIOD = Dict(k => [g for g in gs if !gen_is_distributed[g]]
    for (k,gs) in GENS_IN_ZONE_PERIOD)
VARIABLE_GEN_SET = Set(VARIABLE_GENS)
# Preserve chronological vector order. A Set here stored millions of hash-table
# entries even though the code only iterates these collections.
# Generators with identical active periods share the same chronological vector.
active_time_vectors = Dict{Tuple,Vector{eltype(TIMEPOINTS)}}()
TPS_FOR_GEN = Dict(g => get!(active_time_vectors, Tuple(PERIODS_FOR_GEN[g])) do
    [tp for p in PERIODS_FOR_GEN[g] for tp in TPS_IN_PERIOD[p]]
end for g in GENERATION_PROJECTS)
TPS_FOR_GEN_IN_PERIOD = Dict((g,p) =>
    (p in PERIODS_FOR_GEN[g] ? TPS_IN_PERIOD[p] : eltype(TIMEPOINTS)[])
    for g in GENERATION_PROJECTS for p in PERIODS)

GEN_TPS = [(g, tp) for g in GENERATION_PROJECTS for tp in TPS_FOR_GEN[g]]
VARIABLE_GEN_TPS = [(g, tp) for g in VARIABLE_GENS for tp in TPS_FOR_GEN[g]]
FUEL_BASED_GEN_TPS = [(g, tp) for g in FUEL_BASED_GENS for tp in TPS_FOR_GEN[g]]
GEN_TP_FUELS = [(g, t, f) for (g, t) in FUEL_BASED_GEN_TPS for f in FUELS_FOR_GEN[g]]

@expression(mod, GenCapacityNOCCSInTP[(g, t) in GEN_TPS], GenCapacityNOCCS[g, tp_period[t]])
@expression(mod, GenCapacityCCSInTP[(g, t) in GEN_TPS], GenCapacityCCS[g, tp_period[t]])
@expression(mod, GenCapacityInTP[(g, t) in GEN_TPS], GenCapacityNOCCSInTP[(g, t)] + GenCapacityCCSInTP[(g, t)])
@variable(mod, DispatchGenNOCCS[(g, t) in GEN_TPS]>=0)
CCS_GEN_TPS = [(g, t) for g in CCS_GENS for t in TPS_FOR_GEN[g]]
@variable(mod, DispatchGenCCSVariable[(g, t) in CCS_GEN_TPS] >= 0)
@expression(mod, DispatchGenCCS[(g, t) in GEN_TPS], g in CCS_GENS ? DispatchGenCCSVariable[(g, t)] : 0.0)
@expression(mod, DispatchGen[(g, t) in GEN_TPS], DispatchGenNOCCS[(g, t)] + DispatchGenCCS[(g, t)] * (1 - gen_ccs_energy_load[(gen_tech[g], tp_period[t])]))
@expression(mod, ZoneTotalCentralDispatch[z in LOAD_ZONES, t in TIMEPOINTS],
    sum(DispatchGen[(g, t)] for g in CENTRAL_GENS_IN_ZONE_PERIOD[(z,tp_period[t])]))

function gen_availability_init(GENERATION_PROJECTS)
gen_availability_dict = Dict()
for g in GENERATION_PROJECTS
if gen_is_baseload[g]
    gen_availability_dict[g] = (1 - gen_forced_outage_rate[g]) * (1 - gen_scheduled_outage_rate[g])
elseif gen_is_flexible_baseload[g]
    gen_availability_dict[g] = (1 - gen_forced_outage_rate[g]) * (1 - gen_scheduled_outage_rate[g])
else
    gen_availability_dict[g] = 1 - gen_forced_outage_rate[g]
end
end
return gen_availability_dict
end
gen_availability = gen_availability_init(GENERATION_PROJECTS)






# Capacity factors use the same timepoint IDs as the load table.
gen_max_capacity_factor = load_time_grid(loc_variable_capacity_factors,
    VARIABLE_GENS, TP_INDEX, :GENERATION_PROJECT, :timepoint,
    :gen_max_capacity_factor; required_keys=VARIABLE_GEN_TPS, lower=0.0, upper=1.0)







# Fuel use is an exact linear function because every fuel-based generator has
# exactly one fuel. This removes millions of redundant solver rows and columns.
@expression(mod, GenFuelUseRateNOCCS[(g, t, f) in GEN_TP_FUELS], gen_full_load_heat_rate[g] * DispatchGenNOCCS[(g, t)])
@expression(mod, GenFuelUseRateCCS[(g, t, f) in GEN_TP_FUELS], gen_full_load_heat_rate[g] * DispatchGenCCS[(g, t)])

@expression(mod, DispatchEmissions[(g, t, f) in GEN_TP_FUELS], ifelse(g in CCS_GENS, GenFuelUseRateCCS[(g, t, f)] * (f_co2_intensity[f] * (1 - gen_ccs_capture_efficiency[g]) + f_upstream_co2_intensity[f]) + GenFuelUseRateNOCCS[(g, t, f)] * (f_co2_intensity[f] + f_upstream_co2_intensity[f]), GenFuelUseRateNOCCS[(g, t, f)] * (f_co2_intensity[f] + f_upstream_co2_intensity[f])))

@expression(mod, AnnualEmissions[period in PERIODS], sum(DispatchEmissions[(g, t, f)] * tp_weight_in_year[t] for (g, t, f) in GEN_TP_FUELS if tp_period[t] == period))

@expression(mod, GenVariableOMCostsInTP[t in TIMEPOINTS], sum(DispatchGen[(g, t)] * gen_variable_om[g] for g in GENS_IN_PERIOD[tp_period[t]]))

@expression(mod, CCSVariableOMCostsInTP[t in TIMEPOINTS], sum(DispatchGenCCS[(g, t)] * ccs_variable_om[g] for g in GENS_IN_PERIOD[tp_period[t]]) + sum(sum(GenFuelUseRateCCS[(g, t, f)] * f_co2_intensity[f] * gen_ccs_capture_efficiency[g] * (ccs_storage_cost[g] + ccs_transport_cost[g]) for f in FUELS_FOR_GEN[g]) for g in GENS_IN_PERIOD[tp_period[t]] if gen_uses_fuel[g]))

# ---------------------------------------------
# 7 local transmission and distribution
# ---------------------------------------------
existing_local_td = Dict(a => df_load_zones.existing_local_td[i] for (i, a) in enumerate(LOAD_ZONES))
@variable(mod, BuildLocalTD[(z, p) in ZONE_PERIODS] >= 0)
@expression(mod, LocalTDCapacity[(z, period) in ZONE_PERIODS], existing_local_td[z] + sum(BuildLocalTD[(z, bld_yr)] for bld_yr in CURRENT_AND_PRIOR_PERIODS_FOR_PERIOD[period]))
local_td_loss_rate = Dict(a => 0.053 for (i, a) in enumerate(LOAD_ZONES))
# Distributed balance fixes gross withdrawal to net load divided by (1-loss).
# Aggregating its timepoint capacity bounds to the exact annual peak removes
# 350,400 fixed variables and the associated timepoint equations.
WithdrawFromCentralGrid = Dict((z, t) => zone_demand_mw[(z, t)] / (1 - local_td_loss_rate[z]) for (z, t) in ZONE_TIMEPOINTS)
required_local_td_capacity = Dict(
    (z, p) => max(
        zone_expected_coincident_peak_demand[(z, p)] / (1 - local_td_loss_rate[z]),
        maximum(WithdrawFromCentralGrid[(z, t)] for t in TPS_IN_PERIOD[p]),
    )
    for (z, p) in ZONE_PERIODS
)
@constraint(mod, Meet_Local_TD[(z, period) in ZONE_PERIODS], LocalTDCapacity[(z, period)] >= required_local_td_capacity[(z, period)])
local_td_annual_cost_per_mw = Dict(a => df_load_zones.local_td_annual_cost_per_mw[i] for (i, a) in enumerate(LOAD_ZONES))
@expression(mod, LocalTDFixedCosts[p in PERIODS], sum(LocalTDCapacity[(z, p)] * local_td_annual_cost_per_mw[z] for z in LOAD_ZONES))

# ---------------------------------------------
# 8 unit commitment of generators
# ---------------------------------------------
gen_startup_fuel = Dict(a => 0.0 for (i, a) in enumerate(GENERATION_PROJECTS))
gen_startup_om = Dict(a => parse(Float64, replace(df_gen_info.gen_startup_om, "." => "0")[i]) for (i, a) in enumerate(GENERATION_PROJECTS))
gen_min_uptime = Dict(a => parse(Float64, replace(df_gen_info.gen_min_uptime, "." => "0")[i]) for (i, a) in enumerate(GENERATION_PROJECTS))
gen_min_downtime = Dict(a => parse(Float64, replace(df_gen_info.gen_min_downtime, "." => "0")[i]) for (i, a) in enumerate(GENERATION_PROJECTS))

# A continuous commitment variable is useful only when it participates in
# startup/min-up/min-down logic. For all other generators it was a redundant
# intermediary that presolve had to remove at every timepoint.
COMMIT_GENS = Set(g for g in GENERATION_PROJECTS if
    gen_startup_om[g] != 0.0 || gen_min_uptime[g] != 0.0 || gen_min_downtime[g] != 0.0)
COMMIT_GEN_TPS = [(g, t) for g in COMMIT_GENS for t in TPS_FOR_GEN[g]]
@variable(mod, CommitGenCCS[(g, t) in COMMIT_GEN_TPS] >= 0)
@variable(mod, CommitGenNOCCS[(g, t) in COMMIT_GEN_TPS] >= 0)
@expression(mod, CommitGen[(g, t) in COMMIT_GEN_TPS], CommitGenCCS[(g, t)] + CommitGenNOCCS[(g, t)])

@expression(mod, CommitCCSUpperLimit[(g, t) in COMMIT_GEN_TPS], GenCapacityCCSInTP[(g, t)] * gen_availability[g])
@expression(mod, CommitNOCCSUpperLimit[(g, t) in COMMIT_GEN_TPS], GenCapacityNOCCSInTP[(g, t)] * gen_availability[g])
@constraint(mod, Enforce_CommitCCS_Upper_Limit[(g, t) in COMMIT_GEN_TPS], CommitGenCCS[(g, t)] <= CommitCCSUpperLimit[(g, t)])
@constraint(mod, Enforce_CommitNOCCS_Upper_Limit[(g, t) in COMMIT_GEN_TPS], CommitGenNOCCS[(g, t)] <= CommitNOCCSUpperLimit[(g, t)])

@variable(mod, StartupGenCapacity[(g, t) in COMMIT_GEN_TPS] >= 0)
@variable(mod, ShutdownGenCapacity[(g, t) in COMMIT_GEN_TPS] >= 0)
@constraint(mod, Commit_StartupGenCapacity_ShutdownGenCapacity_Consistency[(g, t) in COMMIT_GEN_TPS], CommitGen[(g, tp_previous_commit[t])] + StartupGenCapacity[(g, t)] - ShutdownGenCapacity[(g, t)] == CommitGen[(g, t)])
@expression(mod, Total_StartupGenCapacity_OM_Costs[t in TIMEPOINTS], sum(gen_startup_om[g] * StartupGenCapacity[(g, t)] / tp_duration_hrs[t] for g in GENS_IN_PERIOD[tp_period[t]] if g in COMMIT_GENS))

function hrs_to_num_tps(hrs, t)
return ceil(Int, hrs / ts_duration_of_tp[tp_ts[t]])
end

function time_window(t, hrs, add_one=false)
n = hrs_to_num_tps(hrs, t)
if add_one == true
n += 1
end
window = [prevw(t, i) for i in 1:n]
return window
end

UPTIME_CONSTRAINED_GEN_TPS = [
(g, t)
for g in GENERATION_PROJECTS
if g in COMMIT_GENS && gen_min_uptime[g] > 0.0
for t in TPS_FOR_GEN[g]
if hrs_to_num_tps(gen_min_uptime[g], t) > 0
]

DOWNTIME_CONSTRAINED_GEN_TPS = [
(g, t)
for g in GENERATION_PROJECTS
if g in COMMIT_GENS && gen_min_downtime[g] > 0.0
for t in TPS_FOR_GEN[g]
if hrs_to_num_tps(gen_min_downtime[g], t) > 0
]

@constraint(mod, Enforce_Min_Uptime[(g, t) in UPTIME_CONSTRAINED_GEN_TPS], CommitGen[(g, t)] >= sum(StartupGenCapacity[(g, t_prior)] for t_prior in time_window(t, gen_min_uptime[g])))

@constraint(mod, Enforce_Min_Downtime[(g, t) in DOWNTIME_CONSTRAINED_GEN_TPS], CommitGen[(g, t)] <= GenCapacityInTP[(g, t)] * gen_availability[g] - sum(ShutdownGenCapacity[(g, t_prior)] for t_prior in time_window(t, gen_min_downtime[g])))

gen_min_load_fraction = Dict(a => df_gen_info.gen_min_load_fraction[i] for (i, a) in enumerate(GENERATION_PROJECTS))

function DispatchCCSUpperLimit_expr(g, t)
if g in COMMIT_GENS
    base = CommitGenCCS[(g, t)]
else
    base = GenCapacityCCSInTP[(g, t)] * gen_availability[g]
end
return g in VARIABLE_GEN_SET ? base * gen_max_capacity_factor[(g, t)] : base
end

function DispatchNOCCSUpperLimit_expr(g, t)
if g in COMMIT_GENS
    base = CommitGenNOCCS[(g, t)]
else
    base = GenCapacityNOCCSInTP[(g, t)] * gen_availability[g]
end
return g in VARIABLE_GEN_SET ? base * gen_max_capacity_factor[(g, t)] : base
end

function DispatchCCSLowerLimit_expr(g, t)
    if g in COMMIT_GENS
        return CommitGenCCS[(g, t)] * gen_min_load_fraction[g]
    elseif g in BASELOAD_GENS
        return GenCapacityCCSInTP[(g, t)] * gen_availability[g] * gen_min_load_fraction[g]
    end
    return 0.0
end

function DispatchNOCCSLowerLimit_expr(g, t)
    if g in COMMIT_GENS
        return CommitGenNOCCS[(g, t)] * gen_min_load_fraction[g]
    elseif g in BASELOAD_GENS
        return GenCapacityNOCCSInTP[(g, t)] * gen_availability[g] * gen_min_load_fraction[g]
    end
    return 0.0
end

@expression(mod, DispatchCCSLowerLimit[(g, t) in GEN_TPS], DispatchCCSLowerLimit_expr(g, t))
@expression(mod, DispatchNOCCSLowerLimit[(g, t) in GEN_TPS], DispatchNOCCSLowerLimit_expr(g, t))
@expression(mod, DispatchCCSUpperLimit[(g, t) in GEN_TPS], DispatchCCSUpperLimit_expr(g, t))
@expression(mod, DispatchNOCCSUpperLimit[(g, t) in GEN_TPS], DispatchNOCCSUpperLimit_expr(g, t))
@expression(mod, DispatchUpperLimit[(g, t) in GEN_TPS], DispatchNOCCSUpperLimit[(g, t)] + DispatchCCSUpperLimit[(g, t)])
@expression(mod, DispatchLowerLimit[(g, t) in GEN_TPS], DispatchNOCCSLowerLimit[(g, t)] + DispatchCCSLowerLimit[(g, t)])
@constraint(mod, Enforce_DispatchCCS_Lower_Limit[(g, t) in CCS_GEN_TPS], DispatchCCSLowerLimit[(g, t)] <= DispatchGenCCS[(g, t)])
@constraint(mod, Enforce_DispatchNOCCS_Lower_Limit[(g, t) in GEN_TPS], (DispatchNOCCSLowerLimit[(g, t)] <= DispatchGenNOCCS[(g, t)]))
@constraint(mod, Enforce_DispatchCCS_Upper_Limit[(g, t) in CCS_GEN_TPS], DispatchGenCCS[(g, t)] <= DispatchCCSUpperLimit[(g, t)])
@constraint(mod, Enforce_DispatchNOCCS_Upper_Limit[(g, t) in GEN_TPS], (DispatchGenNOCCS[(g, t)] <= DispatchNOCCSUpperLimit[(g, t)]))
@expression(mod, DispatchSlackUp[(g, t) in GEN_TPS], DispatchUpperLimit[(g, t)] - DispatchGen[(g, t)])
@expression(mod, DispatchSlackDown[(g, t) in GEN_TPS], DispatchGen[(g, t)] - DispatchLowerLimit[(g, t)])

# ---------------------------------------------
# 9 fuel use of generators
# ---------------------------------------------
@expression(mod, GenFuelUseRate[(g, t, f) in GEN_TP_FUELS], GenFuelUseRateCCS[(g, t, f)] + GenFuelUseRateNOCCS[(g, t, f)])

# ---------------------------------------------
# 10 hydropower dispatch
# ---------------------------------------------
HYDRO_GEN_TS_RAW = [(g, t) for (g, t) in eachrow(Array(df_hydro_timeseries[!, [:hydro_project, :timeseries]]))]
HYDRO_GENS = Set(df_hydro_timeseries.hydro_project)
HYDRO_GEN_TS = Set([(g, tp_ts[tp]) for g in HYDRO_GENS for tp in TPS_FOR_GEN[g]])
HYDRO_GEN_TPS = [(g, t) for (g, t) in GEN_TPS if g in HYDRO_GENS]
hydro_min_flow_per_mw = Dict(a => df_hydro_timeseries.hydro_min_flow_per_mw[i] for (i, a) in enumerate(HYDRO_GEN_TS_RAW))
hydro_avg_flow_per_mw = Dict(a => df_hydro_timeseries.hydro_avg_flow_per_mw[i] for (i, a) in enumerate(HYDRO_GEN_TS_RAW))
length(hydro_avg_flow_per_mw) == nrow(df_hydro_timeseries) || error("hydro_timeseries.csv contains duplicate project-timeseries keys")
missing_hydro_keys = [(g, ts) for (g, ts) in HYDRO_GEN_TS if !haskey(hydro_avg_flow_per_mw, (g, ts)) || !haskey(hydro_min_flow_per_mw, (g, ts))]
isempty(missing_hydro_keys) || error("hydro_timeseries.csv is missing $(length(missing_hydro_keys)) required keys; examples: $(missing_hydro_keys[1:min(length(missing_hydro_keys), 10)])")
@constraint(mod, Enforce_Hydro_Min_Flow[(g, t) in HYDRO_GEN_TPS], DispatchGen[(g, t)] >= hydro_min_flow_per_mw[(g, tp_ts[t])] * GenCapacityInTP[(g, t)])
# Free nonnegative spill makes the old equality exactly equivalent to this
# upper bound, so no timepoint spill variables are needed.
@constraint(mod, Enforce_Hydro_Avg_Flow[g in HYDRO_GENS, ts in TIMESERIES], sum(DispatchGen[(g, t)] for t in TPS_IN_TS[ts]) <= hydro_avg_flow_per_mw[g, ts] * GenCapacity[g, ts_period[ts]] * ts_num_tps[ts])

# ---------------------------------------------
# 11 energy storage technology charge decisions
# ---------------------------------------------
STORAGE_GENS = GENERATION_PROJECTS[df_gen_info.gen_storage_efficiency .!= "."]
STORAGE_GEN_SET = Set(STORAGE_GENS)
STORAGE_GEN_PERIODS = [(g, p) for g in STORAGE_GENS for p in PERIODS_FOR_GEN[g]]
gen_storage_efficiency = Dict(g => parse(Float64, df_gen_info.gen_storage_efficiency[i]) for (i, g) in enumerate(GENERATION_PROJECTS) if g in STORAGE_GENS)
gen_store_to_release_ratio = Dict(g => 1.0 for g in STORAGE_GENS)
gen_storage_energy_to_power_ratio = replace(df_gen_info.gen_storage_energy_to_power_ratio, "." => Inf64)
function parser_mod(v)
if typeof(v) == Float64
return convert(Float64, v)
elseif typeof(v) == Int
return convert(Float64, v)
else
return parse(Float64, v)
end
end
gen_storage_energy_to_power_ratio = Dict(g => parser_mod(gen_storage_energy_to_power_ratio[i]) for (i, g) in enumerate(GENERATION_PROJECTS) if g in STORAGE_GENS)
gen_storage_max_cycles_per_year = Dict(g => Inf64 for g in STORAGE_GENS)
STORAGE_GEN_BLD_YRS = [(g, bld_yr) for (g, bld_yr) in GEN_BLD_YRS if g in STORAGE_GENS]
PREDETERMINED_STORAGE_GEN_BLD_YRS = [(g, bld_yr) for (g, bld_yr) in PREDETERMINED_GEN_BLD_YRS if g in STORAGE_GENS]
gen_storage_energy_overnight_cost = Dict((g, bld_yr) => parser_mod(replace(df_gen_build_costs.gen_storage_energy_overnight_cost, "." => "0.0")[i]) for (i, (g, bld_yr)) in enumerate(GEN_BLD_YRS) if g in STORAGE_GENS)
build_gen_energy_predetermined = Dict((g, bld_yr) => parser_mod(replace(df_gen_build_predetermined.build_gen_energy_predetermined, "." => "0.0")[i]) for (i, (g, bld_yr)) in enumerate(PREDETERMINED_GEN_BLD_YRS) if g in STORAGE_GENS)

function bounds_BuildStorageEnergy(g, bld_yr)
if (g, bld_yr) in PREDETERMINED_STORAGE_GEN_BLD_YRS
return (
    build_gen_energy_predetermined[g, bld_yr],
    build_gen_energy_predetermined[g, bld_yr],
)
else
return (0, Inf64)
end
end

@variable(mod, BuildStorageEnergy[(g, bld_yr) in STORAGE_GEN_BLD_YRS], start=bounds_BuildStorageEnergy(g, bld_yr)[1], lower_bound=bounds_BuildStorageEnergy(g, bld_yr)[1], upper_bound=bounds_BuildStorageEnergy(g, bld_yr)[2])

@expression(mod, StorageEnergyCapitalCost[g in STORAGE_GENS, p in PERIODS], sum(
BuildStorageEnergy[(g, bld_yr)]
* gen_storage_energy_overnight_cost[(g, bld_yr)]
* crf(interest_rate, gen_max_age[g])
for bld_yr in BLD_YRS_FOR_GEN_PERIOD[g, p]
))

@expression(mod, StorageEnergyFixedCost[p in PERIODS], sum(StorageEnergyCapitalCost[g, p] for g in STORAGE_GENS))

@expression(mod, StorageEnergyCapacity[g in STORAGE_GENS, period in PERIODS], sum(
BuildStorageEnergy[(g, bld_yr)]
for bld_yr in BLD_YRS_FOR_GEN_PERIOD[g, period]
))

STORAGE_GEN_TPS = [(g, tp) for g in STORAGE_GENS for tp in TPS_FOR_GEN[g]]
STORAGE_GEN_TPS_SET = Set(STORAGE_GEN_TPS)

@variable(mod, ChargeStorage[(g, tp) in STORAGE_GEN_TPS] >= 0)

STORAGE_GENS_IN_ZONE_PERIOD = Dict(
    (z, p) => [g for g in STORAGE_GENS if gen_load_zone[g] == z && p in PERIODS_FOR_GEN[g]]
    for z in LOAD_ZONES for p in PERIODS
)

@expression(mod, StorageNetCharge[z in LOAD_ZONES, t in TIMEPOINTS], sum(ChargeStorage[(g, t)] for g in STORAGE_GENS_IN_ZONE_PERIOD[(z, tp_period[t])]))

@constraint(mod, Enforce_Fixed_Energy_Storage_Ratio[(g, y) in STORAGE_GEN_BLD_YRS; gen_storage_energy_to_power_ratio[g] != Inf64], BuildStorageEnergy[(g, y)] == gen_storage_energy_to_power_ratio[g] * BuildGen[(g, y)])

@constraint(mod, Charge_Storage_Upper_Limit[(g, t) in STORAGE_GEN_TPS], ChargeStorage[(g, t)] <= DispatchUpperLimit[(g, t)] * gen_store_to_release_ratio[g])

@variable(mod, StateOfCharge[(g, tp) in STORAGE_GEN_TPS] >= 0)
@constraint(mod, Track_State_Of_Charge[(g, t) in STORAGE_GEN_TPS], StateOfCharge[(g, t)] == StateOfCharge[(g, tp_previous[t])] + (ChargeStorage[(g, t)] * gen_storage_efficiency[g] - DispatchGen[(g, t)]) * tp_duration_hrs[t])

@constraint(mod, State_Of_Charge_Upper_Limit[(g, t) in STORAGE_GEN_TPS], StateOfCharge[(g, t)] <= StorageEnergyCapacity[g, tp_period[t]])

@constraint(mod, Battery_Cycle_Limit[(g, p) in STORAGE_GEN_PERIODS; gen_storage_max_cycles_per_year[g] != Inf64], sum(DispatchGen[(g, tp)] * tp_weight_in_year[tp] for tp in TPS_IN_PERIOD[p]) <= gen_storage_max_cycles_per_year[g] * StorageEnergyCapacity[g, p])
finish_phase("dispatch, commitment, hydro, and storage model")

# ---------------------------------------------
# 12. fuel costs
# ---------------------------------------------
REGIONAL_FUEL_MARKETS = df_regional_fuel_markets.regional_fuel_market
rfm_fuel = Dict(m => df_regional_fuel_markets.fuel[i] for (i, m) in enumerate(REGIONAL_FUEL_MARKETS))
ZONE_RFMS = [(z, m) for (z, m) in eachrow(Array(df_zone_to_regional_fuel_market[!, [:load_zone, :regional_fuel_market]]))]

function zone_fuel_rfm_init(load_zone, fuel)
# find first (only) matching rfm
for (z, rfm) in ZONE_RFMS
if (z == load_zone) & (fuel == rfm_fuel[rfm])
    return rfm
end
end
end

RFM_SUPPLY_TIERS = [(m, p, tr) for (m, p, tr) in eachrow(Array(df_fuel_supply_curves[!, [:regional_fuel_market, :period, :tier]]))]
rfm_supply_tier_cost = Dict((m, p, tr) => df_fuel_supply_curves.unit_cost[i] for (i, (m, p, tr)) in enumerate(RFM_SUPPLY_TIERS))
rfm_supply_tier_limit = Dict((m, p, tr) => df_fuel_supply_curves.max_avail_at_cost[i] for (i, (m, p, tr)) in enumerate(RFM_SUPPLY_TIERS))

for dat in eachrow(df_fuel_cost)
z = dat.load_zone
f = dat.fuel
p = Int(dat.period)
f_cost = Float64(dat.fuel_cost)
rfm = z * "_" * f
push!(REGIONAL_FUEL_MARKETS, rfm)
rfm_fuel[rfm] = f
push!(ZONE_RFMS, (z, rfm))
st = 0
push!(RFM_SUPPLY_TIERS, (rfm, p, st))
rfm_supply_tier_cost[(rfm, p, st)] = f_cost
rfm_supply_tier_limit[(rfm, p, st)] = Inf
end

REGIONAL_FUEL_MARKETS = unique(REGIONAL_FUEL_MARKETS)

ZONE_FUELS = [(z, rfm_fuel[rfm]) for (z, rfm) in ZONE_RFMS]
zone_fuel_rfm = Dict((load_zone, fuel) => zone_fuel_rfm_init(load_zone, fuel) for (load_zone, fuel) in ZONE_FUELS)
ZONES_IN_RFM = Dict(rfm => Set([z for (z, r) in ZONE_RFMS if r == rfm]) for rfm in REGIONAL_FUEL_MARKETS)

SUPPLY_TIERS_FOR_RFM_PERIOD = Dict((rfm, ip) => [(r, p, st) for (r, p, st) in RFM_SUPPLY_TIERS if (r == rfm) & (p == ip)] for rfm in REGIONAL_FUEL_MARKETS for ip in PERIODS)
@variable(mod, ConsumeFuelTier[rfm_supply_tier in RFM_SUPPLY_TIERS] >=0, upper_bound = ifelse(rfm_supply_tier_limit[rfm_supply_tier] != Inf64, rfm_supply_tier_limit[rfm_supply_tier], Inf64))

@expression(mod, FuelConsumptionInMarket[rfm in REGIONAL_FUEL_MARKETS, p in PERIODS], sum(ConsumeFuelTier[rfm_supply_tier] for rfm_supply_tier in SUPPLY_TIERS_FOR_RFM_PERIOD[(rfm, p)]))

function rfm_annual_costs(rfm, p)
return sum(ConsumeFuelTier[rfm_st] * rfm_supply_tier_cost[rfm_st] for rfm_st in SUPPLY_TIERS_FOR_RFM_PERIOD[rfm, p])
end
@expression(mod, FuelCostsPerPeriod[p in PERIODS], sum(rfm_annual_costs(rfm, p) for rfm in REGIONAL_FUEL_MARKETS))

function GENS_FOR_RFM_PERIOD_rule(REGIONAL_FUEL_MARKETS, PERIODS)
GENS_FOR_RFM_PERIOD_dict = Dict((rfm, p) => [] for rfm in REGIONAL_FUEL_MARKETS for p in PERIODS)
for p in PERIODS
for g in FUEL_BASED_GENS
    if g in GENS_IN_PERIOD[p]
        for f in FUELS_FOR_GEN[g]
            if (gen_load_zone[g], f) in ZONE_FUELS
                rfm = zone_fuel_rfm[(gen_load_zone[g], f)]
                push!(GENS_FOR_RFM_PERIOD_dict[(rfm, p)], g)
            end
        end
    end
end
end
return GENS_FOR_RFM_PERIOD_dict
end

GENS_FOR_RFM_PERIOD = GENS_FOR_RFM_PERIOD_rule(REGIONAL_FUEL_MARKETS, PERIODS)
@constraint(mod, Enforce_Fuel_Consumption[rfm in REGIONAL_FUEL_MARKETS, p in PERIODS], FuelConsumptionInMarket[rfm, p] == sum(GenFuelUseRate[(g, t, rfm_fuel[rfm])] * tp_weight_in_year[t] for g in GENS_FOR_RFM_PERIOD[(rfm, p)] for t in TPS_IN_PERIOD[p]))

@expression(mod, RFM_ANNUAL_COSTS[rfm in REGIONAL_FUEL_MARKETS, p in PERIODS], rfm_annual_costs(rfm, p))

# ---------------------------------------------
# 13 operating reserves requirement
# ---------------------------------------------
zone_balancing_area = Dict(a => df_load_zones.zone_balancing_area[i] for (i, a) in enumerate(LOAD_ZONES))
BALANCING_AREAS = Set([zone_balancing_area[z] for z in LOAD_ZONES])
ZONES_IN_BALANCING_AREA = Dict(a => [z for z in LOAD_ZONES if zone_balancing_area[z] == a] for a in BALANCING_AREAS)
BALANCING_AREA_TIMEPOINTS = [(a, tp) for a in BALANCING_AREAS for tp in TIMEPOINTS]

# ---------------------------------------------
# 14 spinning reserves requirement
# ---------------------------------------------
gen_can_provide_spinning_reserves = Dict(g => df_gen_info.gen_can_provide_spinning_reserves[i] for (i, g) in enumerate(GENERATION_PROJECTS))
SPINNING_RESERVE_GEN_TPS = [(g, t) for (g, t) in GEN_TPS if (gen_can_provide_spinning_reserves[g] == true) & (g in GENS_IN_PERIOD[tp_period[t]])]
gen_ramp_rate_10min = Dict(g => df_gen_info.gen_ramp_rate_10min[i] for (i, g) in enumerate(GENERATION_PROJECTS))

# A non-storage generator with a 10-minute ramp fraction >= 1 has reserve upper
# bound equal to dispatch headroom. Since reserve has no cost or other coupling,
# substituting that headroom is exactly equivalent to keeping a free variable.
EXPLICIT_SPINNING_RESERVE_GEN_TPS = [
    (g, t) for (g, t) in SPINNING_RESERVE_GEN_TPS
    if g in STORAGE_GENS || gen_ramp_rate_10min[g] < 1.0
]
EXPLICIT_SPINNING_RESERVE_GEN_TPS_SET = Set(EXPLICIT_SPINNING_RESERVE_GEN_TPS)

@variable(mod, CommitGenSpinningReserves[(g, t) in EXPLICIT_SPINNING_RESERVE_GEN_TPS] >= 0)
@constraint(mod, CommitGenSpinningReserves_Limit[(g, t) in EXPLICIT_SPINNING_RESERVE_GEN_TPS; g ∈ STORAGE_GENS], CommitGenSpinningReserves[(g, t)] <= DispatchSlackUp[(g, t)] + ChargeStorage[(g, t)])

@constraint(mod, CommitGenSpinningReserves_Limit_ramprate[(g, t) in EXPLICIT_SPINNING_RESERVE_GEN_TPS; g ∈ STORAGE_GENS], CommitGenSpinningReserves[(g, t)] <= StateOfCharge[(g, t)] * 6)

@constraint(mod, CommitGenSpinningReserves_Limit_not_storage[(g, t) in EXPLICIT_SPINNING_RESERVE_GEN_TPS; g ∉ STORAGE_GENS], CommitGenSpinningReserves[(g, t)] <= DispatchSlackUp[(g, t)])

@constraint(mod, CommitGenSpinningReserves_Limit_not_storage_ramprate[(g, t) in EXPLICIT_SPINNING_RESERVE_GEN_TPS; g ∉ STORAGE_GENS], CommitGenSpinningReserves[(g, t)] <= gen_ramp_rate_10min[g] * DispatchUpperLimit[(g, t)])

function spinning_reserve_contribution(g, t)
    return (g, t) in EXPLICIT_SPINNING_RESERVE_GEN_TPS_SET ?
        CommitGenSpinningReserves[(g, t)] : DispatchSlackUp[(g, t)]
end

@expression(mod, CommittedSpinningReserve[(b, t) in BALANCING_AREA_TIMEPOINTS], sum(spinning_reserve_contribution(g, t) for z in ZONES_IN_BALANCING_AREA[b] for g in GENS_IN_ZONE[z] if (gen_can_provide_spinning_reserves[g] == true) & (g in GENS_IN_PERIOD[tp_period[t]])))

@expression(mod, VarGenSpinningReserveRequirement[(b, t) in BALANCING_AREA_TIMEPOINTS], 0.05 * sum(WithdrawFromCentralGrid[(z, t)] + chemical_import_actual[(z, t)] for z in LOAD_ZONES if b == zone_balancing_area[z]) + 0.10 * sum(DispatchGen[(g, t)] for g in BASELOAD_GENS if ((g in GENS_IN_PERIOD[tp_period[t]]) & (b == zone_balancing_area[gen_load_zone[g]]))) + 0.30 * sum(DispatchGen[(g, t)] for g in VARIABLE_GENS if ((g in GENS_IN_PERIOD[tp_period[t]]) & (b == zone_balancing_area[gen_load_zone[g]]))))

@constraint(mod, Satisfy_Spinning_Reserve_Requirement[(b, t) in BALANCING_AREA_TIMEPOINTS], VarGenSpinningReserveRequirement[(b, t)] <= CommittedSpinningReserve[(b, t)])

# ---------------------------------------------
# 14 planning reserves requirement
# ---------------------------------------------
PLANNING_RESERVE_REQUIREMENTS = df_planning_reserve_requirements.PLANNING_RESERVE_REQUIREMENTS
PRR_ZONES = [(g, p) for (g, p) in eachrow(Array(df_planning_reserve_requirement_zones[!, [:PLANNING_RESERVE_REQUIREMENTS, :LOAD_ZONE]]))]
prr_cap_reserve_margin = Dict(a => df_planning_reserve_requirements.prr_cap_reserve_margin[i] for (i, a) in enumerate(PLANNING_RESERVE_REQUIREMENTS))
# prr_cap_reserve_margin = Dict(a => 0.0 for (i, a) in enumerate(PLANNING_RESERVE_REQUIREMENTS))
prr_enforcement_timescale = Dict(a => df_planning_reserve_requirements.prr_enforcement_timescale[i] for (i, a) in enumerate(PLANNING_RESERVE_REQUIREMENTS))
prr_tx_firm_factor = parse(Float64, get(ENV, "CRAFT_PRR_TX_FIRM_FACTOR", "0.8"))
0 <= prr_tx_firm_factor <= 1 || error("CRAFT_PRR_TX_FIRM_FACTOR must be in [0,1]")
PRR_ZONE_LOOKUP = Dict(prr => [z for (_prr,z) in PRR_ZONES if _prr == prr]
    for prr in PLANNING_RESERVE_REQUIREMENTS)

function get_peak_timepoints(prr)
peak_timepoint_list = []
ZONES = [z for (_prr, z) in PRR_ZONES if _prr == prr]
for p in PERIODS
peak_timepoint = TPS_IN_PERIOD[p][1]
peak_load = 0.0
for t in TPS_IN_PERIOD[p]
    load = sum(zone_demand_mw[z, t] for z in ZONES)
    if load >= peak_load
        peak_timepoint = t
        peak_load = load
    end
end
push!(peak_timepoint_list, peak_timepoint)
end
return peak_timepoint_list
end

function PRR_TIMEPOINTS_init()
PRR_TIMEPOINTS = []
for prr in PLANNING_RESERVE_REQUIREMENTS
if prr_enforcement_timescale[prr] == "all_timepoints"
    append!(PRR_TIMEPOINTS, [(prr, t) for t in TIMEPOINTS])
elseif prr_enforcement_timescale[prr] == "peak_load"
    append!(PRR_TIMEPOINTS, [(prr, t) for t in get_peak_timepoints(prr)])
else
    error("Unsupported planning reserve enforcement timescale $(prr_enforcement_timescale[prr]) for $(prr)")
end
end
return PRR_TIMEPOINTS
end

PRR_TIMEPOINTS = PRR_TIMEPOINTS_init()

gen_can_provide_cap_reserves = Dict(a => true for a in GENERATION_PROJECTS)

function gen_capacity_value_default(g, t, variable_availability=true)
if gen_can_provide_cap_reserves[g] == false
return 0.0
elseif g in HYDRO_GENS
    ts = tp_ts[t]
    return hydro_4h_capacity_factor(
        hydro_avg_flow_per_mw[(g, ts)],
        hydro_min_flow_per_mw[(g, ts)],
        ts_num_tps[ts],
        gen_availability[g],
    )
elseif g in VARIABLE_GEN_SET
    if variable_availability == true
        return gen_availability[g] * min(1.0, gen_max_capacity_factor[g, t])
    else
        return 0
    end
else
return gen_availability[g]
end
end

function accredited_non_storage_capacity(g, t)
    availability_factor = gen_capacity_value_default(g, t)
    ccs_energy_load = gen_ccs_energy_load[(gen_tech[g], tp_period[t])]
    return accredited_capacity_after_ccs(
        availability_factor,
        GenCapacityNOCCSInTP[(g, t)],
        GenCapacityCCSInTP[(g, t)],
        ccs_energy_load,
    )
end

function zones_for_prr(prr)
return PRR_ZONE_LOOKUP[prr]
end

PRR_GENS_IN_PERIOD = Dict((prr,p) => [g for z in zones_for_prr(prr)
    for g in GENS_IN_ZONE_PERIOD[(z,p)] if gen_can_provide_cap_reserves[g]]
    for prr in PLANNING_RESERVE_REQUIREMENTS for p in PERIODS)

function AvailableReserveCapacity_rule(prr, t)
reserve_cap = 0.0
for g in PRR_GENS_IN_PERIOD[(prr,tp_period[t])]
if g in STORAGE_GEN_SET
    reserve_cap += DispatchGen[(g, t)] - ChargeStorage[(g, t)]
elseif gen_is_distributed[g]
    continue
else
    reserve_cap += accredited_non_storage_capacity(g, t)
end
end
return reserve_cap
end

@expression(mod, AvailableReserveCapacity[(prr, t) in PRR_TIMEPOINTS], AvailableReserveCapacity_rule(prr, t))
function CapacityRequirements_rule(prr, t)
ZONES = zones_for_prr(prr)
return sum((1 + prr_cap_reserve_margin[prr]) * (WithdrawFromCentralGrid[(z, t)] + chemical_import_reference[(z, t)] + chemical_import_uplift[(z, t)])
for z in ZONES)
end

@expression(mod, CapacityRequirements[(prr, t) in PRR_TIMEPOINTS], CapacityRequirements_rule(prr, t))
finish_phase("fuel and reserve model")

# ---------------------------------------------
# 15 transmission line construction
# ---------------------------------------------
trans_capital_cost_per_mw_km = df_trans_params.trans_capital_cost_per_mw_km[1]
trans_lifetime_yrs = df_trans_params.trans_lifetime_yrs[1]
trans_fixed_om_fraction = df_trans_params.trans_fixed_om_fraction[1]
TRANSMISSION_LINES = df_transmission_lines.TRANSMISSION_LINE
trans_lz1 = Dict(a => df_transmission_lines.trans_lz1[i] for (i, a) in enumerate(TRANSMISSION_LINES))
trans_lz2 = Dict(a => df_transmission_lines.trans_lz2[i] for (i, a) in enumerate(TRANSMISSION_LINES))
trans_dbid = Dict(a => df_transmission_lines.trans_dbid[i] for (i, a) in enumerate(TRANSMISSION_LINES))
trans_length_km = Dict(a => df_transmission_lines.trans_length_km[i] for (i, a) in enumerate(TRANSMISSION_LINES))
trans_efficiency = Dict(a => df_transmission_lines.trans_efficiency[i] for (i, a) in enumerate(TRANSMISSION_LINES))
existing_trans_cap = Dict(a => df_transmission_lines.existing_trans_cap[i] for (i, a) in enumerate(TRANSMISSION_LINES))
trans_new_build_allowed = Dict(a => df_transmission_lines.trans_new_build_allowed[i] for (i, a) in enumerate(TRANSMISSION_LINES))
trans_new_build_cap = Dict(a => df_transmission_lines.trans_new_build_cap[i] for (i, a) in enumerate(TRANSMISSION_LINES))
trans_capital_cost_per_mw = Dict(a => df_transmission_lines.trans_capital_cost_per_mw[i] for (i, a) in enumerate(TRANSMISSION_LINES))
BUILDABLE_TX = [tx for tx in TRANSMISSION_LINES if trans_new_build_allowed[tx] == true]
TRANS_BLD_YRS = [(tx, p) for tx in BUILDABLE_TX for p in PERIODS]

@variable(mod, BuildTx[(tx, p) in TRANS_BLD_YRS] >= 0)
build_trans_limit_mw = Dict(a => df_build_tx_limits.build_trans_limit_mw[i] for (i, a) in enumerate(PERIODS))
@constraint(mod, Kept_BuildTx[p in PERIODS], sum(BuildTx[(tx, p)] for tx in BUILDABLE_TX) <= build_trans_limit_mw[p])
# A non-buildable line has no BuildTx entries. Use a lazy branch: ifelse
# evaluates both branches and would index those absent variables.
@expression(mod, TxCapacityNameplate[tx in TRANSMISSION_LINES, period in PERIODS], trans_new_build_allowed[tx] ? sum(BuildTx[(tx, bld_yr)] for bld_yr in PERIODS if bld_yr <= period) + existing_trans_cap[tx] : existing_trans_cap[tx])
@constraint(mod, Kept_TxCapacityCap[(tx, period) in TRANS_BLD_YRS], sum(BuildTx[(tx, bld_yr)] for bld_yr in PERIODS if bld_yr <= period) <= trans_new_build_cap[tx])
trans_derating_factor = Dict(a => 1.0 for a in TRANSMISSION_LINES)
@expression(mod, TxCapacityNameplateAvailable[tx in TRANSMISSION_LINES, period in PERIODS], (TxCapacityNameplate[tx, period] * trans_derating_factor[tx]))
trans_terrain_multiplier = Dict(a => 1.0 for a in TRANSMISSION_LINES)
trans_cost_annual = Dict(tx => (trans_capital_cost_per_mw[tx] * trans_terrain_multiplier[tx] * (crf(interest_rate, trans_lifetime_yrs) + trans_fixed_om_fraction)) for tx in TRANSMISSION_LINES)
@expression(mod, TxFixedCosts[p in PERIODS], sum(TxCapacityNameplate[tx, p] * trans_cost_annual[tx] for tx in TRANSMISSION_LINES))

function init_DIRECTIONAL_TX()
tx_dir = []
for tx in TRANSMISSION_LINES
push!(tx_dir, (trans_lz1[tx], trans_lz2[tx]))
push!(tx_dir, (trans_lz2[tx], trans_lz1[tx]))
end
return tx_dir
end
DIRECTIONAL_TX = init_DIRECTIONAL_TX()

TX_CONNECTIONS_TO_ZONE = Dict(lz => [z for z in LOAD_ZONES if (z, lz) in DIRECTIONAL_TX] for lz in LOAD_ZONES)

function init_trans_d_line(zone_from, zone_to)
for tx in TRANSMISSION_LINES
if ((trans_lz1[tx] == zone_from) & (trans_lz2[tx] == zone_to)) | (
    (trans_lz2[tx] == zone_from) & (trans_lz1[tx] == zone_to))
    return tx
end
end
end
trans_d_line = Dict((zone_from, zone_to) => init_trans_d_line(zone_from, zone_to) for (zone_from, zone_to) in DIRECTIONAL_TX)



# ---------------------------------------------
# 16 dispatch of transmission lines
# ---------------------------------------------
TRANS_TIMEPOINTS = [(zone_from, zone_to, t) for (zone_from, zone_to) in DIRECTIONAL_TX for t in TIMEPOINTS]

@variable(mod, DispatchTx[(zone_from, zone_to, t) in TRANS_TIMEPOINTS] >= 0)

@constraint(mod, Maximum_DispatchTx[(zone_from, zone_to, tp) in TRANS_TIMEPOINTS], DispatchTx[(zone_from, zone_to, tp)] <= TxCapacityNameplateAvailable[trans_d_line[zone_from, zone_to], tp_period[tp]])

@expression(mod, TxPowerSent[(zone_from, zone_to, tp) in TRANS_TIMEPOINTS], DispatchTx[(zone_from, zone_to, tp)])

@expression(mod, TxPowerReceived[(zone_from, zone_to, tp) in TRANS_TIMEPOINTS], DispatchTx[(zone_from, zone_to, tp)] * trans_efficiency[trans_d_line[zone_from, zone_to]])

function TXPowerNet_calculation(z, tp)
return sum(TxPowerReceived[(zone_from, z, tp)] for zone_from in TX_CONNECTIONS_TO_ZONE[z]) - sum(TxPowerSent[(z, zone_to, tp)] for zone_to in TX_CONNECTIONS_TO_ZONE[z])
end
@expression(mod, TXPowerNet[z in LOAD_ZONES, tp in TIMEPOINTS], TXPowerNet_calculation(z, tp))


# =========================================================
# 16.b Monthly directional transmission-energy baseline
# POWER_ONLY determines monthly energy sent in each direction. All coupled
# scenarios retain this monthly transmission baseline.
# The constraint is divided by represented monthly hours for better scaling;
# it is algebraically identical to equality in MWh.
# =========================================================
baseline_sent_monthly = Dict{Tuple{String, String, Int, Int}, Float64}()
if monthly_tx_lock_active
    baseline_sent_path = joinpath(baseline_dir, "tx_sent_mwh_monthly.csv")
    isfile(baseline_sent_path) || error(
        "Missing POWER_ONLY monthly transmission baseline: $(baseline_sent_path)"
    )
    df_sent0 = CSV.read(baseline_sent_path, DataFrames.DataFrame, header=1)
    required_cols = ["period", "month", "zone_from", "zone_to", "SentMWh"]
    for column in required_cols
        column in names(df_sent0) || error(
            "Baseline tx_sent_mwh_monthly.csv is missing $(column); found $(names(df_sent0))"
        )
    end
    for row in eachrow(df_sent0)
        key = (String(row.zone_from), String(row.zone_to), Int(row.period), Int(row.month))
        haskey(baseline_sent_monthly, key) && error("Duplicate monthly transmission baseline key: $(key)")
        value = Float64(row.SentMWh)
        isfinite(value) || error("Non-finite monthly transmission baseline at $(key)")
        baseline_sent_monthly[key] = value
    end
    expected_keys = Set(
        (String(zf), String(zt), Int(p), Int(m))
        for (zf, zt) in DIRECTIONAL_TX for p in PERIODS for m in MONTHS
    )
    actual_keys = Set(keys(baseline_sent_monthly))
    missing_keys = collect(setdiff(expected_keys, actual_keys))
    extra_keys = collect(setdiff(actual_keys, expected_keys))
    isempty(missing_keys) || error(
        "Monthly transmission baseline is missing required keys; examples: $(missing_keys[1:min(length(missing_keys), 20)])"
    )
    isempty(extra_keys) || error(
        "Monthly transmission baseline has keys outside the current model; examples: $(extra_keys[1:min(length(extra_keys), 20)])"
    )

    @constraint(mod,
        Fix_Bilateral_Monthly_SentMWh[(zone_from, zone_to) in DIRECTIONAL_TX, p in PERIODS, m in MONTHS],
        sum(DispatchTx[(zone_from, zone_to, t)] * tp_weight_in_year[t]
            for t in TPS_IN_PERIOD_MONTH[p, m]) / monthly_hours_in_year[p, m]
        == baseline_sent_monthly[(String(zone_from), String(zone_to), Int(p), Int(m))] /
           monthly_hours_in_year[p, m]
    )
    println("Applied the POWER_ONLY monthly transmission baseline from ", baseline_sent_path)
else
    println("POWER_ONLY determines monthly transmission in each direction.")
end




# ---------------------------------------------
# 17 carbon policies
# ---------------------------------------------
carbon_cap_tco2_per_yr = Dict(a => df_carbon_policies.carbon_cap_tco2_per_yr[i] for (i, a) in enumerate(PERIODS))
carbon_cost_dollar_per_tco2 = Dict(a => df_carbon_policies.carbon_cost_dollar_per_tco2[i] for (i, a) in enumerate(PERIODS))
@constraint(mod, Enforce_Carbon_Cap[p in PERIODS], AnnualEmissions[p] <= carbon_cap_tco2_per_yr[p])
@expression(mod, EmissionCosts[p in PERIODS], AnnualEmissions[p] * carbon_cost_dollar_per_tco2[p])

# ---------------------------------------------
# 18 technology planning or limits
# ---------------------------------------------
TOTAL_CAPACITY_LIMIT_INDEX = [(e, p) for (e, p) in eachrow(Array(df_total_capacity_limits[!, [:energy_sources, :period]]))]

total_capacity_limit_mw = Dict(
    (row.energy_sources, row.period) => Float64(row.total_capacity_limit_mw)
    for row in eachrow(df_total_capacity_limits)
)
length(total_capacity_limit_mw) == nrow(df_total_capacity_limits) ||
    error("total_capacity_limits.csv contains duplicate energy-source/period keys")

@expression(mod, TotalCapByEnergySource[(e, p) in TOTAL_CAPACITY_LIMIT_INDEX], sum(GenCapacity[g, p] for g in GENS_BY_ENERGY_SOURCE[e]))

@constraint(mod, Enforce_Total_Capacity_Limit[(e, p) in TOTAL_CAPACITY_LIMIT_INDEX], TotalCapByEnergySource[(e, p)] <= total_capacity_limit_mw[(e, p)])

CAPACITY_PLAN_INDEX = [(tc, r, p) for (tc, r, p) in eachrow(Array(df_capacity_plans[!, [:gen_tech, :load_zones, :period]]))]
capacity_plan_mw = Dict(
    (row.gen_tech, row.load_zones, row.period) => Float64(row.planned_capacity_mw)
    for row in eachrow(df_capacity_plans)
)
length(capacity_plan_mw) == nrow(df_capacity_plans) ||
    error("capacity_plans.csv contains duplicate technology/zone/period keys")
@expression(mod, CapByTech[(tc, r, p) in CAPACITY_PLAN_INDEX], sum(GenCapacity[g, p] for g in GENS_BY_TECHNOLOGY[tc] if g in GENS_IN_ZONE[r]))
@constraint(mod, Enforce_Capacity_Plan[(tc, r, p) in CAPACITY_PLAN_INDEX], CapByTech[(tc, r, p)] >= capacity_plan_mw[(tc, r, p)])

# ---------------------------------------------
# 19 capacity factor policy on coal power
# ---------------------------------------------
@constraint(mod, Enforce_Capacity_Factor_Limits[(g, p) in GEN_PERIODS; (g in GENS_IN_PERIOD[p]) & (gen_energy_source[g] == "Coal")], sum(DispatchGen[(g, t)] * tp_weight_in_year[t] for t in TPS_FOR_GEN_IN_PERIOD[(g, p)]) >= hours_per_year * min_capacity_factor * GenCapacity[g, p])

# ---------------------------------------------
# 20 partial equilibrium of province-level electricity supply-demand both distribution and central
# ---------------------------------------------
@expression(mod, Zone_Power_Injections[(z, t) in ZONE_TIMEPOINTS], ZoneTotalCentralDispatch[z, t] + TXPowerNet[z, t] + chemical_export_actual[(z, t)])

@expression(mod, Zone_Power_Withdrawals[(z, t) in ZONE_TIMEPOINTS], WithdrawFromCentralGrid[(z,t)] + chemical_import_actual[(z,t)] + StorageNetCharge[z,t])

@constraint(mod, Zone_Energy_Balance[(z, t) in ZONE_TIMEPOINTS], Zone_Power_Injections[(z, t)] == Zone_Power_Withdrawals[(z, t)])

# The distributed-grid equality was substituted analytically above.

# Credit net imports and debit net exports at the same reserve factor.
# The default factor is 0.8.
@constraint(mod, Enforce_Planning_Reserve_Margin[(prr, t) in PRR_TIMEPOINTS],
    AvailableReserveCapacity[(prr, t)] +
    sum(industrial_capacity_credit[(z, t)] for z in zones_for_prr(prr)) +
    prr_tx_firm_factor * sum(TXPowerNet[z,t] for z in zones_for_prr(prr)) >=
    CapacityRequirements[(prr, t)])

# ---------------------------------------------
# 21. Discounted system cost
# ---------------------------------------------
function uniform_series_to_present_value(ir, t)
return ir == 0 ? t : (1 - (1 + ir) ^ (-t)) / ir
end 

function future_to_present_value(ir, t)
return (1 + ir) ^ (-t)
end

# Discount each represented calendar year explicitly. This is required when
# investment periods have unequal lengths.
bring_annual_costs_to_base_year = Dict(
    p => sum((1 + discount_rate) ^ (-(y - base_financial_year)) for y in period_start[p]:period_end[p])
    for p in PERIODS
)

bring_timepoint_costs_to_base_year = Dict(t => (bring_annual_costs_to_base_year[tp_period[t]] * tp_weight_in_year[t]) for t in TIMEPOINTS)

function calc_tp_costs_in_period(t)
return (GenVariableOMCostsInTP[t] + CCSVariableOMCostsInTP[t]
+ Total_StartupGenCapacity_OM_Costs[t]) * tp_weight_in_year[t]
end

function calc_annual_costs_in_period(p)
return TotalGenFixedCosts[p] + StorageEnergyFixedCost[p] + FuelCostsPerPeriod[p] + TxFixedCosts[p] + LocalTDFixedCosts[p] + EmissionCosts[p]
end

function calc_sys_costs_per_period(p)
return (calc_annual_costs_in_period(p) + sum(calc_tp_costs_in_period(t) for t in TPS_IN_PERIOD[p])) * bring_annual_costs_to_base_year[p]
end

@expression(mod, SystemCostPerPeriod[p in PERIODS], calc_sys_costs_per_period(p))
@expression(mod, SystemCost, sum(SystemCostPerPeriod[p] for p in PERIODS))
@objective(mod, Min, SystemCost)
println("Finish to read objective and constraints")
println(
    "FORMULATION | full-year-4h-v4-hydro-water-ccs-net-capacity",
    " | GEN_TPS=", length(GEN_TPS),
    " | CCS dispatch variables=", length(CCS_GEN_TPS),
    " | commitment timepoints=", length(COMMIT_GEN_TPS),
    " | explicit spinning-reserve variables=", length(EXPLICIT_SPINNING_RESERVE_GEN_TPS),
    " | storage timepoints=", length(STORAGE_GEN_TPS),
    " | transmission timepoints=", length(TRANS_TIMEPOINTS),
    " | PRR transmission firm factor=", prr_tx_firm_factor,
)
finish_phase("transmission, policy, balance, and objective model")

# ---------------------------------------------
# solve the model and export the results
# ---------------------------------------------
# LP solver settings
# Parallelism
allocated_threads = try
    max(1, parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "20")))
catch
    20
end
solver_threads = try
    clamp(parse(Int, get(ENV, "CRAFT_GUROBI_THREADS", string(min(allocated_threads, 32)))), 1, allocated_threads)
catch
    min(allocated_threads, 32)
end
println("Gurobi threads: ", solver_threads, " (allocated: ", allocated_threads, ")")
set_optimizer_attribute(mod, "Threads", solver_threads)

# Barrier method for the linear programme
set_optimizer_attribute(mod, "Method", 2)

# Disable crossover
set_optimizer_attribute(mod, "Crossover", 0)

# Barrier convergence tolerance
set_optimizer_attribute(mod, "BarConvTol", 0.001)

# Barrier iteration limit
set_optimizer_attribute(mod, "BarIterLimit", 1000)

# Presolve
set_optimizer_attribute(mod, "Presolve", parse(Int, get(ENV, "CRAFT_PRESOLVE", "2")))
set_optimizer_attribute(mod, "Aggregate", parse(Int, get(ENV, "CRAFT_AGGREGATE", "0")))

# LP sparsification and scaling
set_optimizer_attribute(mod, "PreSparsify", 2)
set_optimizer_attribute(mod, "ScaleFlag", parse(Int, get(ENV, "CRAFT_SCALE_FLAG", "2")))

# Numerical stability
set_optimizer_attribute(mod, "NumericFocus", parse(Int, get(ENV, "CRAFT_NUMERIC_FOCUS", "3")))

# Homogeneous barrier
set_optimizer_attribute(mod, "BarHomogeneous", parse(Int, get(ENV, "CRAFT_BAR_HOMOGENEOUS", "0")))





println("Model variables before Gurobi presolve: ", num_variables(mod))
println("This formulation is an LP (binary minimum-build variables remain disabled).")
finish_phase("solver configuration")
optimize!(mod)
println("Finish to solve the model")
finish_phase("Gurobi optimization")
println("Termination status: ", termination_status(mod))
println("Primal status: ", primal_status(mod))
has_values(mod) || error("Optimization finished without a primal solution; outputs were not written")
has_duals(mod) || error("Optimization finished without dual values; electricity and carbon prices cannot be exported")

# ---------------------------------------------
# post-solve treat and export of results
# ---------------------------------------------
# 1. BuildGen.csv
val_BuildGen = value.(BuildGen)
df_BuildGen = DataFrame(:GENERATION_PROJECT => [g for (g, p) in GEN_BLD_YRS], :province =>[gen_load_zone[g] for (g, p) in GEN_BLD_YRS], :energy_source => [gen_energy_source[g] for (g, p) in GEN_BLD_YRS], :technology => [gen_tech[g] for (g, p) in GEN_BLD_YRS], :build_year => [p for (g, p) in GEN_BLD_YRS], :BuildGen => [val_BuildGen[(g, p)] for (g, p) in GEN_BLD_YRS])

# 2. BuildStorageEnergy.CSV
val_BuildStorageEnergy = value.(BuildStorageEnergy)
df_BuildStorageEnergy = DataFrame(:GENERATION_PROJECT => [g for (g, p) in STORAGE_GEN_BLD_YRS], :province =>[gen_load_zone[g] for (g, p) in STORAGE_GEN_BLD_YRS], :energy_source => [gen_energy_source[g] for (g, p) in STORAGE_GEN_BLD_YRS], :technology => [gen_tech[g] for (g, p) in STORAGE_GEN_BLD_YRS], :build_year => [p for (g, p) in STORAGE_GEN_BLD_YRS], :BuildStorageEnergy => [val_BuildStorageEnergy[(g, p)] for (g, p) in STORAGE_GEN_BLD_YRS])

# 3a. BuildTx.csv
val_BuildTx = value.(BuildTx)
df_BuildTx = DataFrame(:TRANSMISSION_LINE => [tx for (tx, p) in TRANS_BLD_YRS], :build_year => [p for (tx, p) in TRANS_BLD_YRS], :BuildTx => [val_BuildTx[(tx, p)] for (tx, p) in TRANS_BLD_YRS])
# 3b. TxCapacityNameplate.csv (available inter-provincial line capacity by period)
val_TxCapNameplate = value.(TxCapacityNameplate)
val_TxCapAvailable = value.(TxCapacityNameplateAvailable)
df_TxCapacityNameplate = DataFrame(
    :TRANSMISSION_LINE => [tx for tx in TRANSMISSION_LINES for p in PERIODS],
    :lz1 => [trans_lz1[tx] for tx in TRANSMISSION_LINES for p in PERIODS],
    :lz2 => [trans_lz2[tx] for tx in TRANSMISSION_LINES for p in PERIODS],
    :period => [p for tx in TRANSMISSION_LINES for p in PERIODS],
    :TxCapacityNameplate_MW => [val_TxCapNameplate[tx, p] for tx in TRANSMISSION_LINES for p in PERIODS],
    :TxCapacityAvailable_MW => [val_TxCapAvailable[tx, p] for tx in TRANSMISSION_LINES for p in PERIODS],
)




# 4.CCSGEN and NewCCSGEN.csv
val_CCSGEN = value.(CCSGEN)
val_RetireGEN = value.(RetireGEN)
df_CCSGEN = DataFrame(:GENERATION_PROJECT => [g for (g, p, inst_yr) in GEN_BLD_INST_YRS], :build_year => [p for (g, p, inst_yr) in GEN_BLD_INST_YRS], :install_year => [inst_yr for (g, p, inst_yr) in GEN_BLD_INST_YRS], :CCSGEN => [val_CCSGEN[a] for a in GEN_BLD_INST_YRS], :RetireGEN => [val_RetireGEN[a] for a in GEN_BLD_INST_YRS])

val_NewCCSGEN = value.(NewCCSGEN)
df_NewCCSGEN = DataFrame(:GENERATION_PROJECT => [g for (g, p, inst_yr) in GEN_BLD_INST_YRS], :build_year => [p for (g, p, inst_yr) in GEN_BLD_INST_YRS], :install_year => [inst_yr for (g, p, inst_yr) in GEN_BLD_INST_YRS], :NewCCSGEN => [val_NewCCSGEN[(g, p, inst_yr)] for (g, p, inst_yr) in GEN_BLD_INST_YRS])

# 4b. Monthly and annual directional transmission sent energy (MWh)
# Aggregate after optimisation to keep the POWER_ONLY model unconstrained
# by a monthly transfer schedule.
val_DispatchTx = values_view(DispatchTx)
tx_monthly_rows = NamedTuple[]
for p in PERIODS, m in MONTHS, (zf, zt) in DIRECTIONAL_TX
    sent_mwh = sum(val_DispatchTx[(zf, zt, t)] * tp_weight_in_year[t]
        for t in TPS_IN_PERIOD_MONTH[p, m])
    # Barrier without crossover may return tiny negative bound residuals.
    # Transmission energy is physically nonnegative; do not preserve those
    # numerical artifacts as an infeasible exact baseline for later scenarios.
    sent_mwh = max(0.0, sent_mwh)
    push!(tx_monthly_rows, (
        period=Int(p), month=Int(m), zone_from=String(zf), zone_to=String(zt),
        SentMWh=sent_mwh,
    ))
end
df_tx_sent_mwh_monthly = DataFrame(tx_monthly_rows)
df_tx_sent_mwh_annual = combine(
    groupby(df_tx_sent_mwh_monthly, [:period, :zone_from, :zone_to]),
    :SentMWh => sum => :SentMWh,
)
df_tx_sent_mwh_monthly_check = nothing
if monthly_tx_lock_active
    df_tx_sent_mwh_monthly_check = DataFrame(
        :period => df_tx_sent_mwh_monthly.period,
        :month => df_tx_sent_mwh_monthly.month,
        :zone_from => df_tx_sent_mwh_monthly.zone_from,
        :zone_to => df_tx_sent_mwh_monthly.zone_to,
        :baseline_SentMWh => [baseline_sent_monthly[(row.zone_from, row.zone_to, row.period, row.month)]
            for row in eachrow(df_tx_sent_mwh_monthly)],
        :actual_SentMWh => df_tx_sent_mwh_monthly.SentMWh,
    )
    df_tx_sent_mwh_monthly_check.difference_MWh =
        df_tx_sent_mwh_monthly_check.actual_SentMWh .-
        df_tx_sent_mwh_monthly_check.baseline_SentMWh
end



# 2. dispatch.csv
val_DispatchGen = values_view(DispatchGen)
val_DispatchUpperLimit = values_view(DispatchUpperLimit)
val_DispatchGenCCS = values_view(DispatchGenCCS)
val_DispatchGenNOCCS = values_view(DispatchGenNOCCS)
val_GenFuelUseRateCCS = values_view(GenFuelUseRateCCS)
val_GenFuelUseRate = values_view(GenFuelUseRate)
val_DispatchEmissions = values_view(DispatchEmissions)
val_GenCapacity = value.(GenCapacity)
val_GenCapacityCCS = value.(GenCapacityCCS)
val_GenCapacityNOCCS = value.(GenCapacityNOCCS)
val_GenCapitalCosts = value.(GenCapitalCosts)
val_GenFixedOMCosts_CCS = value.(GenFixedOMCosts_CCS)
val_GenFixedOMCosts_NOCCS = value.(GenFixedOMCosts_NOCCS)

function get_GenFixedOMCosts(g, p)
    if g in CCS_GENS
        return val_GenFixedOMCosts_CCS[g, p]
    elseif g in NOCCS_GENS
        return val_GenFixedOMCosts_NOCCS[g, p]
    else
        return 0
    end
end

val_CCSFixedCosts = value.(CCSFixedCosts)
val_ChargeStorage = values_view(ChargeStorage)
val_StorageEnergyCapacity = value.(StorageEnergyCapacity)
val_StorageEnergyCapitalCost = value.(StorageEnergyCapitalCost)
val_StartupGenCapacity = values_view(StartupGenCapacity)
AverageFuelCosts = value.(RFM_ANNUAL_COSTS) ./ (value.(FuelConsumptionInMarket) .+ 0.001)

startup_capacity_value(g, t) = g in COMMIT_GENS ? val_StartupGenCapacity[(g, t)] : 0.0

function make_dispatch_dataframe(gen_tps)
return DataFrame(
:generation_project => [g for (g, t) in gen_tps],
:gen_dbid => [gen_dbid[g] for (g, t) in gen_tps],
:gen_tech => [gen_tech[g] for (g, t) in gen_tps],
:gen_load_zone => [gen_load_zone[g] for (g, t) in gen_tps],
:gen_energy_source => [gen_energy_source[g] for (g, t) in gen_tps],
:timestamp => [tp_timestamp[t] for (g, t) in gen_tps],
:tp_weight_in_year_hrs => [tp_weight_in_year[t] for (g, t) in gen_tps],
:period => [tp_period[t] for (g, t) in gen_tps],
:DispatchGen_MW => [val_DispatchGen[(g, t)] for (g, t) in gen_tps],
:DispatchGenCCS_MW => [val_DispatchGenCCS[(g, t)] for (g, t) in gen_tps],
:DispatchGenNOCCS_MW => [val_DispatchGenNOCCS[(g, t)] for (g, t) in gen_tps],
:Energy_GWh_typical_yr => [val_DispatchGen[(g, t)] * tp_weight_in_year[t] / 1000 for (g, t) in gen_tps],
:EnergyCCS_GWh_typical_yr => [val_DispatchGenCCS[(g, t)] * tp_weight_in_year[t] / 1000 for (g, t) in gen_tps],
:EnergyNOCCS_GWh_typical_yr => [val_DispatchGenNOCCS[(g, t)] * tp_weight_in_year[t] / 1000 for (g, t) in gen_tps],
:StorageEnergyCapacity_GWh => [((g, t) in STORAGE_GEN_TPS_SET) ? (val_StorageEnergyCapacity[g, tp_period[t]]) / 1000 : NaN for (g, t) in gen_tps],
:GenVariableCost_per_yr => [(gen_uses_fuel[g] == true) ? (val_DispatchGenNOCCS[(g, t)] * gen_variable_om[g] + val_DispatchGenCCS[(g, t)] * gen_variable_om[g]) * tp_weight_in_year[t] : (val_DispatchGenNOCCS[(g, t)] * gen_variable_om[g] * tp_weight_in_year[t]) for (g, t) in gen_tps],
:CCSVariableCost_per_yr => [(g in CCS_GENS) ? (val_DispatchGenCCS[(g, t)] * ccs_variable_om[g] + sum(val_GenFuelUseRateCCS[(g, t, f)] * f_co2_intensity[f] * gen_ccs_capture_efficiency[g]  * (ccs_storage_cost[g] + ccs_transport_cost[g]) for f in FUELS_FOR_GEN[g])) * tp_weight_in_year[t] : 0 for (g, t) in gen_tps],
:DispatchEmissions_tCO2_per_typical_yr => [(gen_uses_fuel[g] == true) ? sum(val_DispatchEmissions[(g, t, f)] * tp_weight_in_year[t] for f in FUELS_FOR_GEN[g]) : 0 for (g, t) in gen_tps],
:EmissionCosts_per_typical_yr => [(gen_uses_fuel[g] == true) ? sum(val_DispatchEmissions[(g, t, f)] * tp_weight_in_year[t] * carbon_cost_dollar_per_tco2[tp_period[t]] for f in FUELS_FOR_GEN[g]) : 0 for (g, t) in gen_tps],
:GenFuelCost_per_yr => [(gen_uses_fuel[g] == true) ? sum(val_GenFuelUseRate[(g, t, f)] * AverageFuelCosts[zone_fuel_rfm[gen_load_zone[g], f], tp_period[t]] * tp_weight_in_year[t] for f in FUELS_FOR_GEN[g]) : 0 for (g, t) in gen_tps],
:StartupGenCapacity_OM_Costs_per_yr => [gen_startup_om[g] * startup_capacity_value(g, t) / tp_duration_hrs[t] * tp_weight_in_year[t] for (g, t) in gen_tps],
:GenCapacity_MW => [val_GenCapacity[g, tp_period[t]] for (g, t) in gen_tps],
:GenCapacityCCS_MW => [val_GenCapacityCCS[g, tp_period[t]] for (g, t) in gen_tps],
:GenCapacityNOCCS_MW => [val_GenCapacityNOCCS[g, tp_period[t]] for (g, t) in gen_tps],
:GenCapitalCosts => [val_GenCapitalCosts[g, tp_period[t]] for (g, t) in gen_tps],
:GenFixedOMCosts => [get_GenFixedOMCosts(g, tp_period[t]) for (g, t) in gen_tps],
:CCSFixedCosts => [(g in CCS_GENS) ? val_CCSFixedCosts[g, tp_period[t]] : 0 for (g, t) in gen_tps],
:ChargeStorage_MW => [((g, t) in STORAGE_GEN_TPS_SET) ? (-1.0 * val_ChargeStorage[(g, t)]) : NaN for (g, t) in gen_tps],
:Store_GWh_typical_yr => [((g, t) in STORAGE_GEN_TPS_SET) ? (val_ChargeStorage[(g, t)] * tp_weight_in_year[t] / 1000) : NaN for (g, t) in gen_tps],
:StorageEnergyCapitalCost => [((g, t) in STORAGE_GEN_TPS_SET) ? val_StorageEnergyCapitalCost[g, tp_period[t]] : NaN for (g, t) in gen_tps],
:Discharge_GWh_typical_yr => [((g, t) in STORAGE_GEN_TPS_SET) ? (val_DispatchGen[(g, t)] * tp_weight_in_year[t] / 1000) : NaN for (g, t) in gen_tps],
:is_storage => [((g, t) in STORAGE_GEN_TPS_SET) for (g, t) in gen_tps],
)
end

partition_timeseries_outputs = length(TIMEPOINTS) > 2000
df_dispatch_full = partition_timeseries_outputs ? nothing : make_dispatch_dataframe(GEN_TPS)





#3. load_balance
val_ZoneTotalCentralDispatch = values_view(ZoneTotalCentralDispatch)
val_TXPowerNet = values_view(TXPowerNet)
val_WithdrawFromCentralGrid = WithdrawFromCentralGrid
val_StorageNetCharge = values_view(StorageNetCharge)
val_ElectricityPrice_Raw = duals_view(Zone_Energy_Balance)
val_ElectricityPrice = Dict(
    (z, t) => val_ElectricityPrice_Raw[(z, t)] /
              (tp_weight_in_year[t] * bring_annual_costs_to_base_year[tp_period[t]])
    for (z, t) in ZONE_TIMEPOINTS
)

function make_load_balance_dataframe(zone_timepoints)
return DataFrame(
:load_zone => [z for (z, t) in zone_timepoints],
:timestamp => [tp_timestamp[t] for (z, t) in zone_timepoints],
:ZoneTotalCentralDispatch => [val_ZoneTotalCentralDispatch[z, t] for (z, t) in zone_timepoints],
:TXPowerNet => [val_TXPowerNet[z, t] for (z, t) in zone_timepoints],
:WithdrawFromCentralGrid => [val_WithdrawFromCentralGrid[(z, t)] + chemical_import_actual[(z, t)] for (z, t) in zone_timepoints],
:BaseWithdrawFromCentralGrid => [val_WithdrawFromCentralGrid[(z, t)] for (z, t) in zone_timepoints],
:ChemicalImportActual_MW => [chemical_import_actual[(z, t)] for (z, t) in zone_timepoints],
:ChemicalExportActual_MW => [chemical_export_actual[(z, t)] for (z, t) in zone_timepoints],
:ChemicalReferenceNet_MW => [chemical_net_reference[(z, t)] for (z, t) in zone_timepoints],
:StorageNetCharge => [val_StorageNetCharge[z, t] for (z, t) in zone_timepoints],
:ElectricityPrice => [val_ElectricityPrice[(z, t)] for (z, t) in zone_timepoints],
)
end
df_load_balance = partition_timeseries_outputs ? nothing : make_load_balance_dataframe(ZONE_TIMEPOINTS)

#4. transmission line dispatch
function make_dispatch_tx_dataframe(trans_timepoints)
return DataFrame(
:zone_from => [zone_from for (zone_from, zone_to, t) in trans_timepoints],
:zone_to => [zone_to for (zone_from, zone_to, t) in trans_timepoints],
:timestamp => [tp_timestamp[t] for (zone_from, zone_to, t) in trans_timepoints],
:DispatchTx => [val_DispatchTx[(zone_from, zone_to, t)] for (zone_from, zone_to, t) in trans_timepoints],
)
end
df_DispatchTx = partition_timeseries_outputs ? nothing : make_dispatch_tx_dataframe(TRANS_TIMEPOINTS)

# =========================================================
# VRE curtailment outputs (upper limit - dispatch)
# Wind: onshore/offshore; Solar: central/distributed
# Outputs:
#   1) vre_curtailment_tp.csv  (province, period, timepoint)
#   2) vre_curtailment_annual.csv (province, period, annual MWh)
# =========================================================

# --- helper: classify variable renewable generator into 4 buckets ---
function vre_bucket(g)
    tech = lowercase(String(gen_tech[g]))
    source = lowercase(String(gen_energy_source[g]))
    name = lowercase(String(g))

    is_wind = occursin("wind", tech) || occursin("wind", source) || occursin("wind", name)
    is_solar = occursin("solar", tech) || occursin("pv", tech) ||
               occursin("solar", source) || occursin("pv", source) ||
               occursin("solar", name) || occursin("pv", name)

    if is_wind
        return (occursin("offshore", tech) || occursin("offshore", name)) ?
               "Wind_Offshore" : "Wind_Onshore"
    elseif is_solar
        return (occursin("distributed", tech) || occursin("distributed", name)) ?
               "Solar_Distributed" : "Solar_Utility"
    end
    return nothing
end

# --- build per-timepoint curtailment records for the 4 buckets ---
rows_tp = Vector{NamedTuple}()

for (g, t) in VARIABLE_GEN_TPS
    b = vre_bucket(g)
    if b === nothing
        continue
    end

    # curtailment in MW at timepoint (upper - dispatch), clamp small negatives
    cur_mw = val_DispatchUpperLimit[(g, t)] - val_DispatchGen[(g, t)]
    if cur_mw < 0
        # numerical tolerance
        cur_mw = cur_mw > -1e-6 ? 0.0 : cur_mw
    end
    cur_mw = max(0.0, cur_mw)

    push!(rows_tp, (
        province = gen_load_zone[g],
        period = tp_period[t],
        timepoint_id = t,
        timestamp = tp_timestamp[t],
        vre_type = b,
        generation_project = g,
        Curtailment_MW = cur_mw,
        tp_weight_in_year_hrs = tp_weight_in_year[t],
        Curtailment_MWh_typical_yr = cur_mw * tp_weight_in_year[t]
    ))
end

df_vre_curtail_tp = DataFrame(rows_tp)

# --- annual aggregation by province-period-vre_type (MWh/year) ---
if nrow(df_vre_curtail_tp) == 0
    df_vre_curtail_annual = DataFrame(
        province = String[],
        period = Int[],
        vre_type = String[],
        Curtailment_MWh_typical_yr = Float64[]
    )
else
    df_vre_curtail_annual = combine(
        groupby(df_vre_curtail_tp, [:province, :period, :vre_type]),
        :Curtailment_MWh_typical_yr => sum => :Curtailment_MWh_typical_yr
    )
end


#5. power system costs
val_SystemCostPerPeriod = value.(SystemCostPerPeriod)
val_GenVariableOMCostsInTP = value.(GenVariableOMCostsInTP)
val_CCSVariableOMCostsInTP = value.(CCSVariableOMCostsInTP)
val_Total_StartupGenCapacity_OM_Costs = value.(Total_StartupGenCapacity_OM_Costs)
val_StorageEnergyFixedCost = value.(StorageEnergyFixedCost)
val_FuelCostsPerPeriod = value.(FuelCostsPerPeriod)
val_TxFixedCosts = value.(TxFixedCosts)
val_LocalTDFixedCosts = value.(LocalTDFixedCosts)
val_EmissionCosts = value.(EmissionCosts)
val_CarbonPrice = dual.(Enforce_Carbon_Cap)

df_electricity_cost = DataFrame(
:period => [p for p in PERIODS],
:SystemDemand_MWh => [sum((zone_demand_mw[z, t] + chemical_import_actual[(z, t)]) * tp_weight_in_year[t] for z in LOAD_ZONES for t in TPS_IN_PERIOD[p]) for p in PERIODS],
:BaseDemand_MWh => [sum(zone_demand_mw[z, t] * tp_weight_in_year[t] for z in LOAD_ZONES for t in TPS_IN_PERIOD[p]) for p in PERIODS],
:ChemicalNetExchange_MWh => [sum(chemical_net_actual[(z, t)] * tp_weight_in_year[t] for z in LOAD_ZONES for t in TPS_IN_PERIOD[p]) for p in PERIODS],
:CapacityPayment_CNY_year => [annual_capacity_payment_cny[p] for p in PERIODS],
:CapacityPayment_native_year => [annual_capacity_payment_cny[p] / currency_to_cny for p in PERIODS],
:CapacityPayment_native_PV => [annual_capacity_payment_cny[p] / currency_to_cny * bring_annual_costs_to_base_year[p] for p in PERIODS],
:SystemCostIncludingCapacityPayment => [val_SystemCostPerPeriod[p] / bring_annual_costs_to_base_year[p] + annual_capacity_payment_cny[p] / currency_to_cny for p in PERIODS],
:SystemCost => [val_SystemCostPerPeriod[p] / bring_annual_costs_to_base_year[p] for p in PERIODS],
:GenVariableOMCosts => [sum(val_GenVariableOMCostsInTP[t] * tp_weight_in_year[t] for t in TPS_IN_PERIOD[p]) for p in PERIODS],
:CCSVariableOMCosts => [sum(val_CCSVariableOMCostsInTP[t] * tp_weight_in_year[t] for t in TPS_IN_PERIOD[p]) for p in PERIODS],
:Total_StartupGenCapacity_OM_Costs => [sum(val_Total_StartupGenCapacity_OM_Costs[t] * tp_weight_in_year[t] for t in TPS_IN_PERIOD[p]) for p in PERIODS],
:TotalGenCapacityCosts => [sum(val_GenCapitalCosts[g, p] for g in GENS_IN_PERIOD[p]) for p in PERIODS],
:TotalGenFixedOMCosts => [sum(get_GenFixedOMCosts(g, p) for g in GENS_IN_PERIOD[p]) for p in PERIODS],
:TotalCCSFixedCosts => [sum(val_CCSFixedCosts[g, p] for g in GENS_IN_PERIOD[p] if g in CCS_GENS) for p in PERIODS],
:StorageEnergyFixedCost => [val_StorageEnergyFixedCost[p] for p in PERIODS],
:FuelCostsPerPeriod => [val_FuelCostsPerPeriod[p] for p in PERIODS],
:TxFixedCosts => [val_TxFixedCosts[p] for p in PERIODS],
:LocalTDFixedCosts => [val_LocalTDFixedCosts[p] for p in PERIODS],
:EmissionCosts => [val_EmissionCosts[p] for p in PERIODS],
:CarbonPrice => [val_CarbonPrice[p] / bring_annual_costs_to_base_year[p] for p in PERIODS]
)

# Raw dual is exported once; Python alone converts it to CNY/MW-year.
prr_rows = NamedTuple[]
for (prr, t) in PRR_TIMEPOINTS
    zones = zones_for_prr(prr)
    length(zones) == 1 || error("This workflow requires one zone per PRR")
    z = only(zones)
    arc = value(AvailableReserveCapacity[(prr, t)])
    local_requirement = value(CapacityRequirements[(prr, t)])
    credit = industrial_capacity_credit[(z, t)]
    tx_power_net = value(TXPowerNet[z,t])
    firm_tx_capacity = prr_tx_firm_factor * tx_power_net
    effective_requirement = local_requirement - firm_tx_capacity
    storage = sum((value(DispatchGen[(g, t)]) - value(ChargeStorage[(g, t)])
        for g in GENS_IN_ZONE_PERIOD[(z,tp_period[t])] if g in STORAGE_GEN_SET); init=0.0)
    push!(prr_rows, (load_zone=z, TIMEPOINT=t, period=tp_period[t], scenario=scenario,
        power_capacity_mw=arc, storage_net_contribution_mw=storage,
        industrial_capacity_mw=credit,
        local_requirement_mw=local_requirement,
        tx_power_net_mw=tx_power_net,
        prr_tx_firm_factor=prr_tx_firm_factor,
        firm_tx_capacity_mw=firm_tx_capacity,
        effective_requirement_mw=effective_requirement,
        requirement_mw=effective_requirement,
        base_grid_load_mw=WithdrawFromCentralGrid[(z, t)],
        reference_import_mw=chemical_import_reference[(z, t)],
        actual_import_mw=chemical_import_actual[(z, t)],
        import_uplift_mw=chemical_import_uplift[(z, t)],
        local_margin_excluding_tx_mw=arc + credit - local_requirement,
        margin_mw=arc + credit + firm_tx_capacity - local_requirement,
        dual_raw_native_per_MW_PV=dual(Enforce_Planning_Reserve_Margin[(prr, t)]),
        annual_present_value_factor=bring_annual_costs_to_base_year[tp_period[t]],
        currency_to_cny=currency_to_cny))
end
CSV.write(joinpath(output_dir, "PRR_results.csv"), DataFrame(prr_rows))
CSV.write(joinpath(output_dir, "chemical_grid_exchange_used.csv"), DataFrame(
    load_zone=[z for (z, t) in ZONE_TIMEPOINTS], TIMEPOINT=[t for (z, t) in ZONE_TIMEPOINTS],
    chemical_net_actual_mw=[chemical_net_actual[key] for key in ZONE_TIMEPOINTS],
    chemical_net_reference_mw=[chemical_net_reference[key] for key in ZONE_TIMEPOINTS]))
CSV.write(joinpath(output_dir, "capacity_payment_summary.csv"), DataFrame(
    period=collect(PERIODS), scenario=fill(scenario, length(PERIODS)),
    capacity_payment_CNY_year=[annual_capacity_payment_cny[p] for p in PERIODS],
    capacity_payment_native_year=[annual_capacity_payment_cny[p] / currency_to_cny for p in PERIODS],
    capacity_payment_native_PV=[annual_capacity_payment_cny[p] / currency_to_cny * bring_annual_costs_to_base_year[p] for p in PERIODS]))
CSV.write(joinpath(output_dir, "capacity_payment_monthly.csv"), DataFrame(
    period=[p for p in PERIODS for m in MONTHS],
    month=[m for p in PERIODS for m in MONTHS],
    scenario=fill(scenario, length(PERIODS) * length(MONTHS)),
    capacity_payment_CNY_month=[monthly_capacity_payment_cny[(p, m)] for p in PERIODS for m in MONTHS],
    capacity_payment_native_month=[monthly_capacity_payment_cny[(p, m)] / currency_to_cny for p in PERIODS for m in MONTHS],
    capacity_payment_native_PV=[monthly_capacity_payment_cny[(p, m)] / currency_to_cny * bring_annual_costs_to_base_year[p] for p in PERIODS for m in MONTHS]))

CSV.write(joinpath(output_dir, "BuildGen.csv"), df_BuildGen)
CSV.write(joinpath(output_dir, "BuildStorageEnergy.csv"), df_BuildStorageEnergy)
CSV.write(joinpath(output_dir, "BuildTx.csv"), df_BuildTx)
CSV.write(joinpath(output_dir, "Retrofit_Retirement.csv"), df_CCSGEN)
CSV.write(joinpath(output_dir, "New_Retrofit_Retirement.csv"), df_NewCCSGEN)
if partition_timeseries_outputs
    dispatch_dir = joinpath(output_dir, "dispatch_by_period")
    load_balance_dir = joinpath(output_dir, "load_balance_by_period")
    dispatch_tx_dir = joinpath(output_dir, "dispatch_tx_by_period")
    for directory in (dispatch_dir, load_balance_dir, dispatch_tx_dir)
        isdir(directory) || mkpath(directory)
    end
    manifest_rows = Vector{NamedTuple}()
    for p in PERIODS
        dispatch_path = joinpath(dispatch_dir, "dispatch_$(p).csv")
        load_balance_path = joinpath(load_balance_dir, "load_balance_$(p).csv")
        dispatch_tx_path = joinpath(dispatch_tx_dir, "DispatchTx_$(p).csv")

        gen_tps_p = [(g, t) for (g, t) in GEN_TPS if tp_period[t] == p]
        zone_tps_p = [(z, t) for (z, t) in ZONE_TIMEPOINTS if tp_period[t] == p]
        trans_tps_p = [(zf, zt, t) for (zf, zt, t) in TRANS_TIMEPOINTS if tp_period[t] == p]

        CSV.write(dispatch_path, make_dispatch_dataframe(gen_tps_p))
        CSV.write(load_balance_path, make_load_balance_dataframe(zone_tps_p))
        CSV.write(dispatch_tx_path, make_dispatch_tx_dataframe(trans_tps_p))
        push!(manifest_rows, (dataset="dispatch", period=p, path=relpath(dispatch_path, output_dir)))
        push!(manifest_rows, (dataset="load_balance", period=p, path=relpath(load_balance_path, output_dir)))
        push!(manifest_rows, (dataset="DispatchTx", period=p, path=relpath(dispatch_tx_path, output_dir)))
    end
    CSV.write(joinpath(output_dir, "timeseries_output_manifest.csv"), DataFrame(manifest_rows))
else
    CSV.write(joinpath(output_dir, "dispatch.csv"), df_dispatch_full)
    CSV.write(joinpath(output_dir, "load_balance.csv"), df_load_balance)
    CSV.write(joinpath(output_dir, "DispatchTx.csv"), df_DispatchTx)
end
CSV.write(joinpath(output_dir, "vre_curtailment_tp.csv"), df_vre_curtail_tp)
CSV.write(joinpath(output_dir, "vre_curtailment_annual.csv"), df_vre_curtail_annual)
CSV.write(joinpath(output_dir, "tx_sent_mwh_monthly.csv"), df_tx_sent_mwh_monthly)
CSV.write(joinpath(output_dir, "tx_sent_mwh_annual.csv"), df_tx_sent_mwh_annual)
if monthly_tx_lock_active
    CSV.write(joinpath(output_dir, "tx_sent_mwh_monthly_check.csv"), df_tx_sent_mwh_monthly_check)
end
CSV.write(joinpath(output_dir, "electricity_cost.csv"), df_electricity_cost)
CSV.write(joinpath(output_dir, "TxCapacityNameplate.csv"), df_TxCapacityNameplate)


println("Finish to export the results")
finish_phase("result extraction and export")
end
