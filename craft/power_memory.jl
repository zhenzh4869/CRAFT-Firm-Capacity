# Memory-efficient containers for the 365-day, four-hour model.
# These helpers only change Julia-side storage and iteration. They do not
# aggregate timepoints, remove variables/constraints, or alter LP coefficients.

struct TimeGrid{T,R,C}
    data::Matrix{T}                    # time is contiguous within each row
    rows::R
    columns::C
end

function time_grid(::Type{T}, rows, columns; initial=nothing) where T
    row_index = Dict(k => i for (i, k) in enumerate(rows))
    time_index = columns isa AbstractDict ? columns : Dict(k => i for (i, k) in enumerate(columns))
    length(row_index) == length(rows) || error("Duplicate row identifiers in time grid")
    values = Matrix{T}(undef, length(time_index), length(row_index))
    initial === nothing || fill!(values, initial)
    return TimeGrid(values, row_index, time_index)
end

Base.getindex(a::TimeGrid, row, timepoint) = a.data[a.columns[timepoint], a.rows[row]]
Base.getindex(a::TimeGrid, key::Tuple{Any,Any}) = a[key[1], key[2]]
Base.setindex!(a::TimeGrid, value, row, timepoint) = (a.data[a.columns[timepoint], a.rows[row]] = value)
Base.setindex!(a::TimeGrid, value, key::Tuple{Any,Any}) = (a[key[1], key[2]] = value)
Base.haskey(a::TimeGrid, key::Tuple{Any,Any}) = haskey(a.rows, key[1]) && haskey(a.columns, key[2])

struct ResultView{F,A}
    f::F
    source::A
end
Base.getindex(a::ResultView, args...) = a.f(a.source[args...])
values_view(source) = ResultView(JuMP.value, source)
duals_view(source) = ResultView(JuMP.dual, source)

"""Read an hourly CSV directly into a dense Float64 matrix.

The cache is atomic and is accepted only when the source signature and both
axes match. CSV values and validation are unchanged; only their Julia storage
changes from DataFrame/tuple Dict objects to a matrix.
"""
function load_time_grid(path, rows, time_index, row_col, time_col, value_col;
                            required_keys=nothing, lower=-Inf, upper=Inf)
    result = time_grid(Float64, rows, time_index; initial=NaN)
    isfile(path) || error("Input file does not exist: $path")
    source_stat = stat(path)
    signature = (size=source_stat.size, mtime=source_stat.mtime)
    cache_enabled = get(ENV, "CRAFT_DISABLE_INPUT_CACHE", "0") != "1"
    cache_path = path * ".dense-f64-v1.julia$(VERSION.major).$(VERSION.minor).cache"
    cached_ok = false

    if cache_enabled && isfile(cache_path)
        try
            cached = open(deserialize, cache_path)
            if cached.signature == signature && cached.rows == result.rows &&
               cached.columns == result.columns && size(cached.data) == size(result.data)
                result = TimeGrid(cached.data, result.rows, time_index)
                cached_ok = true
                println("Dense input cache hit: ", basename(path))
            end
        catch err
            println("Warning: ignoring invalid dense input cache $(cache_path): $(sprint(showerror, err))")
        end
    end

    if !cached_ok
        for source_row in CSV.Rows(path; reusebuffer=true)
            row = String(source_row[row_col])
            timepoint = String(source_row[time_col])
            haskey(result, (row, timepoint)) || error("Unknown hourly key ($row, $timepoint) in $path")
            isnan(result[row, timepoint]) || error("Duplicate hourly key ($row, $timepoint) in $path")
            value = parse(Float64, source_row[value_col])
            isfinite(value) && lower <= value <= upper ||
                error("Invalid $value_col at ($row, $timepoint) in $path")
            result[row, timepoint] = value
        end
    end

    if required_keys === nothing
        all(value -> isfinite(value) && lower <= value <= upper, result.data) ||
            error("Missing or invalid hourly values in $path")
    else
        for key in required_keys
            value = result[key]
            isfinite(value) && lower <= value <= upper ||
                error("Missing or invalid hourly key $key in $path")
        end
    end

    if cache_enabled && !cached_ok
        temp_path = cache_path * ".$(getpid()).tmp"
        try
            open(temp_path, "w") do io
                serialize(io, (signature=signature, rows=result.rows,
                    columns=result.columns, data=result.data))
            end
            mv(temp_path, cache_path; force=true)
        catch err
            isfile(temp_path) && rm(temp_path; force=true)
            println("Warning: could not write dense input cache $(cache_path): $(sprint(showerror, err))")
        end
    end
    return result
end

function memory_snapshot()
    rss, peak = NaN, NaN
    if Sys.islinux() && isfile("/proc/self/status")
        for line in eachline("/proc/self/status")
            startswith(line, "VmRSS:") && (rss = parse(Float64, split(line)[2]) / 1024^2)
            startswith(line, "VmHWM:") && (peak = parse(Float64, split(line)[2]) / 1024^2)
        end
    else
        peak = Sys.maxrss() / 1024^3
    end
    return (rss_gib=rss, peak_rss_gib=peak)
end
