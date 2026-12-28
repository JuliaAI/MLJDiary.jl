"""
    Logger(; project_name="MLJ", experiment_name="MLJ experiment", iteration_id=nothing, snapshot=true)
    Logger(client; project_name="MLJ", experiment_name="MLJ experiment", iteration_id=nothing, snapshot=true)
    Logger(experiment_id; iteration_id=nothing, snapshot=true)
    Logger(client, experiment_id; iteration_id=nothing, snapshot=true)

The object to pass as `logger` to `evaluate`, `evaluate!`, `TunedModel` and `IteratedModel`,
or to `default_logger`. Each evaluation MLJ reports to it becomes one
[`DearDiary.Iteration`](https://juliaai.github.io/DearDiary.jl/dev/reference/types/).

Without a `client`, the logger writes to the DearDiary database opened in this process by
`DearDiary.initialize_database`. With a `client` from `DearDiary.connect`, it writes to a
running DearDiary server.

The experiment is given either by its id or by name. When given by name, the project and the
experiment are created if they do not exist.

# Keywords
- `project_name::AbstractString`: The project that holds the experiment.
- `experiment_name::AbstractString`: The experiment that receives the iterations.
- `iteration_id::Union{Nothing,AbstractString}`: When set, new iterations become children of
  this one. [`with_parent`](@ref) sets it for you.
- `snapshot::Bool`: Whether to store the active Julia environment on each iteration.
"""
struct Logger
    client::Union{Nothing,Client}
    experiment_id::String
    iteration_id::Union{Nothing,String}
    snapshot::Bool
    # The process that holds the offline database. Workers send their writes to it.
    pid::Int
end

function Logger(
    client::Union{Nothing,Client},
    experiment_id::AbstractString;
    iteration_id::Union{Nothing,AbstractString}=nothing,
    snapshot::Bool=true,
)::Logger
    return Logger(client, experiment_id, iteration_id, snapshot, myid())
end

function Logger(experiment_id::AbstractString; kwargs...)::Logger
    return Logger(nothing, experiment_id; kwargs...)
end

function Logger(
    client::Union{Nothing,Client}=nothing;
    project_name::AbstractString="MLJ",
    experiment_name::AbstractString="MLJ experiment",
    kwargs...,
)::Logger
    experiment_id = _get_or_create_experiment(client, project_name, experiment_name)
    return Logger(client, experiment_id; kwargs...)
end

function Base.show(io::IO, logger::Logger)
    mode = isnothing(logger.client) ? "offline" : "client"
    print(io, "MLJDiary.Logger($mode, experiment=$(logger.experiment_id)")
    isnothing(logger.iteration_id) || print(io, ", parent=$(logger.iteration_id)")
    print(io, ")")
    return nothing
end
