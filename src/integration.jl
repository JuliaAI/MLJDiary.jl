"""
    log_evaluation(logger::Logger, performance_evaluation)::Iteration

Record an MLJ performance evaluation as a new iteration. MLJ calls this at the end of every
evaluation that has a `logger`, once per candidate model when tuning.

The iteration gets the model's hyperparameters, one metric per measure, one metric series
with the per-fold values when there is more than one fold, and tags for the model type, the
resampling strategy and the repeats.
"""
function log_evaluation(logger::Logger, performance_evaluation)::Iteration
    return _with_new_iteration(logger) do iteration
        _record_parameters(logger, iteration, performance_evaluation.model)
        _record_measurements(logger, iteration, performance_evaluation)
        return _record_tags(logger, iteration, performance_evaluation)
    end
end

"""
    save(logger::Logger, mach::Machine; register_as=nothing)::Iteration

Store a trained machine in a new iteration, together with its hyperparameters and, for
models that report them, its training losses. Pass the returned iteration to [`load`](@ref)
to get the machine back.

With `register_as="some name"`, the machine also becomes the next version of that model in
DearDiary's model registry.
"""
function save(
    logger::Logger, mach::Machine; register_as::Union{Nothing,AbstractString}=nothing
)::Iteration
    io = IOBuffer()
    save(io, mach)
    bytes = take!(io)
    losses = supports_training_losses(mach.model) ? training_losses(mach) : nothing
    model = mach.model
    return _with_new_iteration(logger) do iteration
        _record_parameters(logger, iteration, model)
        isnothing(losses) || _record_training_losses(logger, iteration, losses)
        resource_id = _created(
            create_resource(
                _target(logger)..., logger.experiment_id, _machine_name(iteration), bytes
            ),
            "resource",
        )
        if !isnothing(register_as)
            _register(logger, register_as, iteration, resource_id)
        end
        return nothing
    end
end

"""
    load(logger::Logger, iteration::Iteration)::Machine

Return the machine stored in `iteration` by [`save`](@ref).
"""
function load(logger::Logger, iteration::Iteration)::Machine
    resources = _get_all(get_resources, logger.client, iteration.experiment_id)
    resource = _find_by_name(resources, _machine_name(iteration))
    isnothing(resource) && error("MLJDiary: iteration $(iteration.id) has no saved machine")
    return _load_machine(logger, resource.id)
end

"""
    with_parent(f, logger::Logger)

Open an iteration, call `f` with a logger that records everything as its children, and
return what `f` returns. Use it to keep the trials of a tuning run together:

```julia
MLJDiary.with_parent(logger) do child
    fit!(machine(TunedModel(model; range=r, logger=child), X, y))
end
```

If `f` throws, the parent iteration is marked as failed with the error message. The
environment is stored once, on the parent.
"""
function with_parent(f::Function, logger::Logger)
    return with_iteration(
        _target(logger)...,
        logger.experiment_id;
        parent_iteration_id=logger.iteration_id,
        snapshot=logger.snapshot,
    ) do parent
        return f(Logger(logger.client, logger.experiment_id, parent.id, false, logger.pid))
    end
end

_machine_name(iteration::Iteration)::String = "machine-$(iteration.id).jls"

function _load_machine(logger::Logger, resource_id::AbstractString)::Machine
    bytes = read_resource_data(_target(logger)..., resource_id)
    isnothing(bytes) && error("MLJDiary: resource $resource_id has no data")
    return machine(IOBuffer(bytes))
end

function _with_new_iteration(record::Function, logger::Logger)::Iteration
    return _on_owner(logger) do
        iteration = _open_iteration(logger)
        try
            if logger.snapshot
                snapshot_environment!(_target(logger)..., iteration.id)
            end
            record(iteration)
            _close_iteration(logger, iteration, SUCCEEDED)
        catch err
            _close_iteration(
                logger, iteration, FAILED; error_message=sprint(showerror, err)
            )
            rethrow()
        end
        return get_iteration(_target(logger)..., iteration.id)
    end
end

function _open_iteration(logger::Logger)::Iteration
    result = create_iteration(
        _target(logger)..., logger.experiment_id; parent_iteration_id=logger.iteration_id
    )
    result isa Iteration && return result
    return get_iteration(_created(result, "iteration"))
end

function _close_iteration(
    logger::Logger,
    iteration::Iteration,
    status;
    error_message::Union{Nothing,AbstractString}=nothing,
)::Nothing
    if isnothing(logger.client)
        update_iteration(iteration.id, nothing, now(), status; error_message=error_message)
    else
        update_iteration(
            logger.client,
            iteration.id;
            status=status,
            end_date=now(),
            error_message=error_message,
        )
    end
    return nothing
end

function _record_parameters(logger::Logger, iteration::Iteration, model::Model)::Nothing
    iterate_model_parameters(model) do key, value
        result = create_parameter(_target(logger)..., iteration.id, key, value)
        return _created(result, "parameter")
    end
    return nothing
end

function _record_measurements(
    logger::Logger, iteration::Iteration, performance_evaluation
)::Nothing
    names = metric_name.(performance_evaluation.measure)
    _log_metrics(logger, iteration, zip(names, performance_evaluation.measurement))

    per_fold = performance_evaluation.per_fold
    n_folds = maximum(length, per_fold; init=0)
    n_folds > 1 || return nothing
    for fold in 1:n_folds
        values = ("$name per fold" => folds[fold] for (name, folds) in zip(names, per_fold))
        _log_metrics(logger, iteration, values; step=fold)
    end
    return nothing
end

function _record_training_losses(logger::Logger, iteration::Iteration, losses)::Nothing
    for (step, loss) in enumerate(losses)
        _log_metrics(logger, iteration, ("training loss" => loss,); step=step)
    end
    return nothing
end

# A DearDiary metric is a number, so measures such as `ConfusionMatrix` cannot be stored.
function _log_metrics(logger::Logger, iteration::Iteration, pairs; step::Integer=1)::Nothing
    metrics = Dict{String,Float64}()
    for (key, value) in pairs
        if value isa Real
            metrics[key] = value
        else
            message = "MLJDiary: \"$key\" is not a number, so it was not logged."
            @warn message maxlog = 1 _id = Symbol(key)
        end
    end
    isempty(metrics) && return nothing
    result = log_metrics(_target(logger)..., iteration.id, metrics; step=step)
    if result isa NamedTuple && result.status !== DearDiary.Created
        error("MLJDiary: could not log metrics ($(nameof(result.status)))")
    end
    return nothing
end

function _record_tags(logger::Logger, iteration::Iteration, performance_evaluation)::Nothing
    tags = [
        "model: $(name(performance_evaluation.model))",
        "resampling: $(performance_evaluation.resampling)",
        "repeats: $(performance_evaluation.repeats)",
    ]
    isempty(performance_evaluation.tag) || push!(tags, performance_evaluation.tag)
    for tag in tags
        _created(add_tag(_target(logger)..., Iteration, iteration.id, tag), "tag")
    end
    return nothing
end
