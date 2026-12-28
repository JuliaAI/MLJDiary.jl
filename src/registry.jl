"""
    load(logger::Logger, name::AbstractString; version=nothing, stage=nothing)::Machine

Return a machine registered with `save(logger, mach; register_as=name)`. The newest version
is used unless `version` gives a number or `stage` gives a `DearDiary.Stage`, such as
`DearDiary.PRODUCTION`.
"""
function load(
    logger::Logger,
    name::AbstractString;
    version::Union{Nothing,Integer}=nothing,
    stage::Union{Nothing,DearDiary.Stage}=nothing,
)::Machine
    model = _find_by_name(_get_all(get_models, logger.client, _project_id(logger)), name)
    isnothing(model) && error("MLJDiary: no registered model is named \"$name\"")

    versions = filter(_get_all(get_modelversions, logger.client, model.id)) do candidate
        return (isnothing(version) || candidate.version == version) &&
               (isnothing(stage) || candidate.stage_id == Integer(stage)) &&
               !isnothing(candidate.resource_id)
    end
    isempty(versions) && error("MLJDiary: model \"$name\" has no matching version")
    return _load_machine(logger, argmax(v -> v.version, versions).resource_id)
end

function _project_id(logger::Logger)::String
    return get_experiment(_target(logger)..., logger.experiment_id).project_id
end

function _register(
    logger::Logger, name::AbstractString, iteration::Iteration, resource_id::AbstractString
)::Nothing
    project_id = _project_id(logger)
    model = _find_by_name(_get_all(get_models, logger.client, project_id), name)
    model_id = if isnothing(model)
        _created(create_model(_target(logger)..., project_id, name), "model")
    else
        model.id
    end

    if isnothing(logger.client)
        _created(create_modelversion(model_id, iteration.id, resource_id, ""), "version")
    else
        create_modelversion(logger.client, model_id, iteration.id; resource_id=resource_id)
    end
    return nothing
end
