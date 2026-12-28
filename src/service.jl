# DearDiary's offline and client functions share their names, and the client ones take the
# client first. Splatting `_target` picks the right method.
_target(client::Client) = (client,)
_target(::Nothing) = ()
_target(logger::Logger) = _target(logger.client)

"""
    _created(result, what)::String

Return the id of a record that was just created. The offline functions report a rejected
write through a status instead of an exception, so this turns it into an error.
"""
_created(id::AbstractString, ::AbstractString)::String = id
function _created(result::NamedTuple, what::AbstractString)::String
    result.status === DearDiary.Created ||
        error("MLJDiary: could not create $what ($(nameof(result.status)))")
    return result.id
end

"""
    _get_all(f, client, id)

Return every record that `f` lists under `id`. The server sends lists in pages, so in client
mode this keeps asking until it has them all.
"""
_get_all(f::Function, ::Nothing, id::AbstractString) = f(id)
function _get_all(f::Function, client::Client, id::AbstractString)
    page = f(client, id, DearDiary.Pagination(200, 0))
    records = page.data
    while length(records) < page.total
        page = f(client, id, DearDiary.Pagination(200, length(records)))
        isempty(page.data) && break
        append!(records, page.data)
    end
    return records
end

function _find_by_name(records, name::AbstractString)
    index = findfirst(record -> record.name == name, records)
    return isnothing(index) ? nothing : records[index]
end

function _get_or_create_experiment(
    client::Union{Nothing,Client},
    project_name::AbstractString,
    experiment_name::AbstractString,
)::String
    if isnothing(client) && isnothing(DearDiary.get_database())
        throw(
            ArgumentError(
                "No DearDiary database is open. Call `DearDiary.initialize_database()` " *
                "first, or pass a client from `DearDiary.connect`.",
            ),
        )
    end

    project = _find_by_name(get_projects(_target(client)...), project_name)
    project_id = if isnothing(project)
        _created(create_project(_target(client)..., project_name), "project")
    else
        project.id
    end

    experiments = _get_all(get_experiments, client, project_id)
    experiment = _find_by_name(experiments, experiment_name)
    isnothing(experiment) || return experiment.id
    return _created(
        create_experiment(_target(client)..., project_id, IN_PROGRESS, experiment_name),
        "experiment",
    )
end

"""
    _on_owner(f, logger)

Run `f()` where the logger can write. An offline database is open in a single process, so
workers started by `CPUProcesses()` hand their writes to it.
"""
function _on_owner(f::Function, logger::Logger)
    if isnothing(logger.client) && myid() != logger.pid
        return remotecall_fetch(f, logger.pid)
    end
    return f()
end
