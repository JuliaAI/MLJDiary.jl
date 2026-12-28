module MLJDiary

using Dates: now
using DearDiary:
    DearDiary,
    Client,
    Iteration,
    IN_PROGRESS,
    SUCCEEDED,
    FAILED,
    add_tag,
    create_experiment,
    create_iteration,
    create_parameter,
    create_project,
    create_resource,
    get_experiments,
    get_iteration,
    get_projects,
    get_resources,
    log_metrics,
    read_resource_data,
    snapshot_environment!,
    update_iteration,
    with_iteration
using Distributed: myid, remotecall_fetch
using MLJBase: Model, Machine, machine, name
using MLJModelInterface: flat_params

import MLJBase: log_evaluation, save

include("types.jl")
include("service.jl")
include("extract.jl")
include("integration.jl")

end
