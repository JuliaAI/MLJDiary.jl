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
    create_model,
    create_modelversion,
    create_parameter,
    create_project,
    create_resource,
    get_experiment,
    get_experiments,
    get_iteration,
    get_models,
    get_modelversions,
    get_projects,
    get_resources,
    log_metrics,
    read_resource_data,
    snapshot_environment!,
    update_iteration,
    with_iteration
using Distributed: myid, remotecall_fetch
using MLJBase: Model, Machine, machine, name, training_losses
using MLJModelInterface: flat_params, supports_training_losses

import MLJBase: log_evaluation, save

include("types.jl")
include("service.jl")
include("extract.jl")
include("integration.jl")
include("registry.jl")

end
