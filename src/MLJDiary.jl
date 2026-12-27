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
    get_experiments,
    get_iteration,
    get_projects,
    log_metrics,
    snapshot_environment!,
    update_iteration
using MLJBase: Model, name
using MLJModelInterface: flat_params

import MLJBase: log_evaluation

include("types.jl")
include("service.jl")
include("extract.jl")
include("integration.jl")

end
