module MLJDiary

using DearDiary:
    DearDiary,
    Client,
    IN_PROGRESS,
    create_experiment,
    create_project,
    get_experiments,
    get_projects

include("types.jl")
include("service.jl")

end
