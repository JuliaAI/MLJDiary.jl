include("utils.jl")

@testset verbose = true "MLJDiary" begin
    include("aqua.jl")
    include("extract.jl")
    include("types.jl")
    include("integration.jl")
    include("registry.jl")
    include("client.jl")
    include("workers.jl")
end
