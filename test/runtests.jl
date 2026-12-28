include("utils.jl")

@testset verbose = true "MLJDiary" begin
    include("extract.jl")
    include("types.jl")
    include("integration.jl")
    include("workers.jl")
end
