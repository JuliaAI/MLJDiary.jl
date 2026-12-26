@testset "Logger by experiment id" begin
    logger = MLJDiary.Logger("an-id")
    @test isnothing(logger.client)
    @test logger.experiment_id == "an-id"
    @test isnothing(logger.iteration_id)
    @test logger.snapshot
    @test sprint(show, logger) == "MLJDiary.Logger(offline, experiment=an-id)"

    child = MLJDiary.Logger("an-id"; iteration_id="parent-id", snapshot=false)
    @test child.iteration_id == "parent-id"
    @test !child.snapshot
    @test occursin("parent=parent-id", sprint(show, child))
end
