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

@testset "Logger by name" begin
    DearDiary.close_database()
    @test_throws ArgumentError MLJDiary.Logger()

    new_database()
    logger = MLJDiary.Logger(; project_name="Moons", experiment_name="Baseline")
    experiment = DearDiary.get_experiment(logger.experiment_id)
    @test experiment.name == "Baseline"
    @test DearDiary.get_project(experiment.project_id).name == "Moons"

    again = MLJDiary.Logger(; project_name="Moons", experiment_name="Baseline")
    @test again.experiment_id == logger.experiment_id

    other = MLJDiary.Logger(; project_name="Moons", experiment_name="Trees")
    @test other.experiment_id != logger.experiment_id
    @test DearDiary.get_experiment(other.experiment_id).project_id == experiment.project_id
end
