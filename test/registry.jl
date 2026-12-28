@testset "model registry" begin
    new_database()
    logger = MLJDiary.Logger(; snapshot=false)
    for n in 1:3
        mach = fit!(machine(CountingClassifier(; n=n), X, y); verbosity=0)
        MLJBase.save(logger, mach; register_as="moons")
    end

    @test MLJDiary.load(logger, "moons").model.n == 3
    @test MLJDiary.load(logger, "moons"; version=1).model.n == 1

    project_id = DearDiary.get_experiment(logger.experiment_id).project_id
    versions = DearDiary.get_modelversions(only(DearDiary.get_models(project_id)).id)
    second = only(filter(v -> v.version == 2, versions))
    DearDiary.update_modelversion(second.id, DearDiary.PRODUCTION, nothing, nothing)
    @test MLJDiary.load(logger, "moons"; stage=DearDiary.PRODUCTION).model.n == 2

    @test_throws "no registered model" MLJDiary.load(logger, "other")
    @test_throws "no matching version" MLJDiary.load(logger, "moons"; version=9)
end
