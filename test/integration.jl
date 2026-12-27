@testset "evaluate" begin
    new_database()
    logger = MLJDiary.Logger()
    performance = evaluate(
        ConstantClassifier(),
        X,
        y;
        resampling=CV(; nfolds=3),
        measures=[Accuracy(), LogLoss()],
        logger=logger,
        verbosity=0,
    )

    iteration = only(DearDiary.get_iterations(logger.experiment_id))
    @test succeeded(iteration)
    @test !isnothing(iteration.end_date)
    @test !isempty(iteration.manifest_toml)

    metrics = DearDiary.get_metrics(iteration.id)
    @test only(m.value for m in metrics if m.key == "Accuracy") ==
        performance.measurement[1]
    @test any(m -> startswith(m.key, "LogLoss(tol"), metrics)

    tags = [t.value for t in DearDiary.get_tags(DearDiary.Iteration, iteration.id)]
    @test "model: ConstantClassifier" in tags
    @test "repeats: 1" in tags
    @test any(startswith("resampling: CV"), tags)
end

@testset "default logger" begin
    new_database()
    logger = MLJDiary.Logger(; snapshot=false)
    default_logger(logger)
    try
        evaluate(ConstantClassifier(), X, y; measure=Accuracy(), verbosity=0)
        MLJBase.save(fit!(machine(ConstantClassifier(), X, y); verbosity=0))
    finally
        default_logger(nothing)
    end
    @test length(DearDiary.get_iterations(logger.experiment_id)) == 2
end

@testset "save and load" begin
    new_database()
    logger = MLJDiary.Logger(; snapshot=false)
    mach = fit!(machine(CountingClassifier(; n=4), X, y); verbosity=0)
    iteration = MLJBase.save(logger, mach)
    @test succeeded(iteration)

    restored = MLJDiary.load(logger, iteration)
    @test restored.model == mach.model
    @test pdf.(predict(restored, X), y) == pdf.(predict(mach, X), y)

    empty_iteration, _ = DearDiary.create_iteration(logger.experiment_id)
    @test_throws "no saved machine" MLJDiary.load(
        logger, DearDiary.get_iteration(empty_iteration)
    )
end

@testset "saving from several tasks" begin
    new_database()
    logger = MLJDiary.Logger(; snapshot=false)
    mach = fit!(machine(ConstantClassifier(), X, y); verbosity=0)
    @sync for _ in 1:8
        Threads.@spawn MLJBase.save(logger, mach)
    end
    iterations = DearDiary.get_iterations(logger.experiment_id)
    @test length(iterations) == 8
    @test all(succeeded, iterations)
    @test all(i -> MLJDiary.load(logger, i) isa Machine, iterations)
end
