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

    folds = sort(filter(m -> m.key == "Accuracy per fold", metrics); by=m -> m.step)
    @test [m.step for m in folds] == 1:3
    @test [m.value for m in folds] == performance.per_fold[1]

    tags = [t.value for t in DearDiary.get_tags(DearDiary.Iteration, iteration.id)]
    @test "model: ConstantClassifier" in tags
    @test "repeats: 1" in tags
    @test any(startswith("resampling: CV"), tags)
end

@testset "evaluate with a single fold has no per-fold series" begin
    new_database()
    logger = MLJDiary.Logger(; snapshot=false)
    evaluate(
        ConstantClassifier(),
        X,
        y;
        resampling=Holdout(),
        measure=Accuracy(),
        logger=logger,
        verbosity=0,
    )
    iteration = only(DearDiary.get_iterations(logger.experiment_id))
    @test [m.key for m in DearDiary.get_metrics(iteration.id)] == ["Accuracy"]
end

@testset "measures that are not floats" begin
    new_database()
    logger = MLJDiary.Logger(; snapshot=false)
    binary = coerce(y, OrderedFactor)
    @test_logs (:warn, r"ConfusionMatrix.* is not a number") match_mode = :any evaluate(
        ConstantClassifier(),
        X,
        binary;
        resampling=CV(; nfolds=3),
        measures=[TruePositive(), ConfusionMatrix()],
        logger=logger,
        verbosity=0,
    )
    iteration = only(DearDiary.get_iterations(logger.experiment_id))
    @test succeeded(iteration)
    keys_ = unique(m.key for m in DearDiary.get_metrics(iteration.id))
    @test length(keys_) == 2
    @test all(startswith("TruePositive"), keys_)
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

@testset "TunedModel under a parent, $(typeof(acceleration))" for acceleration in
                                                                  (CPU1(), CPUThreads())
    new_database()
    logger = MLJDiary.Logger()
    model = CountingClassifier()
    tuned = MLJDiary.with_parent(logger) do child
        tuned = TunedModel(
            model;
            tuning=Grid(; resolution=6),
            range=range(model, :n; lower=1, upper=6),
            resampling=CV(; nfolds=3),
            measure=LogLoss(),
            acceleration=acceleration,
            logger=child,
        )
        fit!(machine(tuned, X, y); verbosity=0)
    end
    @test tuned isa Machine

    iterations = DearDiary.get_iterations(logger.experiment_id)
    parent = only(filter(i -> isnothing(i.parent_iteration_id), iterations))
    children = DearDiary.get_child_iterations(parent.id)
    @test length(children) == 6
    @test all(succeeded, iterations)
    @test !isempty(parent.manifest_toml)
    @test all(i -> isempty(something(i.manifest_toml, "")), children)

    values = [only(DearDiary.get_parameters(child.id)).value for child in children]
    @test sort(values) == string.(1:6)
end

@testset "IteratedModel" begin
    new_database()
    logger = MLJDiary.Logger(; snapshot=false)
    iterated = IteratedModel(
        CountingClassifier();
        resampling=Holdout(),
        measure=LogLoss(),
        controls=[Step(1), NumberLimit(3)],
        logger=logger,
    )
    fit!(machine(iterated, X, y); verbosity=0)
    iterations = DearDiary.get_iterations(logger.experiment_id)
    @test length(iterations) == 3
    @test all(succeeded, iterations)
end

@testset "a failure under a parent is recorded" begin
    new_database()
    logger = MLJDiary.Logger(; snapshot=false)
    @test_throws "training broke" MLJDiary.with_parent(logger) do child
        error("training broke")
    end
    iteration = only(DearDiary.get_iterations(logger.experiment_id))
    @test failed(iteration)
    @test occursin("training broke", iteration.error_message)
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

    losses = sort(DearDiary.get_metrics(iteration.id); by=m -> m.step)
    @test all(m -> m.key == "training loss", losses)
    @test [m.value for m in losses] == [1, 1 / 2, 1 / 3, 1 / 4]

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
