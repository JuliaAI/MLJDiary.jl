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
