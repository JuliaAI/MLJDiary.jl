@testset "client mode" begin
    with_server() do client
        logger = MLJDiary.Logger(
            client; project_name="Moons", experiment_name="Remote", snapshot=false
        )
        again = MLJDiary.Logger(client; project_name="Moons", experiment_name="Remote")
        @test again.experiment_id == logger.experiment_id
        @test occursin("client", sprint(show, logger))

        evaluate(
            ConstantClassifier(),
            X,
            y;
            resampling=CV(; nfolds=3),
            measures=[Accuracy(), LogLoss()],
            logger=logger,
            verbosity=0,
        )
        iteration = only(DearDiary.get_iterations(client, logger.experiment_id))
        @test succeeded(iteration)
        @test length(DearDiary.get_metrics(client, iteration.id)) == 8

        model = CountingClassifier()
        parent_id = MLJDiary.with_parent(logger) do child
            tuned = TunedModel(
                model;
                tuning=Grid(; resolution=4),
                range=range(model, :n; lower=1, upper=4),
                resampling=Holdout(),
                measure=LogLoss(),
                logger=child,
            )
            fit!(machine(tuned, X, y); verbosity=0)
            child.iteration_id
        end
        children = DearDiary.get_child_iterations(client, parent_id)
        @test length(children) == 4
        @test all(succeeded, children)

        # The server lists at most 200 records at a time.
        for i in 1:201
            DearDiary.create_resource(client, logger.experiment_id, "other-$i", UInt8[1])
        end
        mach = fit!(machine(model, X, y); verbosity=0)
        saved = MLJBase.save(logger, mach; register_as="moons")
        @test MLJDiary.load(logger, saved).model == model
        @test MLJDiary.load(logger, "moons").model == model
    end
end
