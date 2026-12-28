@testset "TunedModel with CPUProcesses" begin
    workers_ = addprocs(2; exeflags="--project=$(Base.active_project())")
    try
        @everywhere workers_ using MLJ, MLJDiary
        @everywhere workers_ include($(joinpath(@__DIR__, "models.jl")))
        new_database()
        logger = MLJDiary.Logger(; snapshot=false)
        tuned = TunedModel(;
            models=[CountingClassifier(; n=n) for n in 1:6],
            resampling=Holdout(),
            measure=LogLoss(),
            acceleration=CPUProcesses(),
            logger=logger,
        )
        fit!(machine(tuned, X, y); verbosity=0)
        iterations = DearDiary.get_iterations(logger.experiment_id)
        @test length(iterations) == 6
        @test all(succeeded, iterations)
    finally
        rmprocs(workers_)
    end
end
