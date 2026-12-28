# Logs an evaluation, a tuning run and a trained machine with MLJDiary, then opens the
# DearDiary dashboard.
#
# From the root of the repository:
#     julia --project=demo -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
#     julia --project=demo -t auto demo/demo.jl

using DearDiary
using MLJ
using MLJDiary

DecisionTreeClassifier = @load DecisionTreeClassifier pkg = DecisionTree verbosity = 0
X, y = @load_iris

folder = mktempdir()
database = joinpath(folder, "demo.db")
DearDiary.initialize_database(; file_name=database)

# Evaluate a pipeline. The parameters of both models are logged.
logger = MLJDiary.Logger(; project_name="Iris", experiment_name="Pipeline")
pipeline = Pipeline(Standardizer(), DecisionTreeClassifier(; max_depth=3))
evaluate(
    pipeline,
    X,
    y;
    resampling=CV(; nfolds=5, shuffle=true, rng=1),
    measures=[Accuracy(), LogLoss()],
    logger=logger,
    verbosity=0,
)

# Tune the depth of the tree. The eight trials are grouped under one iteration.
logger = MLJDiary.Logger(; project_name="Iris", experiment_name="Tree depth")
tree = DecisionTreeClassifier()
mach = MLJDiary.with_parent(logger) do child
    tuned = TunedModel(
        tree;
        range=range(tree, :max_depth; lower=1, upper=8),
        tuning=Grid(),
        resampling=CV(; nfolds=5, shuffle=true, rng=1),
        measure=Accuracy(),
        logger=child,
    )
    return fit!(machine(tuned, X, y); verbosity=0)
end

# Train the best tree on all the data, register it and load it back.
best = fit!(machine(fitted_params(mach).best_model, X, y); verbosity=0)
MLJ.save(logger, best; register_as="iris-tree")
restored = MLJDiary.load(logger, "iris-tree")
println("Best depth: ", restored.model.max_depth)

env_file = joinpath(folder, ".env")
write(
    env_file,
    """
    DEARDIARY_DB_FILE=$database
    DEARDIARY_ENABLE_AUTH=false
    DEARDIARY_ENABLE_UI=true
    """,
)
DearDiary.run(; env_file=env_file)

println("Dashboard: http://127.0.0.1:9001 (press Enter to stop)")
readline()
DearDiary.stop()
