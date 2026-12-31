# MLJDiary.jl

[![CI](https://github.com/JuliaAI/MLJDiary.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/JuliaAI/MLJDiary.jl/actions/workflows/CI.yml)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

Experiment tracking for [MLJ](https://github.com/JuliaAI/MLJ.jl) with
[DearDiary](https://github.com/JuliaAI/DearDiary.jl). Pass a logger to the MLJ functions you
already use, and every evaluation, tuning trial and saved machine is recorded in a local
database file or on a shared server. DearDiary is written in Julia, so there is no Python
service to install.

## Install

```julia
using Pkg
Pkg.add("MLJDiary")
```

Or type `]add MLJDiary` in the REPL. MLJDiary needs Julia 1.10 or later. The examples below
also use `MLJ`, `DearDiary` and `MLJDecisionTreeInterface`.

## Log an evaluation

```julia
using DearDiary, MLJ, MLJDiary

DearDiary.initialize_database()
logger = MLJDiary.Logger(project_name="Moons", experiment_name="Decision tree")

X, y = make_moons(100)
DecisionTreeClassifier = @load DecisionTreeClassifier pkg=DecisionTree
model = DecisionTreeClassifier(max_depth=4)

evaluate(model, X, y; resampling=CV(nfolds=5), measures=[LogLoss(), Accuracy()], logger=logger)
```

The project and the experiment are created the first time you name them. The evaluation
becomes an iteration in DearDiary with:

- the model's hyperparameters, including those of nested models in a pipeline
- each measure, plus its value on every fold as a series
- tags for the model type, the resampling strategy and the repeats
- the Julia environment, which `DearDiary.restore` can rebuild later

Measures that do not return a number, such as `ConfusionMatrix`, are skipped with a warning.

To browse the results, start the dashboard and open <http://127.0.0.1:9001>:

```julia
DearDiary.run()
```

## Log a tuning run

`TunedModel` and `IteratedModel` take the same `logger`. Each candidate model becomes its
own iteration. Wrap the call in `with_parent` to group them under one:

```julia
r = range(model, :max_depth, lower=1, upper=5)

mach = MLJDiary.with_parent(logger) do child
    tuned = TunedModel(model; range=r, tuning=Grid(), resampling=CV(nfolds=5),
        measure=Accuracy(), logger=child)
    fit!(machine(tuned, X, y))
end
```

If the code inside throws, the parent is marked as failed and keeps the error message.
Tuning with `acceleration=CPUThreads()` or `CPUProcesses()` works too.

## Save and load machines

```julia
mach = fit!(machine(model, X, y))
iteration = MLJ.save(logger, mach)

mach2 = MLJDiary.load(logger, iteration)
predict(mach2, X)
```

For models that report training losses, such as those in MLJFlux, `save` also records the
loss curve.

Give the machine a name to add it to the project's model registry. Saving under the same
name again creates the next version:

```julia
MLJ.save(logger, mach; register_as="moons-tree")

MLJDiary.load(logger, "moons-tree")             # newest version
MLJDiary.load(logger, "moons-tree"; version=1)
```

Once you promote a version, from the dashboard or with `DearDiary.update_modelversion`, you
can load it by stage with `MLJDiary.load(logger, "moons-tree"; stage=DearDiary.PRODUCTION)`.

## Log to a server

Connect to a running DearDiary server and pass the client first. Everything else stays the
same:

```julia
client = DearDiary.connect("http://127.0.0.1:9000"; username="default", password="default")
logger = MLJDiary.Logger(client; project_name="Moons", experiment_name="Decision tree")
```

## Set a default logger

```julia
default_logger(logger)

evaluate(model, X, y)                   # logged
evaluate(model, X, y; logger=nothing)   # not logged
MLJ.save(mach)                          # logged
```

## Demo

[`demo/demo.jl`](demo/demo.jl) logs an evaluation, a tuning run and a registered machine,
then opens the dashboard.
