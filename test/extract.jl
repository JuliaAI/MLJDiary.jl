# Plain-struct probe for exercising `iterate_model_parameters`. Subtyping
# `MLJBase.Deterministic` inside the Pkg.test sandbox triggers `MLJ`'s pipeline-wrap
# machinery on construction, which obscures the field-introspection path we care about
# here. The integration tests below cover real `MLJ.Model` subtypes via `ConstantClassifier`.
struct ParamProbe
    alpha::Float64
    beta::Int
    label::String
end
ParamProbe(; alpha=0.25, beta=7, label="probe") = ParamProbe(alpha, beta, label)

@testset "metric_name strips parentheses" begin
    @test MLJDiary.metric_name(Accuracy()) == "Accuracy"
    @test MLJDiary.metric_name(MisclassificationRate()) == "MisclassificationRate"
end

@testset "metric_name disambiguates parametric measures" begin
    # Different hyperparameterisations must map to different metric keys. Collapsing
    # everything in parentheses produced one shared key per measure family, so two
    # `FScore`s with different `beta` overwrote each other.
    @test MLJDiary.metric_name(FScore(; beta=1.0)) !=
        MLJDiary.metric_name(FScore(; beta=2.0))
    @test occursin("beta = 2.0", MLJDiary.metric_name(FScore(; beta=2.0)))
end

@testset "iterate_model_parameters walks struct fields" begin
    model = ParamProbe(beta=42)
    collected = Pair{String,String}[]
    MLJDiary.iterate_model_parameters(model) do key, value
        push!(collected, key => value)
    end

    @test (length(collected)) == 3
    @test any(p -> p.first == "alpha" && p.second == "0.25", collected)
    @test any(p -> p.first == "beta" && p.second == "42", collected)
    @test any(p -> p.first == "label" && p.second == "probe", collected)
end

@testset "iterate_model_parameters flattens nested model hyperparameters" begin
    # A composite model must expose each leaf hyperparameter, not a single opaque dump of
    # its `named_components` struct field. `MLJModelInterface.flat_params` is MLJ's
    # canonical way to introspect those nested hyperparameters.
    pipe = Pipeline(Standardizer(), ConstantClassifier())
    collected = Pair{String,String}[]
    MLJDiary.iterate_model_parameters(pipe) do key, value
        push!(collected, key => value)
    end
    keys_ = first.(collected)

    @test any(startswith("standardizer__"), keys_)
    @test !("named_components" in keys_)
end
