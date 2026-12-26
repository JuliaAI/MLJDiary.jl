"""
    metric_name(measure)::String

Render an MLJ measure as the key for a [`DearDiary.Metric`](https://juliaai.github.io/DearDiary.jl/dev/reference/types/).
Uses the measure's own string form, dropping only the empty argument list of a
parameterless measure (`Accuracy()` → `"Accuracy"`). A parametric measure keeps its
arguments, so two `FScore`s with different `beta` map to different keys instead of both
collapsing onto `"FScore"`.

DearDiary's `Metric.key` only requires a non-empty string, so no further sanitising is
imposed here.
"""
function metric_name(measure)::String
    return replace(string(measure), "()" => "")
end

"""
    iterate_model_parameters(f, model)::Nothing

Invoke `f(key::String, value::String)` once per hyperparameter of `model`.

For an `MLJBase.Model` this uses `MLJModelInterface.flat_params`, MLJ's canonical
hyperparameter introspection. Nested and composite models (pipelines, ensembles, tuned
models) are flattened to their leaf hyperparameters (`standardizer__features`, …) instead
of collapsing a sub-model into a single opaque `named_components` string. Anything that is
not a `Model` falls back to a raw `fieldname` + `getfield` walk.
"""
function iterate_model_parameters(f::Function, model)::Nothing
    if model isa Model
        params = flat_params(model)
        for key in keys(params)
            value = try
                string(getproperty(params, key))
            catch
                continue
            end
            f(string(key), value)
        end
        return nothing
    end

    # Fallback for plain structs (e.g. test probes) that do not subtype `Model`.
    t = Core.typeof(model)
    n = try
        fieldcount(t)
    catch
        return nothing
    end
    for i in 1:n
        key = fieldname(t, i)
        value = try
            string(getfield(model, i))
        catch
            continue
        end
        f(string(key), value)
    end
    return nothing
end
