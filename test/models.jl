using MLJBase
import MLJModelInterface as MMI

"""
    CountingClassifier(; n=5)

An iterative classifier that ignores its input. Its training loss at step `i` is `1 / i`.
"""
mutable struct CountingClassifier <: MMI.Probabilistic
    n::Int
end
CountingClassifier(; n=5) = CountingClassifier(n)

function MMI.fit(model::CountingClassifier, verbosity, X, y)
    distribution = UnivariateFinite(levels(y), [0.4, 0.6])
    return distribution, nothing, (; losses=[1 / i for i in 1:(model.n)])
end
function MMI.predict(::CountingClassifier, distribution, Xnew)
    return fill(distribution, MMI.nrows(Xnew))
end
MMI.supports_training_losses(::Type{<:CountingClassifier}) = true
MMI.training_losses(::CountingClassifier, report) = report.losses
MMI.iteration_parameter(::Type{<:CountingClassifier}) = :n
MMI.input_scitype(::Type{<:CountingClassifier}) = Table(Continuous)
MMI.target_scitype(::Type{<:CountingClassifier}) = AbstractVector{<:Finite}
