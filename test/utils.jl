using DearDiary
using Distributed
using MLJ
using MLJBase
using MLJDiary
using MLJModels: ConstantClassifier
using StatisticalMeasures
using Test

include("models.jl")

function new_database()
    return DearDiary.initialize_database(; file_name=joinpath(mktempdir(), "deardiary.db"))
end

succeeded(iteration) = iteration.status_id == Integer(DearDiary.SUCCEEDED)
failed(iteration) = iteration.status_id == Integer(DearDiary.FAILED)

const X, y = make_moons(60)
