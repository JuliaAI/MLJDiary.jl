using DearDiary
using MLJ
using MLJDiary
using MLJModels: ConstantClassifier
using StatisticalMeasures
using Test

function new_database()
    return DearDiary.initialize_database(; file_name=joinpath(mktempdir(), "deardiary.db"))
end

succeeded(iteration) = iteration.status_id == Integer(DearDiary.SUCCEEDED)

const X, y = make_moons(60)
