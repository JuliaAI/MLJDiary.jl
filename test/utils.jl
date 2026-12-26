using DearDiary
using MLJDiary
using Test

function new_database()
    return DearDiary.initialize_database(; file_name=joinpath(mktempdir(), "deardiary.db"))
end
