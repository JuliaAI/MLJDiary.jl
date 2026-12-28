using DearDiary
using Distributed
using MLJ
using MLJBase
using MLJDiary
using MLJModels: ConstantClassifier
using Sockets
using StatisticalMeasures
using Test

include("models.jl")

function new_database()
    return DearDiary.initialize_database(; file_name=joinpath(mktempdir(), "deardiary.db"))
end

"""
    with_server(f)

Start a DearDiary server on a free port with a new database, and call `f` with a client.
"""
function with_server(f)
    port, socket = listenany(ip"127.0.0.1", 20000)
    close(socket)
    env_file = joinpath(mktempdir(), ".env")
    write(
        env_file,
        """
        DEARDIARY_PORT=$port
        DEARDIARY_DB_FILE=$(joinpath(mktempdir(), "deardiary.db"))
        DEARDIARY_ENABLE_AUTH=true
        DEARDIARY_JWT_SECRET=a secret only used by the tests
        DEARDIARY_ENABLE_UI=false
        """,
    )
    DearDiary.run(; env_file=env_file)
    try
        f(
            DearDiary.connect(
                "http://127.0.0.1:$port"; username="default", password="default"
            ),
        )
    finally
        DearDiary.stop()
    end
end

succeeded(iteration) = iteration.status_id == Integer(DearDiary.SUCCEEDED)
failed(iteration) = iteration.status_id == Integer(DearDiary.FAILED)

const X, y = make_moons(60)
