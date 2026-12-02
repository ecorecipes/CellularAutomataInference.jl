using JET
using CellularAutomataInference
using Test

@testset "JET static analysis" begin
    JET.test_package(
        CellularAutomataInference; target_modules = (CellularAutomataInference,),
        toplevel_logger = nothing
    )
end
