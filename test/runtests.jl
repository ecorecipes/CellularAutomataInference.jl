using Test
using Random
using Statistics
using Distributions
using AbstractMCMC: AbstractMCMC
using LogDensityProblems: LogDensityProblems
using CellularAutomataCore
using CellularAutomataInference

@testset "CellularAutomataInference" begin
    include("test_priors.jl")
    include("test_mcmc.jl")
    include("test_abc.jl")
    include("test_statespace.jl")
    include("test_smc.jl")
    include("test_pmcmc.jl")
    include("test_diagnostics.jl")
    include("test_errors.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
