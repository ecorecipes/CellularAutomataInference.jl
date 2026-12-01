"""
    CellularAutomataInference

Fitting cellular automata to data, for models built with
`CellularAutomataCore.jl`.

- Priors are `NamedTuple`s of continuous univariate distributions from
  Distributions.jl ([`logprior`](@ref), [`rand_prior`](@ref)).
- Likelihood-based fitting goes through the AbstractMCMC interface. A
  [`PosteriorDensity`](@ref) is a LogDensityProblems object on an
  unconstrained scale, so `AbstractMCMC.LogDensityModel` wraps it for
  [`AdaptiveMetropolis`](@ref) or any other sampler of that interface; an
  [`AugmentedModel`](@ref) with [`DataAugmentation`](@ref) samples parameters
  together with latent variables, such as the unobserved infection times
  between surveys. [`ca_loglikelihood`](@ref), [`StateSpaceModel`](@ref) and
  [`CAStateSpaceModel`](@ref) wire directly to `CellularAutomataCore`'s
  `Observation`, `observation_logpdf`, `transition_logpdf` and `path_logpdf`.
- Sequential Monte Carlo and particle MCMC handle partially or noisily
  observed stochastic trajectories without tractable marginal likelihoods:
  [`BootstrapParticleFilter`](@ref) / [`smc_filter`](@ref) /
  [`particle_filter`](@ref) estimate marginal likelihoods and filtered states;
  [`PMMH`](@ref) / [`pmmh_sample`](@ref) runs Particle Marginal
  Metropolis-Hastings; [`ParticleGibbs`](@ref) / [`particle_gibbs_sample`](@ref)
  runs Conditional SMC with optional ancestor sampling (PGAS); and
  [`SMC2`](@ref) / [`smc2_sample`](@ref) runs Sequential Monte Carlo squared
  for online parameter estimation and marginal model evidence.
- Simulation-based fitting is approximate Bayesian computation by sequential
  Monte Carlo through ABCdeZ.jl ([`abc_smc`](@ref)), with model evidence for
  comparing models.
- [`effective_sample_size`](@ref), [`rhat`](@ref) and
  [`posterior_summary`](@ref) summarise chains and weighted particle
  posteriors.

This package depends on `CellularAutomataCore.jl` and on no other package of
the ecosystem.
"""
module CellularAutomataInference

using ABCdeZ: ABCdeZ
using AbstractMCMC: AbstractMCMC, LogDensityModel, MCMCSerial, MCMCThreads, sample
using CellularAutomataCore: CellularAutomataCore, AbstractBackend, AbstractScheme,
                            ArrayBackend, BlockRule, CAProblem, CASolution, EventRule,
                            Gillespie, LocalRule, Observation, Stochastic, Synchronous,
                            advance!, allocate_state, check_problem, current_state,
                            final_state, observation_logpdf, path_logpdf, remake,
                            set_state!, solve, supports, transition_logpdf
using Distributions: Distributions, ContinuousUnivariateDistribution, loglikelihood, logpdf
using LinearAlgebra: I, LowerTriangular, Symmetric, cholesky
using LogDensityProblems: LogDensityProblems
using Random: AbstractRNG, shuffle!
using Statistics: mean, quantile, std, var

# Priors
export logprior, rand_prior
# Likelihood-based fitting through AbstractMCMC
export PosteriorDensity, constrain, unconstrain
export AdaptiveMetropolis, MetropolisTransition, MCMCSamples
export AugmentedModel, DataAugmentation, AugmentedTransition
export sample, MCMCSerial, MCMCThreads, LogDensityModel
# Direct CellularAutomataCore observation / path likelihood wiring and state-space models
export Observation, observation_logpdf, path_logpdf, transition_logpdf
export ca_loglikelihood, AbstractStateSpaceModel, StateSpaceModel, CAStateSpaceModel
# Sequential Monte Carlo (particle filtering)
export BootstrapParticleFilter, SMCResult, smc_filter, particle_filter, sample_trajectory,
       loglikelihood
# Particle MCMC and SMC²
export PMMH, PMMHModel, PMMHTransition, PMMHResult, pmmh_sample
export csmc_step, ParticleGibbs, ParticleGibbsModel, ParticleGibbsTransition,
       ParticleGibbsResult, particle_gibbs_sample
export SMC2, SMC2Result, smc2_sample
# Simulation-based fitting through ABCdeZ
export abc_smc, ABCPosterior
# Diagnostics
export effective_sample_size, rhat, posterior_summary
# Exceptions
export CellularAutomataInferenceError, SupportError, ABCFailureError

include("errors.jl")
include("priors.jl")
include("mcmc.jl")
include("abc.jl")
include("statespace.jl")
include("smc.jl")
include("pmcmc.jl")
include("diagnostics.jl")

end # module
