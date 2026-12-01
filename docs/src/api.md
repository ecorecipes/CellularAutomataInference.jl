# API Reference

## Priors

Priors are `NamedTuple`s of continuous univariate distributions from Distributions.jl, independent of each
other.

```@docs
logprior
rand_prior
```

## Likelihood-based fitting

`sample`, `MCMCSerial`, `MCMCThreads` and `LogDensityModel` are re-exported from AbstractMCMC.jl.

```@docs
PosteriorDensity
constrain
unconstrain
AdaptiveMetropolis
MetropolisTransition
AugmentedModel
DataAugmentation
AugmentedTransition
MCMCSamples
```

## State-space models and observation wiring

`Observation`, `observation_logpdf`, `path_logpdf` and `transition_logpdf` are re-exported from
CellularAutomataCore.jl.

```@docs
ca_loglikelihood
AbstractStateSpaceModel
StateSpaceModel
CAStateSpaceModel
```

## Sequential Monte Carlo (particle filtering)

```@docs
BootstrapParticleFilter
SMCResult
smc_filter
particle_filter
sample_trajectory
loglikelihood
```

## Particle MCMC and SMC²

```@docs
PMMHModel
PMMH
PMMHTransition
PMMHResult
pmmh_sample
csmc_step
ParticleGibbsModel
ParticleGibbs
ParticleGibbsTransition
ParticleGibbsResult
particle_gibbs_sample
SMC2
SMC2Result
smc2_sample
```

## Simulation-based fitting

```@docs
abc_smc
ABCPosterior
```

## Diagnostics

```@docs
effective_sample_size
rhat
posterior_summary
```

## Exceptions

```@docs
CellularAutomataInferenceError
SupportError
ABCFailureError
```

## Module

```@docs
CellularAutomataInference
```
