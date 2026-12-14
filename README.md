# CellularAutomataInference.jl

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Fitting cellular automata to data, for models built with `CellularAutomataCore.jl`.

Part of the ecorecipes cellular-automata ecosystem: `CellularAutomataCore.jl` → `CellularAutomataInference.jl`
(fitting), alongside `CategoricalCellularAutomata.jl` (applied category theory) and
`EcologicalCellularAutomata.jl` (model zoo).

## Features

- Priors as `NamedTuple`s of distributions from Distributions.jl, sampled on an unconstrained scale.
- Direct wiring to `CellularAutomataCore.Observation`, `observation_logpdf`, `transition_logpdf` and
  `path_logpdf` through `ca_loglikelihood`, `StateSpaceModel` and `CAStateSpaceModel` with no duplicated
  observation primitives.
- Likelihood-based fitting through the AbstractMCMC interface: a `PosteriorDensity` is a LogDensityProblems
  object, sampled by `AdaptiveMetropolis` (with optional post-warm-up covariance freezing via `adapt_until`)
  or any other AbstractMCMC sampler; `AugmentedModel` and `DataAugmentation` sample parameters together with
  latent variables such as unobserved infection times.
- Sequential Monte Carlo and particle MCMC for partially or noisily observed trajectories:
  `BootstrapParticleFilter` / `smc_filter` / `particle_filter` (adaptive systematic, stratified or
  multinomial resampling with unbiased log-marginal-likelihood estimation and optional trajectory genealogy),
  `PMMH` / `pmmh_sample` (Particle Marginal Metropolis-Hastings), `ParticleGibbs` / `particle_gibbs_sample`
  (Conditional SMC with optional ancestor sampling, PGAS), and `SMC2` / `smc2_sample` (Sequential Monte Carlo
  squared with PMMH rejuvenation, optional automatic inner particle adaptation, and marginal evidence).
- Simulation-based fitting: approximate Bayesian computation by sequential Monte Carlo through ABCdeZ.jl, on a
  simulator or a cellular automaton problem, with model evidence.
- Diagnostics: effective sample sizes, split R-hat and posterior summaries of MCMC chains (`MCMCSamples`,
  `PMMHResult`, `ParticleGibbsResult`) and weighted particles (`ABCPosterior`, `SMC2Result`).

## Installation

The ecosystem packages are not registered, and this package finds its siblings through `[sources]` paths, so
clone them side by side:

```sh
mkdir -p ca && cd ca
git clone https://github.com/ecorecipes/CellularAutomataCore.jl
git clone https://github.com/ecorecipes/CellularAutomataInference.jl
cd CellularAutomataInference.jl
julia --project -e 'using Pkg; Pkg.instantiate()'
```

Requires Julia ≥ 1.13.

## Worked examples

- **Quickstart vignette:** [Quickstart: fitting a spatial SI cellular automaton with PMMH and ABC-SMC](vignettes/01_ca_inference_quickstart/01_ca_inference_quickstart.md) — simulates a small 2D SI cellular automaton with imperfect detection, fits the transmission probability $\beta$ by PMMH and ABC-SMC, and checks parameter recovery.
- **Full field-scale case studies in `EcologicalCellularAutomata.jl`:**
  - [Vignette 32: Fitting Bahia bark scaling of citrus](https://github.com/ecorecipes/EcologicalCellularAutomata.jl/blob/main/vignettes/32_citrus_fitting/32_citrus_fitting.md)
  - [Vignette 33: Fitting flavescence dorée in a vineyard](https://github.com/ecorecipes/EcologicalCellularAutomata.jl/blob/main/vignettes/33_flavescence_doree/33_flavescence_doree.md)

## References

The full bibliography for the ecosystem is `docs/src/references.bib`; the rendered list is the References page
of the documentation.
