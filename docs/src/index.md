# CellularAutomataInference.jl

Fitting cellular automata to data, for models built with `CellularAutomataCore.jl`.

Part of the ecorecipes cellular-automata ecosystem: `CellularAutomataCore.jl` → `CellularAutomataInference.jl`
(fitting), alongside `EcologicalCellularAutomata.jl` (model zoo).

## Three routes to a posterior

**With a tractable likelihood.** When the probability of the data can be written down, sample the posterior by
Markov chain Monte Carlo. A [`PosteriorDensity`](@ref) combines a log-likelihood with priors (a `NamedTuple`
of distributions from Distributions.jl) on an unconstrained scale, as a LogDensityProblems object; wrapped in
`LogDensityModel`, it is sampled through the AbstractMCMC interface by [`AdaptiveMetropolis`](@ref)
[Haario2001](@cite) (with optional post-warm-up covariance freezing via `adapt_until`) or by any other sampler
of that interface. [`ca_loglikelihood`](@ref) wires directly to `CellularAutomataCore`'s `path_logpdf` and
`Observation` / `observation_logpdf` primitives without duplicating observation models.

Data rarely show every step: surveys are months apart, and an infection is seen only once symptoms appear.
The states in between are then latent, and the likelihood sums over them. Data augmentation
[Gibson1998](@cite) samples them instead, alongside the parameters: an [`AugmentedModel`](@ref) states the
joint density of data and latent variables and a move for the latent variables, and
[`DataAugmentation`](@ref) alternates those moves with adaptive Metropolis moves of the parameters.

```julia
using CellularAutomataInference, Distributions, Random

rng = Xoshiro(6)
n = 25
y = 1.5 .+ sqrt(2) .* randn(rng, n)
loglik(θ, z) = sum(logpdf.(Normal.(θ.θ, 1), z)) + sum(logpdf.(Normal.(z, 1), y))
function latent_step!(rng, z, θ)
    for i in eachindex(z)
        z[i] = (θ.θ + y[i]) / 2 + sqrt(0.5) * randn(rng)
    end
    return nothing
end

priors = (θ = Normal(0, 10),)
latent0 = zeros(n)
model = AugmentedModel(loglik, latent_step!, priors, latent0)
chains = sample(rng, model, DataAugmentation(), MCMCThreads(), 2_000, 2)
posterior_summary(chains)
```

**With sequential Monte Carlo and particle MCMC.** For partially or noisily observed stochastic trajectories
whose marginal likelihood is intractable, pair a `CellularAutomataCore.CAProblem` and `Observation` in a
[`CAStateSpaceModel`](@ref) (or supply custom transition and observation functions in a
[`StateSpaceModel`](@ref)):

- [`smc_filter`](@ref) / [`particle_filter`](@ref) with [`BootstrapParticleFilter`](@ref) runs adaptive
  systematic, stratified or multinomial resampling to produce an unbiased marginal-likelihood estimate
  ([`loglikelihood`](@ref)), filtered states and optional ancestor genealogies ([`sample_trajectory`](@ref)).
- [`pmmh_sample`](@ref) / [`PMMH`](@ref) embeds the unbiased particle-filter likelihood inside an exact
  pseudo-marginal Metropolis-Hastings sampler (Andrieu, Doucet & Holenstein 2010).
- [`particle_gibbs_sample`](@ref) / [`ParticleGibbs`](@ref) alternates Conditional SMC ([`csmc_step`](@ref))
  with optional ancestor sampling (PGAS; Lindsten, Jordan & Schön 2014) and parameter updates; unit-spaced
  `ProbabilisticRule` cellular automata automatically supply exact transition log-densities via
  `CellularAutomataCore.transition_logpdf`.
- [`smc2_sample`](@ref) / [`SMC2`](@ref) runs Sequential Monte Carlo squared (Chopin, Jacob &
  Papaspiliopoulos 2013), propagating nested parameter and state particle filters with PMMH rejuvenation,
  optional automatic inner particle count adaptation, and unbiased marginal model evidence.

```julia
using CellularAutomataCore, CellularAutomataInference, Distributions, Random

si = ProbabilisticRule(VonNeumann(1)) do c, nbrs, ctx
    c == 1 && return (Int8(1) => 1.0,)
    q = 1 - (1 - ctx.p.β)^count(==(1), nbrs)
    return (Int8(0) => 1 - q, Int8(1) => q)
end
u0 = zeros(Int8, 3, 3); u0[2, 2] = 1
prob = CAProblem(si, u0, 5, (β = 0.35,); seed = 91)
sol = solve(prob)
obs = Observation(Detection(0.1, 0.9); signal = s -> s == 1)
observations = [simulate_observation(obs, sol.u[k], k - 1; seed = 500 + k) for k in 2:length(sol.u)]

rng = Xoshiro(1)
res = pmmh_sample(rng, prob, obs, observations, (β = Uniform(0, 1),), 250;
                  burnin = 80, nparticles = 60)
pg  = particle_gibbs_sample(rng, prob, obs, observations, (β = Uniform(0, 1),), 250;
                            burnin = 80, nparticles = 25, ancestor_sampling = true)
s2  = smc2_sample(rng, prob, obs, observations, (β = Uniform(0, 1),); ntheta = 50, nx = 30)
```

**By simulation.** When only simulation is practical, [`abc_smc`](@ref) runs approximate Bayesian computation
by sequential Monte Carlo with differential-evolution moves, through ABCdeZ.jl, on a simulator or directly on
a cellular automaton problem, and estimates the model evidence for comparing models. The core's
`abc_rejection` remains the simplest alternative.

```julia
# Continuing with `prob` defined above:
infected(s) = count(==(1), final_state(s))
observed = infected(solve(remake(prob; seed = 99); save_everystep = false))
distance(s, o) = abs(infected(s) - o)
post = abc_smc(prob, (β = Uniform(0, 1),), distance, observed;
               tolerance = 2, nparticles = 100, rng = Xoshiro(1),
               solve_kwargs = (save_everystep = false,))
```

## Checking a fit

[`effective_sample_size`](@ref) [Geyer1992](@cite), split [`rhat`](@ref) [Gelman2013](@cite) and
[`posterior_summary`](@ref) summarise chains (`MCMCSamples`, [`PMMHResult`](@ref),
[`ParticleGibbsResult`](@ref)) and weighted particles ([`ABCPosterior`](@ref), [`SMC2Result`](@ref)).
Before fitting real data, fit data simulated from known parameters and check that they are recovered.

## Worked examples

- **Quickstart tutorial (this package):** [Quickstart: fitting a spatial SI cellular automaton with PMMH and ABC-SMC](tutorials/01_ca_inference_quickstart.md) — simulates a noisy 2D SI cellular automaton, fits $\beta$ by PMMH and ABC-SMC, and checks parameter recovery.
- **Ecological case studies in `EcologicalCellularAutomata.jl`:**
  - [Vignette 32: Fitting Bahia bark scaling of citrus](https://github.com/ecorecipes/EcologicalCellularAutomata.jl/blob/main/vignettes/32_citrus_fitting/32_citrus_fitting.md)
  - [Vignette 33: Fitting flavescence dorée in a vineyard](https://github.com/ecorecipes/EcologicalCellularAutomata.jl/blob/main/vignettes/33_flavescence_doree/33_flavescence_doree.md)
