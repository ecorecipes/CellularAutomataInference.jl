# Particle MCMC and sequential parameter estimation:
# - PMMH: Particle Marginal Metropolis-Hastings (Andrieu, Doucet & Holenstein 2010),
#   implementing AbstractMCMC.AbstractSampler and returning MCMCSamples or PMMHResult.
# - ParticleGibbs: Particle Gibbs with Conditional SMC and optional Ancestor Sampling
#   (PGAS; Lindsten, Jordan & Schön 2014), implementing AbstractMCMC.AbstractSampler.
# - SMC2: Sequential Monte Carlo squared (Chopin, Jacob & Papaspiliopoulos 2013) with
#   incremental predictive weighting, PMMH rejuvenation, and exchange-step Nx adaptation.

# ------------------------------------------------------------------ proposal covariance helpers

function _validate_proposal_cov(cov::Nothing)
    return nothing
end
function _validate_proposal_cov(cov::Real)
    cov > 0 && isfinite(cov) ||
        throw(ArgumentError("scalar proposal_cov must be finite and positive, got $cov"))
    return Float64(cov)
end
function _validate_proposal_cov(cov::AbstractVector{<:Real})
    isempty(cov) && throw(ArgumentError("vector proposal_cov must be non-empty"))
    all(x -> x > 0 && isfinite(x), cov) ||
        throw(ArgumentError("all entries of vector proposal_cov must be finite and positive"))
    return Float64.(collect(cov))
end
function _validate_proposal_cov(cov::AbstractMatrix{<:Real})
    size(cov, 1) == size(cov, 2) && size(cov, 1) >= 1 ||
        throw(ArgumentError("matrix proposal_cov must be non-empty and square, got size $(size(cov))"))
    M = Float64.(Matrix(cov))
    # Verify positive definiteness early.
    cholesky(Symmetric(M))
    return M
end

function _proposal_cholesky(::Nothing, d::Int)
    return nothing
end
function _proposal_cholesky(v::Float64, d::Int)
    return LowerTriangular(Matrix{Float64}(sqrt(v) * I, d, d))
end
function _proposal_cholesky(v::Vector{Float64}, d::Int)
    length(v) == d ||
        throw(ArgumentError("vector proposal_cov has length $(length(v)), expected $d"))
    L = zeros(Float64, d, d)
    for i in 1:d
        L[i, i] = sqrt(v[i])
    end
    return LowerTriangular(L)
end
function _proposal_cholesky(M::Matrix{Float64}, d::Int)
    size(M, 1) == d ||
        throw(ArgumentError("matrix proposal_cov has size $(size(M)), expected ($d, $d)"))
    return cholesky(Symmetric(M)).L
end

function _init_am_state(y::Vector{Float64}, lp::Float64, proposal_cov)
    s = _AMState(y, lp)
    if proposal_cov !== nothing
        s.frozen_L = _proposal_cholesky(proposal_cov, length(y))
    end
    return s
end

function _per_param_ess(samples::MCMCSamples)
    n = length(samples)
    return NamedTuple{Tuple(samples.names)}(Tuple(n >= 4 ?
                                                  effective_sample_size(samples, k) :
                                                  NaN for k in samples.names))
end

# ------------------------------------------------------------------ PMMH

"""
    PMMHModel(ssm::AbstractStateSpaceModel, priors::NamedTuple)

An `AbstractMCMC.AbstractModel` pairing a state-space model `ssm`
([`StateSpaceModel`](@ref) or [`CAStateSpaceModel`](@ref)) with independent
continuous priors `priors` for sampling via [`PMMH`](@ref).
"""
struct PMMHModel{M<:AbstractStateSpaceModel,P<:NamedTuple} <: AbstractMCMC.AbstractModel
    ssm::M
    priors::P
    function PMMHModel(ssm::AbstractStateSpaceModel, priors::NamedTuple)
        _check_priors(priors)
        return new{typeof(ssm),typeof(priors)}(ssm, priors)
    end
end

"""
    PMMH(; nparticles=100, resampling=:systematic, ess_threshold=0.5,
         store_trajectories=false, proposal_cov=nothing, adapt_after=50,
         adapt_until=nothing, init_scale=0.1, epsilon=1e-6)
    PMMH(pf::BootstrapParticleFilter; proposal_cov=nothing, adapt_after=50,
         adapt_until=nothing, init_scale=0.1, epsilon=1e-6)

Particle Marginal Metropolis-Hastings sampler (Andrieu, Doucet & Holenstein
2010), an `AbstractMCMC.AbstractSampler` for a [`PMMHModel`](@ref).

At each iteration, a parameter vector is proposed on the unconstrained scale
and scored using the unbiased log-marginal-likelihood estimate from
[`smc_filter`](@ref); the cached estimate for the current state is retained
between proposals so the Markov chain targets the exact marginal posterior
``p(\\theta \\mid y_{1:T})``. Provide `proposal_cov` (positive scalar variance,
diagonal variance vector, or positive-definite covariance matrix on the
unconstrained scale) for a fixed Gaussian random walk, or leave
`proposal_cov=nothing` to adapt the covariance and freeze it after
`adapt_until` iterations.
"""
struct PMMH <: AbstractMCMC.AbstractSampler
    pf::BootstrapParticleFilter
    metropolis::AdaptiveMetropolis
    proposal_cov::Union{Nothing,Float64,Vector{Float64},Matrix{Float64}}
    function PMMH(pf::BootstrapParticleFilter; proposal_cov=nothing,
                  adapt_after::Integer=50, adapt_until::Union{Nothing,Integer}=nothing,
                  init_scale::Real=0.1, epsilon::Real=1e-6)
        pcov = _validate_proposal_cov(proposal_cov)
        am = AdaptiveMetropolis(; adapt_after, adapt_until, init_scale, epsilon)
        return new(pf, am, pcov)
    end
end

function PMMH(; nparticles::Integer=100, resampling::Symbol=:systematic,
              ess_threshold::Real=0.5, store_trajectories::Bool=false, kwargs...)
    pf = BootstrapParticleFilter(; nparticles, resampling, ess_threshold,
                                 store_trajectories)
    return PMMH(pf; kwargs...)
end

"""
    PMMHTransition

One state of a [`PMMH`](@ref) chain: `params` (`NamedTuple`), the SMC
`loglikelihood` estimate, constrained `logprior`, unconstrained `logdensity`
(posterior estimate), whether the move was `accepted`, and the sampled latent
trajectory `record` (or `nothing` when `store_trajectories=false`).
"""
struct PMMHTransition{T,R}
    params::T
    loglikelihood::Float64
    logprior::Float64
    logdensity::Float64
    accepted::Bool
    record::R
end

mutable struct _PMMHState{R}
    am::_AMState
    ll::Float64
    lprior::Float64
    record::R
end

"""
    PMMHResult

Structured result of [`pmmh_sample`](@ref) (or `sample(..., chain_type=PMMHResult)`):

- `samples`: [`MCMCSamples`](@ref) holding the kept parameter draws (indexable
  via `res[:β]`).
- `loglikelihood`: trace of SMC log-marginal-likelihood estimates.
- `logprior`: trace of constrained log-prior densities.
- `logposterior`: trace of unconstrained log-posterior estimates.
- `acceptance`: acceptance rate over kept iterations.
- `ess`: `NamedTuple` of per-parameter effective sample sizes.
- `trajectories`: stored latent trajectories (empty unless
  `store_trajectories=true`).
- `nparticles`: number of SMC state particles used per evaluation.
- `burnin`: number of initial iterations discarded.
"""
struct PMMHResult
    samples::MCMCSamples
    loglikelihood::Vector{Float64}
    logprior::Vector{Float64}
    logposterior::Vector{Float64}
    acceptance::Float64
    ess::NamedTuple
    trajectories::Vector{Any}
    nparticles::Int
    burnin::Int
end

Base.getindex(r::PMMHResult, name::Symbol) = r.samples[name]
Base.length(r::PMMHResult) = length(r.samples)
function Base.show(io::IO, r::PMMHResult)
    return print(io, "PMMHResult: ", length(r), " iterations of ",
                 join(r.samples.names, ", "), " (", r.nparticles,
                 " particles); acceptance ", round(r.acceptance; digits=3))
end

function _pmmh_initial_draw(rng::AbstractRNG, model::PMMHModel, pf::BootstrapParticleFilter,
                            initial_params)
    if initial_params !== nothing
        initial_params isa NamedTuple ||
            throw(ArgumentError("initial_params must be a NamedTuple of the parameters"))
        _check_start(model.priors, initial_params)
        y = _unconstrain(model.priors, initial_params)
        θ = _constrain(model.priors, y)
        res = smc_filter(rng, model.ssm, θ, pf)
        lp = _logprior_unconstrained(model.priors, y) + res.loglikelihood
        _check_finite_start(lp)
        return y, θ, res, lp
    end
    for _ in 1:25
        θ = rand_prior(rng, model.priors)
        y = _unconstrain(model.priors, θ)
        res = smc_filter(rng, model.ssm, θ, pf)
        lp = _logprior_unconstrained(model.priors, y) + res.loglikelihood
        isfinite(lp) && return y, θ, res, lp
    end
    return throw(SupportError("the initial PMMH log posterior", -Inf,
                              "could not find a finite-likelihood starting point from the prior; pass initial_params"))
end

function AbstractMCMC.step(rng::AbstractRNG, model::PMMHModel, sampler::PMMH;
                           initial_params=nothing, kwargs...)
    y, θ, res, lp = _pmmh_initial_draw(rng, model, sampler.pf, initial_params)
    lprior = logprior(model.priors, θ)
    rec = sampler.pf.store_trajectories ? sample_trajectory(rng, res) : nothing
    am = _init_am_state(y, lp, sampler.proposal_cov)
    state = _PMMHState{Any}(am, res.loglikelihood, lprior, rec)
    return PMMHTransition(θ, res.loglikelihood, lprior, lp, true, rec), state
end

function AbstractMCMC.step(rng::AbstractRNG, model::PMMHModel, sampler::PMMH,
                           state::_PMMHState; kwargs...)
    am = state.am
    y′ = _am_proposal(rng, am, sampler.metropolis)
    lpu′ = _logprior_unconstrained(model.priors, y′)
    moved = false
    if isfinite(lpu′)
        θ′ = _constrain(model.priors, y′)
        res′ = smc_filter(rng, model.ssm, θ′, sampler.pf)
        ll′ = res′.loglikelihood
        lp′ = isfinite(ll′) ? lpu′ + ll′ : -Inf
        if isfinite(lp′) && log(rand(rng)) < lp′ - am.lp
            am.y = y′
            am.lp = lp′
            am.accepted += 1
            state.ll = ll′
            state.lprior = logprior(model.priors, θ′)
            if sampler.pf.store_trajectories
                state.record = sample_trajectory(rng, res′)
            end
            moved = true
        end
    end
    if sampler.proposal_cov === nothing
        _am_finish_step!(am, sampler.metropolis)
    else
        am.steps += 1
    end
    θ_curr = _constrain(model.priors, am.y)
    return PMMHTransition(θ_curr, state.ll, state.lprior, am.lp, moved, state.record), state
end

for C in (Any, MCMCSamples)
    @eval function AbstractMCMC.bundle_samples(ts::Vector{<:PMMHTransition},
                                               model::PMMHModel, sampler::PMMH, state,
                                               ::Type{$C}; kwargs...)
        recs = sampler.pf.store_trajectories ? Any[t.record for t in ts] : Any[]
        return _bundle(ts, recs)
    end
end

function AbstractMCMC.bundle_samples(ts::Vector{<:PMMHTransition}, model::PMMHModel,
                                     sampler::PMMH, state, ::Type{PMMHResult};
                                     burnin::Union{Nothing,Integer}=nothing,
                                     discard_initial::Integer=0, kwargs...)
    recs = sampler.pf.store_trajectories ? Any[t.record for t in ts] : Any[]
    samples = _bundle(ts, recs)
    lls = [t.loglikelihood for t in ts]
    lps = [t.logprior for t in ts]
    bi = burnin === nothing ? Int(discard_initial) : Int(burnin)
    return PMMHResult(samples, lls, lps, copy(samples.logdensity), samples.acceptance,
                      _per_param_ess(samples), recs, sampler.pf.nparticles, bi)
end

"""
    pmmh_sample(rng, ssm::AbstractStateSpaceModel, priors, niter;
                burnin=0, thinning=1, nparticles=100, resampling=:systematic,
                ess_threshold=0.5, store_trajectories=false, proposal_cov=nothing,
                adapt_after=50, adapt_until=nothing, init_scale=0.1, epsilon=1e-6,
                initial_params=nothing) -> PMMHResult
    pmmh_sample(rng, prob::CAProblem, obs, observations, priors, niter;
                obs_times=nothing, parameters=identity, init_state=nothing,
                alg=get(prob.kwargs, :alg, Synchronous()),
                backend=get(prob.kwargs, :backend, ArrayBackend(; threaded=false)),
                solve_kwargs=NamedTuple(), kwargs...) -> PMMHResult

Sample the marginal parameter posterior ``p(\\theta \\mid y_{1:T})`` of `ssm`
(or directly of a `CAProblem` paired with a `CellularAutomataCore.Observation`
model `obs`) using Particle Marginal Metropolis-Hastings ([`PMMH`](@ref)).

When `proposal_cov === nothing`, `adapt_until === nothing`, and
`burnin >= adapt_after`, covariance adaptation is automatically frozen at the
end of `burnin` so all kept draws come from a time-homogeneous Markov chain.
Returns a [`PMMHResult`](@ref).
"""
function pmmh_sample(rng::AbstractRNG, ssm::AbstractStateSpaceModel, priors::NamedTuple,
                     niter::Integer; burnin::Integer=0, thinning::Integer=1,
                     nparticles::Integer=100, resampling::Symbol=:systematic,
                     ess_threshold::Real=0.5, store_trajectories::Bool=false,
                     proposal_cov=nothing, adapt_after::Integer=50,
                     adapt_until::Union{Nothing,Integer}=nothing, init_scale::Real=0.1,
                     epsilon::Real=1e-6, initial_params=nothing)
    niter >= 1 || throw(ArgumentError("niter must be at least 1, got $niter"))
    burnin >= 0 || throw(ArgumentError("burnin must be non-negative, got $burnin"))
    thinning >= 1 || throw(ArgumentError("thinning must be at least 1, got $thinning"))
    eff_adapt_until = if proposal_cov === nothing && adapt_until === nothing &&
                         burnin >= adapt_after
        Int(burnin)
    else
        adapt_until
    end
    sampler = PMMH(; nparticles, resampling, ess_threshold, store_trajectories,
                   proposal_cov, adapt_after, adapt_until=eff_adapt_until, init_scale,
                   epsilon)
    model = PMMHModel(ssm, priors)
    return sample(rng, model, sampler, Int(niter); chain_type=PMMHResult,
                  discard_initial=Int(burnin), burnin=Int(burnin), thinning=Int(thinning),
                  initial_params=initial_params, progress=false)
end

function pmmh_sample(rng::AbstractRNG, prob::CAProblem, obs, observations::AbstractVector,
                     priors::NamedTuple, niter::Integer; obs_times=nothing,
                     parameters=identity, init_state=nothing,
                     alg::AbstractScheme=get(prob.kwargs, :alg, Synchronous()),
                     backend::AbstractBackend=get(prob.kwargs, :backend,
                                                  ArrayBackend(; threaded=false)),
                     solve_kwargs::NamedTuple=NamedTuple(), kwargs...)
    ssm = CAStateSpaceModel(prob, obs, observations; obs_times, parameters, init_state,
                            alg, backend, solve_kwargs)
    return pmmh_sample(rng, ssm, priors, niter; kwargs...)
end

# ------------------------------------------------------------------ Particle Gibbs (CSMC / PGAS)

"""
    csmc_step(rng, ssm::AbstractStateSpaceModel, θ, ref_trajectory;
              nparticles=50, resampling=:systematic,
              ancestor_sampling=true) -> Vector

Execute one Conditional Sequential Monte Carlo (CSMC) sweep targeting
``p(x_{1:T} \\mid y_{1:T}, \\theta)``, keeping `ref_trajectory` fixed as
particle 1 while propagating `nparticles - 1` free particles.

When `ancestor_sampling=true` (PGAS; Lindsten, Jordan & Schön 2014), the
ancestor of particle 1 at each step ``t \\ge 2`` is resampled according to
``W_{t-1}^{(k)} p(x_t^* \\mid x_{t-1}^{(k)}, \\theta)`` to mitigate path
degeneracy (requires transition log-densities on `ssm`). Conditional
resampling is exact for `:systematic`, `:stratified`, and `:multinomial`.
"""
function csmc_step(rng::AbstractRNG, ssm::AbstractStateSpaceModel, θ,
                   ref_trajectory::AbstractVector; nparticles::Integer=50,
                   resampling::Symbol=:systematic, ancestor_sampling::Bool=true)
    N = Int(nparticles)
    N >= 2 || throw(ArgumentError("csmc_step requires nparticles >= 2, got $N"))
    _check_resampling(resampling)
    T = length(ssm)
    length(ref_trajectory) == T ||
        throw(ArgumentError("ref_trajectory must have length $T, got $(length(ref_trajectory))"))
    if ancestor_sampling && !_has_transition_logpdf(ssm)
        throw(ArgumentError("ancestor_sampling=true requires transition_logpdf on the state-space model; pass ancestor_sampling=false or provide transition_logpdf"))
    end

    ctx = _filter_context(ssm, θ)
    X = typeof(ref_trajectory[1])
    states = Vector{Vector{X}}(undef, T)
    ancestors = Vector{Vector{Int}}(undef, T)

    lw = Vector{Float64}(undef, N)
    w = Vector{Float64}(undef, N)
    log_as = ancestor_sampling ? Vector{Float64}(undef, N) : Float64[]
    w_as = ancestor_sampling ? Vector{Float64}(undef, N) : Float64[]

    # Step t = 1
    x1 = Vector{X}(undef, N)
    x1[1] = ref_trajectory[1]
    for i in 2:N
        x1[i] = _init_particle(rng, ssm, θ, ctx)
    end
    states[1] = x1
    ancestors[1] = collect(1:N)
    for i in 1:N
        lw[i] = _safe_logpdf(_step_obs_logpdf(ssm, x1[i], θ, 1, ctx))
    end
    lse = _normalise_logweights!(w, lw)
    if !isfinite(lse)
        fill!(w, 0.0)
        w[1] = 1.0
        fill!(lw, -Inf)
        lw[1] = 0.0
    end

    # Steps t = 2:T
    for t in 2:T
        prev = states[t - 1]
        anchor = 1
        if ancestor_sampling
            x_ref_t = ref_trajectory[t]
            for k in 1:N
                tl = _safe_logpdf(_step_transition_logpdf(ssm, prev[k], x_ref_t, θ, t, ctx))
                log_as[k] = lw[k] + tl
            end
            lse_as = _normalise_logweights!(w_as, log_as)
            anchor = isfinite(lse_as) ? _draw_categorical(rng, w_as) : 1
        end
        anc = _conditional_resample(rng, w, anchor, resampling)
        ancestors[t] = anc

        xt = Vector{X}(undef, N)
        xt[1] = ref_trajectory[t]
        for i in 2:N
            xt[i] = _transition_particle(rng, ssm, prev[anc[i]], θ, t, ctx)
        end
        states[t] = xt
        for i in 1:N
            lw[i] = _safe_logpdf(_step_obs_logpdf(ssm, xt[i], θ, t, ctx))
        end
        lse = _normalise_logweights!(w, lw)
        if !isfinite(lse)
            fill!(w, 0.0)
            w[1] = 1.0
            fill!(lw, -Inf)
            lw[1] = 0.0
        end
    end

    b = _draw_categorical(rng, w)
    path = Vector{X}(undef, T)
    path[T] = states[T][b]
    for t in T:-1:2
        b = ancestors[t][b]
        path[t - 1] = states[t - 1][b]
    end
    return path
end

"""
    ParticleGibbsModel(ssm::AbstractStateSpaceModel, priors::NamedTuple;
                       param_step=nothing)

An `AbstractMCMC.AbstractModel` for [`ParticleGibbs`](@ref). If `param_step` is
provided, it must be a callable `(rng, θ, trajectory) -> NamedTuple` leaving
``p(\\theta \\mid x_{1:T}, y_{1:T})`` invariant (for example a conjugate Gibbs
update). Otherwise, automatic Metropolis-Hastings updates are performed against
the exact joint density of `ssm` (requiring `init_logpdf` and
`transition_logpdf`, which are supplied automatically for unit-spaced
`ProbabilisticRule` [`CAStateSpaceModel`](@ref)s).
"""
struct ParticleGibbsModel{M<:AbstractStateSpaceModel,P<:NamedTuple,PS} <:
       AbstractMCMC.AbstractModel
    ssm::M
    priors::P
    param_step::PS
    function ParticleGibbsModel(ssm::AbstractStateSpaceModel, priors::NamedTuple;
                                param_step=nothing)
        _check_priors(priors)
        if param_step === nothing && !_has_joint_logpdf(ssm)
            throw(ArgumentError("ParticleGibbsModel without param_step requires both init_logpdf and transition_logpdf on ssm (or a unit-spaced ProbabilisticRule CAStateSpaceModel)"))
        end
        return new{typeof(ssm),typeof(priors),typeof(param_step)}(ssm, priors, param_step)
    end
end

"""
    ParticleGibbs(; nparticles=50, ancestor_sampling=true, resampling=:systematic,
                  parameter_steps=1, proposal_cov=nothing, adapt_after=50,
                  adapt_until=nothing, init_scale=0.1, epsilon=1e-6,
                  store_trajectories=true)

Particle Gibbs sampler with Conditional SMC and optional Ancestor Sampling
(PGAS; Lindsten, Jordan & Schön 2014), an `AbstractMCMC.AbstractSampler` for a
[`ParticleGibbsModel`](@ref). Each iteration updates the latent trajectory via
[`csmc_step`](@ref) and then updates the parameters given that trajectory via
either the model's `param_step` or `parameter_steps` Metropolis-Hastings moves.
"""
struct ParticleGibbs <: AbstractMCMC.AbstractSampler
    nparticles::Int
    ancestor_sampling::Bool
    resampling::Symbol
    parameter_steps::Int
    metropolis::AdaptiveMetropolis
    proposal_cov::Union{Nothing,Float64,Vector{Float64},Matrix{Float64}}
    store_trajectories::Bool
    function ParticleGibbs(; nparticles::Integer=50, ancestor_sampling::Bool=true,
                           resampling::Symbol=:systematic, parameter_steps::Integer=1,
                           proposal_cov=nothing, adapt_after::Integer=50,
                           adapt_until::Union{Nothing,Integer}=nothing,
                           init_scale::Real=0.1, epsilon::Real=1e-6,
                           store_trajectories::Bool=true)
        nparticles >= 2 || throw(ArgumentError("nparticles must be at least 2"))
        _check_resampling(resampling)
        parameter_steps >= 1 || throw(ArgumentError("parameter_steps must be at least 1"))
        pcov = _validate_proposal_cov(proposal_cov)
        am = AdaptiveMetropolis(; adapt_after, adapt_until, init_scale, epsilon)
        return new(Int(nparticles), ancestor_sampling, resampling, Int(parameter_steps), am,
                   pcov, store_trajectories)
    end
end

"""
    ParticleGibbsTransition

One state of a [`ParticleGibbs`](@ref) chain: `params`, `logdensity`
(unconstrained joint log-posterior when available, otherwise unconstrained
prior plus observation log-likelihood), whether the parameter move was
`accepted`, and the sampled latent trajectory `record` (or `nothing`).
"""
struct ParticleGibbsTransition{T,R}
    params::T
    logdensity::Float64
    accepted::Bool
    record::R
end

mutable struct _PGState{X}
    trajectory::Vector{X}
    am::_AMState
end

"""
    ParticleGibbsResult

Structured result of [`particle_gibbs_sample`](@ref) (or
`sample(..., chain_type=ParticleGibbsResult)`):

- `samples`: [`MCMCSamples`](@ref) holding kept parameter draws.
- `trajectories`: sampled latent trajectories at each kept iteration (empty
  when `store_trajectories=false`).
- `logposterior`: trace of log-posterior values.
- `acceptance`: parameter update acceptance rate (`1.0` for exact Gibbs
  `param_step`).
- `ess`: `NamedTuple` of per-parameter effective sample sizes.
- `nparticles`: number of CSMC particles.
- `ancestor_sampling`: whether PGAS ancestor sampling was enabled.
- `burnin`: number of discarded warm-up iterations.
"""
struct ParticleGibbsResult
    samples::MCMCSamples
    trajectories::Vector{Any}
    logposterior::Vector{Float64}
    acceptance::Float64
    ess::NamedTuple
    nparticles::Int
    ancestor_sampling::Bool
    burnin::Int
end

Base.getindex(r::ParticleGibbsResult, name::Symbol) = r.samples[name]
Base.length(r::ParticleGibbsResult) = length(r.samples)
function Base.show(io::IO, r::ParticleGibbsResult)
    mode = r.ancestor_sampling ? "PGAS" : "CSMC"
    return print(io, "ParticleGibbsResult(", mode, ", ", r.nparticles, " particles): ",
                 length(r), " iterations of ", join(r.samples.names, ", "),
                 "; acceptance ", round(r.acceptance; digits=3))
end

function _pg_logposterior(model::ParticleGibbsModel, y::AbstractVector,
                          traj::AbstractVector)
    lpu = _logprior_unconstrained(model.priors, y)
    isfinite(lpu) || return -Inf
    θ = _constrain(model.priors, y)
    if _has_joint_logpdf(model.ssm)
        jl = _joint_logpdf(model.ssm, traj, θ)
        return isfinite(jl) ? lpu + jl : -Inf
    end
    ctx = _filter_context(model.ssm, θ)
    ol = 0.0
    for t in 1:length(model.ssm)
        s = _safe_logpdf(_step_obs_logpdf(model.ssm, traj[t], θ, t, ctx))
        s == -Inf && return -Inf
        ol += s
    end
    return lpu + ol
end

function AbstractMCMC.step(rng::AbstractRNG, model::ParticleGibbsModel,
                           sampler::ParticleGibbs; initial_params=nothing,
                           initial_trajectory=nothing, kwargs...)
    if sampler.ancestor_sampling && !_has_transition_logpdf(model.ssm)
        throw(ArgumentError("ParticleGibbs with ancestor_sampling=true requires transition_logpdf on the state-space model; pass ancestor_sampling=false or provide transition_logpdf"))
    end
    pf_init = BootstrapParticleFilter(; nparticles=sampler.nparticles,
                                      resampling=sampler.resampling,
                                      store_trajectories=true)
    y, θ, traj = if initial_trajectory !== nothing
        length(initial_trajectory) == length(model.ssm) ||
            throw(ArgumentError("initial_trajectory must have length $(length(model.ssm))"))
        y0 = if initial_params === nothing
            _unconstrain(model.priors, rand_prior(rng, model.priors))
        else
            initial_params isa NamedTuple ||
                throw(ArgumentError("initial_params must be a NamedTuple of the parameters"))
            _check_start(model.priors, initial_params)
            _unconstrain(model.priors, initial_params)
        end
        (y0, _constrain(model.priors, y0), collect(initial_trajectory))
    else
        y0, θ0, res0, _ = _pmmh_initial_draw(rng, PMMHModel(model.ssm, model.priors),
                                             pf_init, initial_params)
        (y0, θ0, sample_trajectory(rng, res0))
    end
    lp = _pg_logposterior(model, y, traj)
    _check_finite_start(lp)
    am = _init_am_state(y, lp, sampler.proposal_cov)
    state = _PGState(traj, am)
    rec = sampler.store_trajectories ? copy(traj) : nothing
    return ParticleGibbsTransition(θ, lp, true, rec), state
end

function AbstractMCMC.step(rng::AbstractRNG, model::ParticleGibbsModel,
                           sampler::ParticleGibbs, state::_PGState; kwargs...)
    am = state.am
    θ_curr = _constrain(model.priors, am.y)
    traj = csmc_step(rng, model.ssm, θ_curr, state.trajectory;
                     nparticles=sampler.nparticles, resampling=sampler.resampling,
                     ancestor_sampling=sampler.ancestor_sampling)
    state.trajectory = traj

    moved = false
    if model.param_step !== nothing
        θ_new = model.param_step(rng, θ_curr, traj)
        θ_new isa NamedTuple ||
            throw(ArgumentError("param_step must return a NamedTuple, got $(typeof(θ_new))"))
        _check_names(model.priors, θ_new)
        am.y = _unconstrain(model.priors, θ_new)
        am.lp = _pg_logposterior(model, am.y, traj)
        am.accepted += 1
        am.steps += 1
        moved = true
    else
        target = y -> _pg_logposterior(model, y, traj)
        am.lp = target(am.y)
        for _ in 1:(sampler.parameter_steps)
            y′ = _am_proposal(rng, am, sampler.metropolis)
            lp′ = target(y′)
            if isfinite(lp′) && log(rand(rng)) < lp′ - am.lp
                am.y = y′
                am.lp = lp′
                am.accepted += 1
                moved = true
            end
            if sampler.proposal_cov === nothing
                _am_finish_step!(am, sampler.metropolis)
            else
                am.steps += 1
            end
        end
    end
    θ_out = _constrain(model.priors, am.y)
    rec = sampler.store_trajectories ? copy(traj) : nothing
    return ParticleGibbsTransition(θ_out, am.lp, moved, rec), state
end

for C in (Any, MCMCSamples)
    @eval function AbstractMCMC.bundle_samples(ts::Vector{<:ParticleGibbsTransition},
                                               model::ParticleGibbsModel,
                                               sampler::ParticleGibbs, state, ::Type{$C};
                                               kwargs...)
        recs = sampler.store_trajectories ? Any[t.record for t in ts] : Any[]
        return _bundle(ts, recs)
    end
end

function AbstractMCMC.bundle_samples(ts::Vector{<:ParticleGibbsTransition},
                                     model::ParticleGibbsModel, sampler::ParticleGibbs,
                                     state, ::Type{ParticleGibbsResult};
                                     burnin::Union{Nothing,Integer}=nothing,
                                     discard_initial::Integer=0, kwargs...)
    recs = sampler.store_trajectories ? Any[t.record for t in ts] : Any[]
    samples = _bundle(ts, recs)
    bi = burnin === nothing ? Int(discard_initial) : Int(burnin)
    return ParticleGibbsResult(samples, recs, copy(samples.logdensity), samples.acceptance,
                               _per_param_ess(samples), sampler.nparticles,
                               sampler.ancestor_sampling, bi)
end

"""
    particle_gibbs_sample(rng, ssm::AbstractStateSpaceModel, priors, niter;
                          burnin=0, thinning=1, nparticles=50,
                          ancestor_sampling=true, resampling=:systematic,
                          param_step=nothing, parameter_steps=1,
                          proposal_cov=nothing, adapt_after=50, adapt_until=nothing,
                          init_scale=0.1, epsilon=1e-6, initial_params=nothing,
                          initial_trajectory=nothing,
                          store_trajectories=true) -> ParticleGibbsResult
    particle_gibbs_sample(rng, prob::CAProblem, obs, observations, priors, niter;
                          obs_times=nothing, parameters=identity, init_state=nothing,
                          alg=get(prob.kwargs, :alg, Synchronous()),
                          backend=get(prob.kwargs, :backend, ArrayBackend(; threaded=false)),
                          solve_kwargs=NamedTuple(), kwargs...) -> ParticleGibbsResult

Jointly sample parameters and latent trajectories of `ssm` (or directly of a
`CAProblem` paired with a `CellularAutomataCore.Observation` model) using
Particle Gibbs ([`ParticleGibbs`](@ref)) with Conditional SMC and optional
ancestor sampling (PGAS). Returns a [`ParticleGibbsResult`](@ref).
"""
function particle_gibbs_sample(rng::AbstractRNG, ssm::AbstractStateSpaceModel,
                               priors::NamedTuple, niter::Integer; burnin::Integer=0,
                               thinning::Integer=1, nparticles::Integer=50,
                               ancestor_sampling::Bool=true, resampling::Symbol=:systematic,
                               param_step=nothing, parameter_steps::Integer=1,
                               proposal_cov=nothing, adapt_after::Integer=50,
                               adapt_until::Union{Nothing,Integer}=nothing,
                               init_scale::Real=0.1, epsilon::Real=1e-6,
                               initial_params=nothing, initial_trajectory=nothing,
                               store_trajectories::Bool=true)
    niter >= 1 || throw(ArgumentError("niter must be at least 1, got $niter"))
    burnin >= 0 || throw(ArgumentError("burnin must be non-negative, got $burnin"))
    thinning >= 1 || throw(ArgumentError("thinning must be at least 1, got $thinning"))
    eff_adapt_until = if proposal_cov === nothing && adapt_until === nothing &&
                         burnin >= adapt_after
        Int(burnin)
    else
        adapt_until
    end
    sampler = ParticleGibbs(; nparticles, ancestor_sampling, resampling, parameter_steps,
                            proposal_cov, adapt_after, adapt_until=eff_adapt_until,
                            init_scale, epsilon, store_trajectories)
    model = ParticleGibbsModel(ssm, priors; param_step)
    return sample(rng, model, sampler, Int(niter); chain_type=ParticleGibbsResult,
                  discard_initial=Int(burnin), burnin=Int(burnin), thinning=Int(thinning),
                  initial_params=initial_params, initial_trajectory=initial_trajectory,
                  progress=false)
end

function particle_gibbs_sample(rng::AbstractRNG, prob::CAProblem, obs,
                               observations::AbstractVector, priors::NamedTuple,
                               niter::Integer; obs_times=nothing, parameters=identity,
                               init_state=nothing,
                               alg::AbstractScheme=get(prob.kwargs, :alg, Synchronous()),
                               backend::AbstractBackend=get(prob.kwargs, :backend,
                                                            ArrayBackend(; threaded=false)),
                               solve_kwargs::NamedTuple=NamedTuple(), kwargs...)
    ssm = CAStateSpaceModel(prob, obs, observations; obs_times, parameters, init_state,
                            alg, backend, solve_kwargs)
    return particle_gibbs_sample(rng, ssm, priors, niter; kwargs...)
end

# ------------------------------------------------------------------ SMC²

"""
    SMC2(; ntheta=100, nx=50, ess_threshold=0.5, nx_ess_threshold=0.5,
         resampling=:systematic, rejuvenation_steps=1, adapt_nx=true,
         min_acceptance=0.2, max_nx=nothing, epsilon=1e-6)

Configuration for Sequential Monte Carlo squared (Chopin, Jacob &
Papaspiliopoulos 2013):

- `ntheta`: number of outer parameter particles ``N_\\theta \\ge 2``.
- `nx`: initial number of inner state particles ``N_x \\ge 2`` carried by each
  parameter particle.
- `ess_threshold`: outer adaptive resampling threshold in `[0, 1]`; when the
  parameter ESS falls below `ess_threshold * ntheta`, parameter particles are
  resampled and rejuvenated via `rejuvenation_steps` PMMH moves targeting
  ``p(\\theta \\mid y_{1:t})``.
- `nx_ess_threshold`: inner state-filter adaptive resampling threshold in
  `[0, 1]`.
- `resampling`: `:systematic`, `:stratified`, or `:multinomial`.
- `adapt_nx`: when `true`, doubles ``N_x`` (up to `max_nx`, defaulting to
  `4 * nx`) via an exact exchange importance-sampling step whenever a
  rejuvenation move's acceptance rate falls below `min_acceptance`.
- `epsilon`: positive diagonal jitter added to the empirical proposal
  covariance during PMMH rejuvenation.
"""
struct SMC2
    ntheta::Int
    nx::Int
    ess_threshold::Float64
    nx_ess_threshold::Float64
    resampling::Symbol
    rejuvenation_steps::Int
    adapt_nx::Bool
    min_acceptance::Float64
    max_nx::Int
    epsilon::Float64
    function SMC2(; ntheta::Integer=100, nx::Integer=50, ess_threshold::Real=0.5,
                  nx_ess_threshold::Real=0.5, resampling::Symbol=:systematic,
                  rejuvenation_steps::Integer=1, adapt_nx::Bool=true,
                  min_acceptance::Real=0.2, max_nx::Union{Nothing,Integer}=nothing,
                  epsilon::Real=1e-6)
        ntheta >= 2 || throw(ArgumentError("ntheta must be at least 2"))
        nx >= 2 || throw(ArgumentError("nx must be at least 2"))
        0 <= ess_threshold <= 1 ||
            throw(ArgumentError("ess_threshold must lie in [0, 1], got $ess_threshold"))
        0 <= nx_ess_threshold <= 1 ||
            throw(ArgumentError("nx_ess_threshold must lie in [0, 1], got $nx_ess_threshold"))
        _check_resampling(resampling)
        rejuvenation_steps >= 1 ||
            throw(ArgumentError("rejuvenation_steps must be at least 1"))
        0 <= min_acceptance <= 1 ||
            throw(ArgumentError("min_acceptance must lie in [0, 1], got $min_acceptance"))
        mnx = max_nx === nothing ? 4 * Int(nx) : Int(max_nx)
        mnx >= nx || throw(ArgumentError("max_nx ($mnx) must be at least nx ($nx)"))
        epsilon > 0 || throw(ArgumentError("epsilon must be positive"))
        return new(Int(ntheta), Int(nx), Float64(ess_threshold), Float64(nx_ess_threshold),
                   resampling, Int(rejuvenation_steps), adapt_nx, Float64(min_acceptance),
                   mnx, Float64(epsilon))
    end
end

function Base.show(io::IO, a::SMC2)
    return print(io, "SMC2(ntheta=", a.ntheta, ", nx=", a.nx, ", resampling=:",
                 a.resampling, ", adapt_nx=", a.adapt_nx, ")")
end

"""
    SMC2Result

The output of [`smc2_sample`](@ref):

- `names`: parameter names (`Vector{Symbol}`).
- `values`: `ntheta × d` matrix of parameter particles on their natural scale
  (indexable via `res[:β]`).
- `weights`: normalised posterior weights.
- `logevidence`: unbiased log marginal evidence estimate
  ``\\widehat{\\log p}(y_{1:T})``.
- `incremental_logevidence`: per-step log predictive evidence estimates
  ``\\widehat{\\log p}(y_t \\mid y_{1:t-1})``.
- `ess`: outer parameter ESS trace across ``t = 1, \\dots, T``.
- `rejuvenation_times`: steps at which outer resampling and PMMH rejuvenation
  were triggered.
- `acceptance_rates`: PMMH acceptance rate at each rejuvenation event.
- `nx_history`: number of inner state particles ``N_x`` used at each step.
- `mean`: `NamedTuple` of weighted posterior means.
- `cov`: weighted posterior covariance matrix (ordered as `names`).
- `quantiles`: `NamedTuple` of weighted posterior quantiles per parameter.
"""
struct SMC2Result
    names::Vector{Symbol}
    values::Matrix{Float64}
    weights::Vector{Float64}
    logevidence::Float64
    incremental_logevidence::Vector{Float64}
    ess::Vector{Float64}
    rejuvenation_times::Vector{Int}
    acceptance_rates::Vector{Float64}
    nx_history::Vector{Int}
    mean::NamedTuple
    cov::Matrix{Float64}
    quantiles::NamedTuple
end

function Base.getindex(r::SMC2Result, name::Symbol)
    j = findfirst(==(name), r.names)
    j === nothing &&
        throw(ArgumentError("no parameter $name; the SMC2 result has $(r.names)"))
    return r.values[:, j]
end
Base.length(r::SMC2Result) = size(r.values, 1)
function Base.show(io::IO, r::SMC2Result)
    ess_final = isempty(r.ess) ? 0.0 : last(r.ess)
    return print(io, "SMC2Result: ", length(r), " parameter particles for ",
                 join(r.names, ", "), "; log evidence ",
                 round(r.logevidence; sigdigits=4), ", final ESS ",
                 round(ess_final; digits=1))
end

function _weighted_mean_cov(Y::Vector{Vector{Float64}}, w::Vector{Float64})
    d = length(first(Y))
    μ = zeros(Float64, d)
    for (m, y) in enumerate(Y)
        wm = w[m]
        wm == 0 && continue
        @. μ += wm * y
    end
    Σ = zeros(Float64, d, d)
    for (m, y) in enumerate(Y)
        wm = w[m]
        wm == 0 && continue
        δ = y .- μ
        Σ .+= wm .* (δ * δ')
    end
    return μ, Σ
end

function _smc2_summary_fields(names::Vector{Symbol}, vals::Matrix{Float64},
                              w::Vector{Float64}, quantiles)
    d = length(names)
    sw = sum(w)
    if !(sw > 0 && isfinite(sw))
        nan_nt = NamedTuple{Tuple(names)}(ntuple(_ -> NaN, d))
        q_nt = NamedTuple{Tuple(names)}(ntuple(_ -> fill(NaN, length(quantiles)), d))
        return nan_nt, fill(NaN, d, d), q_nt
    end
    wn = w ./ sw
    means = [sum(wn .* @view(vals[:, j])) for j in 1:d]
    C = zeros(Float64, d, d)
    for i in 1:size(vals, 1)
        wi = wn[i]
        wi == 0 && continue
        for a in 1:d, b in 1:d
            C[a, b] += wi * (vals[i, a] - means[a]) * (vals[i, b] - means[b])
        end
    end
    mean_nt = NamedTuple{Tuple(names)}(Tuple(means))
    q_nt = NamedTuple{Tuple(names)}(Tuple([_weighted_quantile(@view(vals[:, j]), wn, q)
                                           for q in quantiles] for j in 1:d))
    return mean_nt, C, q_nt
end

"""
    smc2_sample(rng, ssm::AbstractStateSpaceModel, priors, alg::SMC2=SMC2();
                quantiles=(0.025, 0.5, 0.975)) -> SMC2Result
    smc2_sample(rng, ssm::AbstractStateSpaceModel, priors;
                quantiles=(0.025, 0.5, 0.975), kwargs...) -> SMC2Result
    smc2_sample(rng, prob::CAProblem, obs, observations, priors;
                obs_times=nothing, parameters=identity, init_state=nothing,
                alg=get(prob.kwargs, :alg, Synchronous()),
                backend=get(prob.kwargs, :backend, ArrayBackend(; threaded=false)),
                solve_kwargs=NamedTuple(), quantiles=(0.025, 0.5, 0.975),
                kwargs...) -> SMC2Result

Run Sequential Monte Carlo squared ([`SMC2`](@ref); Chopin, Jacob &
Papaspiliopoulos 2013) to approximate the posterior distribution
``p(\\theta \\mid y_{1:T})`` and marginal model evidence ``p(y_{1:T})``.

Maintains `ntheta` parameter particles, each carrying an incremental inner
bootstrap particle filter of `nx` state particles updated by one observation
per step. Whenever the parameter ESS drops below `ess_threshold * ntheta`,
parameter particles are resampled and rejuvenated via PMMH moves targeting
``p(\\theta \\mid y_{1:t})`` (with optional automatic `nx` doubling via
exchange importance sampling). Returns an [`SMC2Result`](@ref).
"""
function smc2_sample(rng::AbstractRNG, ssm::AbstractStateSpaceModel, priors::NamedTuple,
                     alg::SMC2; quantiles=(0.025, 0.5, 0.975))
    _check_priors(priors)
    pnames = collect(keys(priors))
    d = length(pnames)
    M = alg.ntheta
    T = length(ssm)

    θ1 = rand_prior(rng, priors)
    thetas = Vector{typeof(θ1)}(undef, M)
    y_thetas = Vector{Vector{Float64}}(undef, M)
    thetas[1] = θ1
    y_thetas[1] = _unconstrain(priors, θ1)
    for m in 2:M
        θm = rand_prior(rng, priors)
        thetas[m] = θm
        y_thetas[m] = _unconstrain(priors, θm)
    end

    logW = fill(-log(M), M)
    W = fill(1.0 / M, M)
    logevidence = 0.0
    inc_logevidence = fill(-Inf, T)
    ess_trace = zeros(Float64, T)
    rej_times = Int[]
    acc_rates = Float64[]
    nx_history = Vector{Int}(undef, T)

    nx = alg.nx
    inner_pfs = nothing
    Δℓs = Vector{Float64}(undef, M)

    for t in 1:T
        nx_history[t] = nx
        if t == 1
            st1, Δℓ1 = _init_inner_pf(rng, ssm, thetas[1], nx)
            pfs = Vector{typeof(st1)}(undef, M)
            pfs[1] = st1
            Δℓs[1] = Δℓ1
            for m in 2:M
                pfs[m], Δℓs[m] = _init_inner_pf(rng, ssm, thetas[m], nx)
            end
            inner_pfs = pfs
        else
            for m in 1:M
                Δℓs[m], _, _ = _advance_inner_pf!(rng, inner_pfs[m], ssm, thetas[m], t,
                                                  alg.resampling, alg.nx_ess_threshold)
            end
        end

        for m in 1:M
            logW[m] += _safe_logpdf(Δℓs[m])
        end
        ΔlogZ = _normalise_logweights!(W, logW)
        if !isfinite(ΔlogZ)
            logevidence = -Inf
            for s in (t + 1):T
                nx_history[s] = nx
            end
            break
        end
        logevidence += ΔlogZ
        inc_logevidence[t] = ΔlogZ
        ess_t = _ess(W)
        ess_trace[t] = ess_t

        need_rej = alg.ess_threshold >= 1.0 || ess_t < alg.ess_threshold * M
        if need_rej
            _, Σ_hat = _weighted_mean_cov(y_thetas, W)
            C = Symmetric((2.38^2 / d) .* (Σ_hat + alg.epsilon * I))
            L = cholesky(C).L

            anc = _resample(rng, W, alg.resampling)
            new_y = [copy(y_thetas[a]) for a in anc]
            new_θ = [thetas[a] for a in anc]
            new_pfs = [_clone_inner_pf(inner_pfs[a], ssm, new_θ[m])
                       for (m, a) in enumerate(anc)]
            y_thetas = new_y
            thetas = new_θ
            inner_pfs = new_pfs
            fill!(logW, -log(M))
            fill!(W, 1.0 / M)

            n_acc = 0
            n_prop = 0
            for m in 1:M
                lpu_curr = _logprior_unconstrained(priors, y_thetas[m])
                lp_curr = lpu_curr + inner_pfs[m].loglik
                for _ in 1:(alg.rejuvenation_steps)
                    n_prop += 1
                    y_prop = y_thetas[m] .+ L * randn(rng, d)
                    lpu_prop = _logprior_unconstrained(priors, y_prop)
                    isfinite(lpu_prop) || continue
                    θ_prop = _constrain(priors, y_prop)
                    pf_prop = _run_inner_pf_until(rng, ssm, θ_prop, t, nx, alg.resampling,
                                                  alg.nx_ess_threshold)
                    isfinite(pf_prop.loglik) || continue
                    lp_prop = lpu_prop + pf_prop.loglik
                    if isfinite(lp_prop) && log(rand(rng)) < lp_prop - lp_curr
                        y_thetas[m] = y_prop
                        thetas[m] = θ_prop
                        inner_pfs[m] = pf_prop
                        lp_curr = lp_prop
                        n_acc += 1
                    end
                end
            end
            acc_rate = n_acc / n_prop
            push!(rej_times, t)
            push!(acc_rates, acc_rate)

            # Optional automatic Nx adaptation via exchange importance sampling
            if t < T && alg.adapt_nx && acc_rate < alg.min_acceptance && nx < alg.max_nx
                nx_new = min(2 * nx, alg.max_nx)
                ex_pfs = similar(inner_pfs)
                logW_ex = Vector{Float64}(undef, M)
                for m in 1:M
                    pf_new = _run_inner_pf_until(rng, ssm, thetas[m], t, nx_new,
                                                 alg.resampling, alg.nx_ess_threshold)
                    ex_pfs[m] = pf_new
                    if isfinite(pf_new.loglik) && isfinite(inner_pfs[m].loglik)
                        logW_ex[m] = logW[m] + (pf_new.loglik - inner_pfs[m].loglik)
                    else
                        logW_ex[m] = -Inf
                    end
                end
                if isfinite(_logsumexp(logW_ex))
                    logW .= logW_ex
                    _normalise_logweights!(W, logW)
                    inner_pfs = ex_pfs
                    nx = nx_new
                end
            end
        end
    end

    vals = Matrix{Float64}(undef, M, d)
    for m in 1:M, j in 1:d
        vals[m, j] = Float64(thetas[m][j])
    end
    mean_nt, cov_mat, q_nt = _smc2_summary_fields(pnames, vals, W, quantiles)
    return SMC2Result(pnames, vals, W, logevidence, inc_logevidence, ess_trace, rej_times,
                      acc_rates, nx_history, mean_nt, cov_mat, q_nt)
end

function smc2_sample(rng::AbstractRNG, ssm::AbstractStateSpaceModel, priors::NamedTuple;
                     quantiles=(0.025, 0.5, 0.975), kwargs...)
    return smc2_sample(rng, ssm, priors, SMC2(; kwargs...); quantiles)
end

function smc2_sample(rng::AbstractRNG, prob::CAProblem, obs, observations::AbstractVector,
                     priors::NamedTuple, smc2::SMC2; obs_times=nothing,
                     parameters=identity, init_state=nothing,
                     alg::AbstractScheme=get(prob.kwargs, :alg, Synchronous()),
                     backend::AbstractBackend=get(prob.kwargs, :backend,
                                                  ArrayBackend(; threaded=false)),
                     solve_kwargs::NamedTuple=NamedTuple(),
                     quantiles=(0.025, 0.5, 0.975))
    ssm = CAStateSpaceModel(prob, obs, observations; obs_times, parameters, init_state,
                            alg, backend, solve_kwargs)
    return smc2_sample(rng, ssm, priors, smc2; quantiles)
end

function smc2_sample(rng::AbstractRNG, prob::CAProblem, obs, observations::AbstractVector,
                     priors::NamedTuple; obs_times=nothing, parameters=identity,
                     init_state=nothing,
                     alg::AbstractScheme=get(prob.kwargs, :alg, Synchronous()),
                     backend::AbstractBackend=get(prob.kwargs, :backend,
                                                  ArrayBackend(; threaded=false)),
                     solve_kwargs::NamedTuple=NamedTuple(), quantiles=(0.025, 0.5, 0.975),
                     kwargs...)
    return smc2_sample(rng, prob, obs, observations, priors, SMC2(; kwargs...); obs_times,
                       parameters, init_state, alg, backend, solve_kwargs, quantiles)
end
