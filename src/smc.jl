# Sequential Monte Carlo (bootstrap particle filtering) with adaptive systematic,
# stratified or multinomial resampling, unbiased log-marginal-likelihood estimation,
# optional ancestor genealogy storage, and exact conditional resampling for Particle Gibbs.

const _RESAMPLING_METHODS = (:systematic, :stratified, :multinomial)

function _check_resampling(method::Symbol)
    method in _RESAMPLING_METHODS ||
        throw(ArgumentError("resampling must be one of $_RESAMPLING_METHODS, got :$method"))
    return method
end

@inline _safe_logpdf(v::Real) = isnan(v) ? -Inf : Float64(v)

function _logsumexp(v::AbstractVector{Float64})
    isempty(v) && return -Inf
    m = -Inf
    for x in v
        isnan(x) && return NaN
        x > m && (m = x)
    end
    isfinite(m) || return m
    s = 0.0
    for x in v
        s += exp(x - m)
    end
    return m + log(s)
end

function _normalise_logweights!(w::Vector{Float64}, lw::Vector{Float64})
    lse = _logsumexp(lw)
    if !isfinite(lse)
        fill!(w, 0.0)
        fill!(lw, -Inf)
        return -Inf
    end
    total = 0.0
    @inbounds for i in eachindex(lw)
        lw[i] -= lse
        wi = exp(lw[i])
        w[i] = wi
        total += wi
    end
    inv_total = 1.0 / total
    @inbounds for i in eachindex(w)
        w[i] *= inv_total
    end
    return lse
end

function _ess(w::AbstractVector{Float64})
    s = sum(abs2, w)
    return s > 0 ? 1.0 / s : 0.0
end

@inline function _bin_of(cdf::Vector{Float64}, u::Float64, last_pos::Int)
    idx = searchsortedlast(cdf, u) + 1
    return idx > last_pos ? last_pos : idx
end

function _draw_categorical(rng::AbstractRNG, w::AbstractVector{Float64})
    last_pos = findlast(>(0), w)
    last_pos === nothing && throw(ArgumentError("cannot sample from all-zero weights"))
    u = rand(rng)
    acc = 0.0
    @inbounds for i in 1:last_pos
        wi = w[i]
        acc += wi
        wi > 0 && u < acc && return i
    end
    return last_pos
end

# Unconditional unbiased resampling of N ancestors from normalised weights w.
function _resample(rng::AbstractRNG, w::AbstractVector{Float64}, method::Symbol)
    N = length(w)
    last_pos = findlast(>(0), w)
    last_pos === nothing && throw(ArgumentError("cannot resample from all-zero weights"))
    anc = Vector{Int}(undef, N)
    if method === :systematic
        u0 = rand(rng) / N
        j = 1
        while j < last_pos && w[j] == 0
            j += 1
        end
        cdf = w[j]
        @inbounds for i in 1:N
            u = u0 + (i - 1) / N
            while cdf < u && j < last_pos
                j += 1
                cdf += w[j]
            end
            anc[i] = j
        end
    elseif method === :stratified
        j = 1
        while j < last_pos && w[j] == 0
            j += 1
        end
        cdf = w[j]
        @inbounds for i in 1:N
            u = (i - 1 + rand(rng)) / N
            while cdf < u && j < last_pos
                j += 1
                cdf += w[j]
            end
            anc[i] = j
        end
    else # :multinomial
        cdf = cumsum(w)
        @inbounds for i in 1:N
            anc[i] = _bin_of(cdf, rand(rng), last_pos)
        end
    end
    return anc
end

# Exact conditional resampling given that particle 1 has ancestor `anchor`
# (Chopin & Singh 2015): preserves invariance of CSMC and PGAS for all three schemes.
function _conditional_resample(rng::AbstractRNG, w::AbstractVector{Float64}, anchor::Int,
                               method::Symbol)
    N = length(w)
    last_pos = findlast(>(0), w)
    last_pos === nothing && throw(ArgumentError("cannot resample from all-zero weights"))
    anc = Vector{Int}(undef, N)
    anc[1] = anchor
    N == 1 && return anc
    cdf = cumsum(w)
    if method === :multinomial
        @inbounds for i in 2:N
            anc[i] = _bin_of(cdf, rand(rng), last_pos)
        end
        return anc
    end
    lo = anchor == 1 ? 0.0 : cdf[anchor - 1]
    hi = cdf[anchor]
    if hi <= lo
        @inbounds for i in 2:N
            anc[i] = _bin_of(cdf, rand(rng), last_pos)
        end
        return anc
    end
    v = lo + rand(rng) * (hi - lo)
    m_star = clamp(floor(Int, N * v) + 1, 1, N)
    others = Vector{Int}(undef, N - 1)
    k = 0
    if method === :systematic
        u0 = clamp(v - (m_star - 1) / N, 0.0, 1.0 / N)
        @inbounds for m in 1:N
            m == m_star && continue
            k += 1
            others[k] = _bin_of(cdf, u0 + (m - 1) / N, last_pos)
        end
    else # :stratified
        @inbounds for m in 1:N
            m == m_star && continue
            k += 1
            others[k] = _bin_of(cdf, (m - 1 + rand(rng)) / N, last_pos)
        end
    end
    shuffle!(rng, others)
    @inbounds for i in 2:N
        anc[i] = others[i - 1]
    end
    return anc
end

# ------------------------------------------------------------------ BootstrapParticleFilter

"""
    BootstrapParticleFilter(; nparticles=200, resampling=:systematic,
                            ess_threshold=0.5, store_trajectories=false)

Configuration for a bootstrap sequential Monte Carlo (SMC) particle filter
(Gordon, Salmond & Smith 1993):

- `nparticles`: number of state particles ``N \\ge 1``.
- `resampling`: `:systematic` (default), `:stratified`, or `:multinomial`.
- `ess_threshold`: adaptive resampling threshold in `[0, 1]`; resampling is
  triggered before step ``t \\ge 2`` whenever
  ``\\mathrm{ESS}_{t-1} < \\text{ess\\_threshold} \\cdot N``. Set to `1.0` to
  resample at every step or `0.0` to disable resampling.
- `store_trajectories`: when `true`, retains the per-step particle states and
  ancestor indices so full latent trajectories can be reconstructed with
  [`sample_trajectory`](@ref).
"""
struct BootstrapParticleFilter
    nparticles::Int
    resampling::Symbol
    ess_threshold::Float64
    store_trajectories::Bool
    function BootstrapParticleFilter(; nparticles::Integer=200,
                                     resampling::Symbol=:systematic,
                                     ess_threshold::Real=0.5,
                                     store_trajectories::Bool=false)
        nparticles >= 1 || throw(ArgumentError("nparticles must be at least 1"))
        _check_resampling(resampling)
        0 <= ess_threshold <= 1 ||
            throw(ArgumentError("ess_threshold must lie in [0, 1], got $ess_threshold"))
        return new(Int(nparticles), resampling, Float64(ess_threshold), store_trajectories)
    end
end

function Base.show(io::IO, pf::BootstrapParticleFilter)
    return print(io, "BootstrapParticleFilter(nparticles=", pf.nparticles, ", resampling=:",
                 pf.resampling, ", ess_threshold=", pf.ess_threshold, ")")
end

"""
    SMCResult{X}

The output of [`smc_filter`](@ref) / [`particle_filter`](@ref):

- `loglikelihood`: unbiased log-marginal-likelihood estimate
  ``\\widehat{\\log p}(y_{1:T} \\mid \\theta)`` (accessible via
  [`loglikelihood`](@ref)).
- `incremental_loglik`: per-step log predictive likelihoods
  ``\\widehat{\\log p}(y_t \\mid y_{1:t-1}, \\theta)``.
- `particles`: final filtered state particles ``x_T^{(1:N)}``.
- `weights`: normalised final particle weights ``W_T^{(1:N)}``.
- `logweights`: normalised final log-weights ``\\log W_T^{(1:N)}``.
- `ess`: effective sample size trace of length ``T``.
- `resampled`: `BitVector` indicating at which steps resampling preceded
  propagation.
- `trajectories`: per-step particle states (`nothing` unless
  `store_trajectories=true`).
- `ancestors`: per-step ancestor indices (`nothing` unless
  `store_trajectories=true`).
"""
struct SMCResult{X}
    loglikelihood::Float64
    incremental_loglik::Vector{Float64}
    particles::Vector{X}
    weights::Vector{Float64}
    logweights::Vector{Float64}
    ess::Vector{Float64}
    resampled::BitVector
    trajectories::Union{Nothing,Vector{Vector{X}}}
    ancestors::Union{Nothing,Vector{Vector{Int}}}
end

"""
    loglikelihood(res::SMCResult) -> Float64

Return the unbiased log-marginal-likelihood estimate
``\\widehat{\\log p}(y_{1:T} \\mid \\theta)`` produced by [`smc_filter`](@ref).
"""
Distributions.loglikelihood(res::SMCResult) = res.loglikelihood

function Base.show(io::IO, res::SMCResult)
    return print(io, "SMCResult(", length(res.particles), " particles, ",
                 length(res.ess), " steps, loglikelihood=",
                 round(res.loglikelihood; sigdigits=5), ", final ESS=",
                 round(isempty(res.ess) ? 0.0 : last(res.ess); digits=1), ")")
end

# ------------------------------------------------------------------ incremental inner filter

mutable struct _InnerPFState{X,Ctx}
    particles::Vector{X}
    logweights::Vector{Float64}
    weights::Vector{Float64}
    loglik::Float64
    ess::Float64
    step::Int
    ctx::Ctx
end

function _init_inner_pf(rng::AbstractRNG, ssm::AbstractStateSpaceModel, θ, nparticles::Int)
    ctx = _filter_context(ssm, θ)
    x1 = _init_particle(rng, ssm, θ, ctx)
    X = typeof(x1)
    particles = Vector{X}(undef, nparticles)
    particles[1] = x1
    for i in 2:nparticles
        particles[i] = _init_particle(rng, ssm, θ, ctx)
    end
    lw = Vector{Float64}(undef, nparticles)
    w = Vector{Float64}(undef, nparticles)
    log_inv_N = -log(nparticles)
    for i in 1:nparticles
        lw[i] = log_inv_N + _safe_logpdf(_step_obs_logpdf(ssm, particles[i], θ, 1, ctx))
    end
    Δℓ = _normalise_logweights!(w, lw)
    ess = isfinite(Δℓ) ? _ess(w) : 0.0
    st = _InnerPFState{X,typeof(ctx)}(particles, lw, w, Δℓ, ess, 1, ctx)
    return st, Δℓ
end

function _advance_inner_pf!(rng::AbstractRNG, st::_InnerPFState{X},
                            ssm::AbstractStateSpaceModel, θ, t::Int, resampling::Symbol,
                            ess_threshold::Float64) where {X}
    N = length(st.particles)
    if !isfinite(st.loglik)
        st.step = t
        return -Inf, false, collect(1:N)
    end
    did_resample = ess_threshold >= 1.0 || st.ess < ess_threshold * N
    anc = did_resample ? _resample(rng, st.weights, resampling) : collect(1:N)
    new_particles = Vector{X}(undef, N)
    for i in 1:N
        new_particles[i] = _transition_particle(rng, ssm, st.particles[anc[i]], θ, t,
                                                st.ctx)
    end
    log_inv_N = -log(N)
    for i in 1:N
        pre = did_resample ? log_inv_N : st.logweights[i]
        st.logweights[i] = pre +
                           _safe_logpdf(_step_obs_logpdf(ssm, new_particles[i], θ, t,
                                                         st.ctx))
    end
    Δℓ = _normalise_logweights!(st.weights, st.logweights)
    st.particles = new_particles
    st.step = t
    if isfinite(Δℓ)
        st.loglik += Δℓ
        st.ess = _ess(st.weights)
    else
        st.loglik = -Inf
        st.ess = 0.0
    end
    return Δℓ, did_resample, anc
end

function _clone_inner_pf(st::_InnerPFState{X}, ssm::AbstractStateSpaceModel, θ) where {X}
    ctx = _filter_context(ssm, θ)
    return _InnerPFState{X,typeof(ctx)}(copy(st.particles), copy(st.logweights),
                                        copy(st.weights), st.loglik, st.ess, st.step, ctx)
end

# Run an inner particle filter from t = 1 to t_end (used by SMC² rejuvenation & exchange).
function _run_inner_pf_until(rng::AbstractRNG, ssm::AbstractStateSpaceModel, θ,
                             t_end::Int, nparticles::Int, resampling::Symbol,
                             ess_threshold::Float64)
    st, _ = _init_inner_pf(rng, ssm, θ, nparticles)
    for t in 2:t_end
        _advance_inner_pf!(rng, st, ssm, θ, t, resampling, ess_threshold)
        isfinite(st.loglik) || break
    end
    return st
end

# ------------------------------------------------------------------ smc_filter / particle_filter

"""
    smc_filter(rng, ssm::AbstractStateSpaceModel, θ, pf::BootstrapParticleFilter) -> SMCResult
    smc_filter(rng, ssm::AbstractStateSpaceModel, θ; nparticles=200,
               resampling=:systematic, ess_threshold=0.5,
               store_trajectories=false) -> SMCResult
    smc_filter(rng, prob::CAProblem, obs, observations, θ=prob.p;
               obs_times=nothing, parameters=identity, init_state=nothing,
               alg=get(prob.kwargs, :alg, Synchronous()),
               backend=get(prob.kwargs, :backend, ArrayBackend(; threaded=false)),
               solve_kwargs=NamedTuple(), nparticles=200,
               resampling=:systematic, ess_threshold=0.5,
               store_trajectories=false) -> SMCResult
    smc_filter(rng, prob::CAProblem, obs, observations, θ,
               pf::BootstrapParticleFilter; kwargs...) -> SMCResult

Run a bootstrap sequential Monte Carlo particle filter on `ssm` (or directly on
a `CellularAutomataCore.CAProblem` paired with a
`CellularAutomataCore.Observation` model `obs` and time-series `observations`)
at parameter values `θ`, driven by `rng`.

Returns an [`SMCResult`](@ref) whose [`loglikelihood`](@ref) is an unbiased
estimator of ``p(y_{1:T} \\mid \\theta)`` on the probability scale for any
`ess_threshold` in `[0, 1]` and any supported resampling scheme.
"""
function smc_filter(rng::AbstractRNG, ssm::AbstractStateSpaceModel, θ,
                    pf::BootstrapParticleFilter)
    T = length(ssm)
    N = pf.nparticles
    inc_ll = fill(-Inf, T)
    ess_trace = zeros(Float64, T)
    resampled = falses(T)

    st, Δℓ1 = _init_inner_pf(rng, ssm, θ, N)
    X = eltype(st.particles)
    inc_ll[1] = Δℓ1
    ess_trace[1] = st.ess

    trajs = pf.store_trajectories ? Vector{Vector{X}}(undef, T) : nothing
    ancs = pf.store_trajectories ? Vector{Vector{Int}}(undef, T) : nothing
    if pf.store_trajectories
        trajs[1] = copy(st.particles)
        ancs[1] = collect(1:N)
    end

    for t in 2:T
        Δℓ, did_res, anc = _advance_inner_pf!(rng, st, ssm, θ, t, pf.resampling,
                                              pf.ess_threshold)
        inc_ll[t] = Δℓ
        ess_trace[t] = st.ess
        resampled[t] = did_res
        if pf.store_trajectories
            trajs[t] = copy(st.particles)
            ancs[t] = anc
        end
    end

    return SMCResult{X}(st.loglik, inc_ll, st.particles, st.weights, st.logweights,
                        ess_trace, resampled, trajs, ancs)
end

function smc_filter(rng::AbstractRNG, ssm::AbstractStateSpaceModel, θ;
                    nparticles::Integer=200, resampling::Symbol=:systematic,
                    ess_threshold::Real=0.5, store_trajectories::Bool=false)
    pf = BootstrapParticleFilter(; nparticles, resampling, ess_threshold,
                                 store_trajectories)
    return smc_filter(rng, ssm, θ, pf)
end

function smc_filter(rng::AbstractRNG, prob::CAProblem, obs, observations::AbstractVector,
                    θ, pf::BootstrapParticleFilter; obs_times=nothing, parameters=identity,
                    init_state=nothing,
                    alg::AbstractScheme=get(prob.kwargs, :alg, Synchronous()),
                    backend::AbstractBackend=get(prob.kwargs, :backend,
                                                 ArrayBackend(; threaded=false)),
                    solve_kwargs::NamedTuple=NamedTuple())
    ssm = CAStateSpaceModel(prob, obs, observations; obs_times, parameters, init_state,
                            alg, backend, solve_kwargs)
    return smc_filter(rng, ssm, θ, pf)
end

function smc_filter(rng::AbstractRNG, prob::CAProblem, obs, observations::AbstractVector,
                    θ=prob.p; obs_times=nothing, parameters=identity, init_state=nothing,
                    alg::AbstractScheme=get(prob.kwargs, :alg, Synchronous()),
                    backend::AbstractBackend=get(prob.kwargs, :backend,
                                                 ArrayBackend(; threaded=false)),
                    solve_kwargs::NamedTuple=NamedTuple(), nparticles::Integer=200,
                    resampling::Symbol=:systematic, ess_threshold::Real=0.5,
                    store_trajectories::Bool=false)
    pf = BootstrapParticleFilter(; nparticles, resampling, ess_threshold,
                                 store_trajectories)
    return smc_filter(rng, prob, obs, observations, θ, pf; obs_times, parameters,
                      init_state, alg, backend, solve_kwargs)
end

"""
    particle_filter(rng, ssm_or_prob, ...; kwargs...) -> SMCResult

Alias for [`smc_filter`](@ref). Accepts the same positional and keyword
arguments for both [`AbstractStateSpaceModel`](@ref) and `CAProblem` inputs.
"""
particle_filter(args...; kwargs...) = smc_filter(args...; kwargs...)

"""
    sample_trajectory(rng::AbstractRNG, res::SMCResult) -> Vector

Draw one full latent trajectory ``x_{1:T}`` from an [`SMCResult`](@ref) run
with `store_trajectories=true`, by sampling a final particle index according to
`res.weights` and tracing its ancestor genealogy back to ``t = 1``.
"""
function sample_trajectory(rng::AbstractRNG, res::SMCResult{X}) where {X}
    res.trajectories === nothing &&
        throw(ArgumentError("SMCResult has no stored trajectories; run smc_filter with store_trajectories=true"))
    isfinite(res.loglikelihood) ||
        throw(ArgumentError("cannot sample a trajectory from a collapsed SMCResult (loglikelihood = $(res.loglikelihood))"))
    T = length(res.trajectories)
    b = _draw_categorical(rng, res.weights)
    path = Vector{X}(undef, T)
    path[T] = res.trajectories[T][b]
    for t in T:-1:2
        b = res.ancestors[t][b]
        path[t - 1] = res.trajectories[t - 1][b]
    end
    return path
end
