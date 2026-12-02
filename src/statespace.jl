# State-space models and direct wiring to CellularAutomataCore's Observation models and
# path likelihoods. Zero observation primitives are duplicated: every Detection,
# Misclassification, GaussianError and Footprint model is evaluated directly through
# CellularAutomataCore.observation_logpdf, and exact discrete transition densities come from
# CellularAutomataCore.transition_logpdf and path_logpdf.

"""
    AbstractStateSpaceModel

Abstract supertype for discrete-time state-space models used by
[`smc_filter`](@ref), [`PMMH`](@ref), [`ParticleGibbs`](@ref) and
[`SMC2`](@ref): [`StateSpaceModel`](@ref) for general transition and
observation functions, and [`CAStateSpaceModel`](@ref) for a
`CellularAutomataCore.CAProblem` paired with a
`CellularAutomataCore.Observation` model.
"""
abstract type AbstractStateSpaceModel end

Base.length(m::AbstractStateSpaceModel) = Int(length(m.observations))

abstract type _AbstractFilterContext end

function _resolve_observation(obs::Observation, θ)
    return obs
end
function _resolve_observation(obs_fn, θ)
    obs = obs_fn(θ)
    obs isa Observation ||
        throw(ArgumentError("observation builder must return a CellularAutomataCore.Observation, got $(typeof(obs))"))
    return obs
end

"""
    ca_loglikelihood(prob::CAProblem, sol::CASolution; p=prob.p, alg=sol.alg) -> Float64
    ca_loglikelihood(prob::CAProblem, states::AbstractVector; t0=prob.tspan[1], p=prob.p,
                     alg=Synchronous()) -> Float64
    ca_loglikelihood(obs::Observation, ys::AbstractVector, states::AbstractVector) -> Float64
    ca_loglikelihood(obs, ys::AbstractVector, states::AbstractVector, θ::NamedTuple) -> Float64
    ca_loglikelihood(prob::CAProblem, sol::CASolution, obs, ys::AbstractVector; p=prob.p,
                     alg=sol.alg, obs_times=nothing, include_path=true) -> Float64
    ca_loglikelihood(prob::CAProblem, states::AbstractVector, obs, ys::AbstractVector;
                     t0=prob.tspan[1], p=prob.p, alg=Synchronous(),
                     include_path=true) -> Float64

Evaluate log-likelihoods directly from `CellularAutomataCore`'s
`path_logpdf` and `Observation` / `observation_logpdf` primitives without
duplicating observation models.

- With `(prob, sol)` or `(prob, states)`, delegates to
  `CellularAutomataCore.path_logpdf` for a fully observed path.
- With `(obs, ys, states)` (or `(obs, ys, states, θ)` where `obs` is an
  `Observation` or a callable `θ -> Observation`), sums
  `observation_logpdf` across time steps; entries of `ys` equal to `nothing`
  represent unobserved steps and contribute `0.0`.
- With `(prob, sol, obs, ys)` or `(prob, states, obs, ys)`, sums the exact
  path log-likelihood (when `include_path=true`) and the observation
  log-likelihoods. When `obs_times` is omitted and `length(states) == length(ys) + 1`,
  `ys` is aligned with `states[2:end]` (observations after the initial state).
"""
function ca_loglikelihood(prob::CAProblem, sol::CASolution; p = prob.p, alg = sol.alg)
    return Float64(path_logpdf(prob, sol; p, alg))
end

function ca_loglikelihood(
        prob::CAProblem, states::AbstractVector;
        t0::Integer = prob.tspan[1],
        p = prob.p, alg::AbstractScheme = Synchronous()
    )
    return Float64(path_logpdf(prob, states; t0, p, alg))
end

function ca_loglikelihood(obs::Observation, ys::AbstractVector, states::AbstractVector)
    isempty(ys) && throw(ArgumentError("ys must be non-empty"))
    length(ys) == length(states) ||
        throw(ArgumentError("ys and states must have the same length, got $(length(ys)) and $(length(states))"))
    ll = 0.0
    for (y, u) in zip(ys, states)
        y === nothing && continue
        step_ll = Float64(observation_logpdf(obs, y, u))
        step_ll == -Inf && return -Inf
        isnan(step_ll) && return -Inf
        ll += step_ll
    end
    return ll
end

function ca_loglikelihood(obs, ys::AbstractVector, states::AbstractVector, θ::NamedTuple)
    return ca_loglikelihood(_resolve_observation(obs, θ), ys, states)
end

function ca_loglikelihood(
        prob::CAProblem, sol::CASolution, obs, ys::AbstractVector;
        p = prob.p, alg = sol.alg, obs_times = nothing,
        include_path::Bool = true
    )
    isempty(ys) && throw(ArgumentError("ys must be non-empty"))
    obs_obj = obs isa Observation ? obs : _resolve_observation(obs, p)
    ll = include_path ? Float64(path_logpdf(prob, sol; p, alg)) : 0.0
    (ll == -Inf || isnan(ll)) && return -Inf
    if obs_times !== nothing
        length(obs_times) == length(ys) ||
            throw(ArgumentError("obs_times and ys must have the same length, got $(length(obs_times)) and $(length(ys))"))
        for (y, t) in zip(ys, obs_times)
            y === nothing && continue
            step_ll = Float64(observation_logpdf(obs_obj, y, sol(t)))
            (step_ll == -Inf || isnan(step_ll)) && return -Inf
            ll += step_ll
        end
        return ll
    end
    if length(sol.u) == length(ys)
        return ll + ca_loglikelihood(obs_obj, ys, sol.u)
    elseif length(sol.u) == length(ys) + 1
        return ll + ca_loglikelihood(obs_obj, ys, @view(sol.u[2:end]))
    end
    return throw(ArgumentError("cannot align $(length(ys)) observations with $(length(sol.u)) saved states; pass obs_times explicitly"))
end

function ca_loglikelihood(
        prob::CAProblem, states::AbstractVector, obs, ys::AbstractVector;
        t0::Integer = prob.tspan[1], p = prob.p,
        alg::AbstractScheme = Synchronous(), include_path::Bool = true
    )
    isempty(ys) && throw(ArgumentError("ys must be non-empty"))
    obs_obj = obs isa Observation ? obs : _resolve_observation(obs, p)
    ll = include_path ? Float64(path_logpdf(prob, states; t0, p, alg)) : 0.0
    (ll == -Inf || isnan(ll)) && return -Inf
    if length(states) == length(ys)
        return ll + ca_loglikelihood(obs_obj, ys, states)
    elseif length(states) == length(ys) + 1
        return ll + ca_loglikelihood(obs_obj, ys, @view(states[2:end]))
    end
    return throw(ArgumentError("cannot align $(length(ys)) observations with $(length(states)) states"))
end

# ------------------------------------------------------------------ StateSpaceModel

"""
    StateSpaceModel(init, transition, obs_logpdf, observations;
                    init_logpdf=nothing, transition_logpdf=nothing)

A generic discrete-time state-space model with latent states ``x_{1:T}`` and
observed series `observations` (length ``T``):

- `init(rng, θ)` draws an initial latent state ``x_1`` given parameters `θ`.
- `transition(rng, x_prev, θ, t)` draws ``x_t`` given ``x_{t-1}`` and `θ` for
  `t = 2:T` (must not mutate `x_prev`).
- `obs_logpdf` is either a `CellularAutomataCore.Observation` or a function
  `(y_t, x_t, θ, t) -> Real` returning ``\\log p(y_t \\mid x_t, \\theta)``.
  Entries of `observations` equal to `nothing` are skipped (contributing `0.0`).
- Optional `transition_logpdf(x_prev, x_curr, θ, t)` gives
  ``\\log p(x_t \\mid x_{t-1}, \\theta)``, enabling ancestor sampling in
  [`ParticleGibbs`](@ref); together with optional `init_logpdf(x_1, θ)` it
  also enables automatic Metropolis-Hastings parameter updates inside
  [`ParticleGibbs`](@ref).
"""
struct StateSpaceModel{I, Tr, O, Y <: AbstractVector, IL, TL} <: AbstractStateSpaceModel
    init::I
    transition::Tr
    obs_logpdf::O
    observations::Y
    init_logpdf::IL
    transition_logpdf::TL
    function StateSpaceModel(
            init, transition, obs_logpdf, observations::AbstractVector;
            init_logpdf = nothing, transition_logpdf = nothing
        )
        isempty(observations) && throw(ArgumentError("observations must be non-empty"))
        return new{
            typeof(init), typeof(transition), typeof(obs_logpdf), typeof(observations),
            typeof(init_logpdf), typeof(transition_logpdf),
        }(
            init, transition,
            obs_logpdf, observations,
            init_logpdf,
            transition_logpdf
        )
    end
end

function Base.show(io::IO, m::StateSpaceModel)
    return print(io, "StateSpaceModel(", length(m), " steps)")
end

function CellularAutomataCore.observation_logpdf(m::StateSpaceModel, y, x, θ, t::Integer)
    y === nothing && return 0.0
    if m.obs_logpdf isa Observation
        return Float64(observation_logpdf(m.obs_logpdf, y, x))
    end
    return Float64(m.obs_logpdf(y, x, θ, Int(t)))
end

struct _SSMFilterContext{M <: StateSpaceModel, Θ} <: _AbstractFilterContext
    model::M
    θ::Θ
end

_filter_context(m::StateSpaceModel, θ) = _SSMFilterContext(m, θ)
_init_particle(rng::AbstractRNG, ctx::_SSMFilterContext) = ctx.model.init(rng, ctx.θ)
function _transition_particle(rng::AbstractRNG, ctx::_SSMFilterContext, x_prev, t::Int)
    return ctx.model.transition(rng, x_prev, ctx.θ, t)
end
function _step_obs_logpdf(ctx::_SSMFilterContext, x, t::Int)
    m = ctx.model
    return observation_logpdf(m, m.observations[t], x, ctx.θ, t)
end
_has_transition_logpdf(m::StateSpaceModel) = m.transition_logpdf !== nothing
function _has_joint_logpdf(m::StateSpaceModel)
    return m.init_logpdf !== nothing && m.transition_logpdf !== nothing
end
function _init_logpdf(ctx::_SSMFilterContext, x1)
    fn = ctx.model.init_logpdf
    fn === nothing &&
        throw(ArgumentError("init_logpdf is not defined on this StateSpaceModel"))
    return Float64(fn(x1, ctx.θ))
end
function _step_transition_logpdf(ctx::_SSMFilterContext, x_prev, x_curr, t::Int)
    fn = ctx.model.transition_logpdf
    fn === nothing &&
        throw(ArgumentError("transition_logpdf is not defined on this StateSpaceModel"))
    return Float64(fn(x_prev, x_curr, ctx.θ, t))
end

# ------------------------------------------------------------------ CAStateSpaceModel

_copy_ca_state(u::AbstractArray) = copy(u)
_copy_ca_state(u::NamedTuple) = map(copy, u)
_copy_ca_state(u) = deepcopy(u)

"""
    CAStateSpaceModel(prob::CAProblem, observation, observations;
                      obs_times=nothing, parameters=identity, init_state=nothing,
                      alg=get(prob.kwargs, :alg, Synchronous()),
                      backend=get(prob.kwargs, :backend, ArrayBackend(; threaded=false)),
                      solve_kwargs=NamedTuple())

A state-space model built directly from a `CellularAutomataCore.CAProblem` and
a `CellularAutomataCore.Observation` model (or a callable `θ -> Observation`
when observation parameters are inferred jointly with dynamics parameters).

- `observations` is a vector of length ``T`` holding the survey reports at
  `obs_times` (an entry of `nothing` indicates an unobserved step with
  observation log-likelihood `0.0`, useful for retaining every integer step in
  the latent trajectory when surveys are spaced apart).
- `obs_times` defaults to `(t0 + 1):(t0 + T)` for discrete schemes, where
  `t0 = prob.tspan[1]`. For `Gillespie()`, pass `obs_times` explicitly.
- `parameters(θ)` maps the inference parameter `NamedTuple` `θ` to the
  problem's parameter object `p`.
- `init_state`, if provided, is a function `(rng, θ) -> u0` sampling the state
  at `t0`; otherwise `prob.u0` is used.

When `prob` uses a `ProbabilisticRule` (or built-in deterministic rule) with
`Synchronous()` or `Stochastic(q)`, unit-spaced `obs_times`, no callbacks, and
fixed `prob.u0`, exact single-step transition log-densities are automatically
computed via `CellularAutomataCore.transition_logpdf`, enabling ancestor
sampling ([`ParticleGibbs`](@ref)) and automatic Metropolis-Hastings parameter
updates with no extra user code.
"""
struct CAStateSpaceModel{
        Pr <: CAProblem, Ob, Y <: AbstractVector, OT <: AbstractVector, Pf, Is,
        Alg <: AbstractScheme, B <: AbstractBackend, SK <: NamedTuple,
    } <:
    AbstractStateSpaceModel
    prob::Pr
    observation::Ob
    observations::Y
    obs_times::OT
    parameters::Pf
    init_state::Is
    alg::Alg
    backend::B
    solve_kwargs::SK
    function CAStateSpaceModel(
            prob::CAProblem, observation, observations::AbstractVector;
            obs_times = nothing, parameters = identity, init_state = nothing,
            alg::AbstractScheme = get(prob.kwargs, :alg, Synchronous()),
            backend::AbstractBackend = get(
                prob.kwargs, :backend,
                ArrayBackend(; threaded = false)
            ),
            solve_kwargs::NamedTuple = NamedTuple()
        )
        isempty(observations) && throw(ArgumentError("observations must be non-empty"))
        supports(backend, alg) ||
            throw(ArgumentError("backend $(typeof(backend)) does not support scheme $(typeof(alg))"))
        check_problem(backend, prob, alg)
        t0 = prob.tspan[1]
        times = if obs_times === nothing
            alg isa Gillespie &&
                throw(ArgumentError("obs_times must be provided when alg is Gillespie()"))
            collect((Int(t0) + 1):(Int(t0) + length(observations)))
        else
            ts = collect(obs_times)
            length(ts) == length(observations) ||
                throw(ArgumentError("obs_times and observations must have the same length, got $(length(ts)) and $(length(observations))"))
            first(ts) >= t0 ||
                throw(ArgumentError("first observation time $(first(ts)) cannot precede prob.tspan[1] ($t0)"))
            for i in 2:length(ts)
                ts[i] > ts[i - 1] ||
                    throw(ArgumentError("obs_times must be strictly increasing, got $ts"))
            end
            if alg isa Gillespie
                Float64.(ts)
            else
                all(isinteger, ts) ||
                    throw(ArgumentError("discrete scheme $alg requires integer obs_times, got $ts"))
                Int.(ts)
            end
        end
        return new{
            typeof(prob), typeof(observation), typeof(observations), typeof(times),
            typeof(parameters), typeof(init_state), typeof(alg), typeof(backend),
            typeof(solve_kwargs),
        }(
            prob, observation, observations, times, parameters,
            init_state, alg, backend, solve_kwargs
        )
    end
end

function Base.show(io::IO, m::CAStateSpaceModel)
    return print(
        io, "CAStateSpaceModel(", m.prob.rule, ", ", length(m), " steps, ",
        m.alg, ")"
    )
end

function CellularAutomataCore.observation_logpdf(m::CAStateSpaceModel, y, x, θ, t::Integer)
    y === nothing && return 0.0
    return Float64(observation_logpdf(_resolve_observation(m.observation, θ), y, x))
end

struct _CAFilterContext{M <: CAStateSpaceModel, Θ, P, Ob, Buf} <: _AbstractFilterContext
    model::M
    θ::Θ
    p::P
    obs::Ob
    buf::Buf
    fast::Bool
end

function _filter_context(m::CAStateSpaceModel, θ)
    p = m.parameters(θ)
    obs_obj = _resolve_observation(m.observation, θ)
    fast = !(m.alg isa Gillespie) && !haskey(m.prob.kwargs, :callback) &&
        isempty(m.solve_kwargs)
    buf = fast ? allocate_state(m.backend, m.prob, m.alg) : nothing
    return _CAFilterContext(m, θ, p, obs_obj, buf, fast)
end

function _ca_advance_interval(
        rng::AbstractRNG, ctx::_CAFilterContext, x_prev, t_start,
        t_end
    )
    t_end == t_start && return _copy_ca_state(x_prev)
    m = ctx.model
    seed = rand(rng, UInt64)
    buf = ctx.buf
    if ctx.fast && buf !== nothing
        set_state!(m.backend, buf, x_prev)
        prob_s = remake(m.prob; seed = seed)
        for t in Int(t_start):(Int(t_end) - 1)
            advance!(m.backend, buf, prob_s, m.alg, ctx.p, t)
        end
        return current_state(m.backend, buf)
    end
    prob_s = remake(m.prob; u0 = x_prev, tspan = (t_start, t_end), p = ctx.p, seed = seed)
    sol = solve(
        prob_s, m.alg; backend = m.backend, save_everystep = false, save_start = false,
        save_end = true, m.solve_kwargs...
    )
    return final_state(sol)
end

function _init_particle(rng::AbstractRNG, ctx::_CAFilterContext)
    m = ctx.model
    init_fn = m.init_state
    u0 = init_fn === nothing ? m.prob.u0 : init_fn(rng, ctx.θ)
    return _ca_advance_interval(rng, ctx, u0, m.prob.tspan[1], m.obs_times[1])
end

function _transition_particle(rng::AbstractRNG, ctx::_CAFilterContext, x_prev, t::Int)
    m = ctx.model
    return _ca_advance_interval(rng, ctx, x_prev, m.obs_times[t - 1], m.obs_times[t])
end

function _step_obs_logpdf(ctx::_CAFilterContext, x, t::Int)
    y = ctx.model.observations[t]
    y === nothing && return 0.0
    return Float64(observation_logpdf(ctx.obs, y, x))
end

function _has_transition_logpdf(m::CAStateSpaceModel)
    m.alg isa Union{Synchronous, Stochastic} || return false
    haskey(m.prob.kwargs, :callback) && return false
    m.prob.rule isa Union{BlockRule, EventRule, LocalRule} && return false
    for i in 2:length(m.obs_times)
        m.obs_times[i] - m.obs_times[i - 1] == 1 || return false
    end
    return true
end

function _has_joint_logpdf(m::CAStateSpaceModel)
    _has_transition_logpdf(m) || return false
    m.init_state === nothing || return false
    d0 = m.obs_times[1] - m.prob.tspan[1]
    return d0 == 0 || d0 == 1
end

function _init_logpdf(ctx::_CAFilterContext, x1)
    m = ctx.model
    t0 = Int(m.prob.tspan[1])
    if Int(m.obs_times[1]) == t0
        return x1 == m.prob.u0 ? 0.0 : -Inf
    end
    return Float64(transition_logpdf(m.prob, m.prob.u0, x1, t0; p = ctx.p, alg = m.alg))
end

function _step_transition_logpdf(ctx::_CAFilterContext, x_prev, x_curr, t::Int)
    m = ctx.model
    return Float64(
        transition_logpdf(
            m.prob, x_prev, x_curr, Int(m.obs_times[t - 1]);
            p = ctx.p, alg = m.alg
        )
    )
end

function _joint_logpdf(m::AbstractStateSpaceModel, xs::AbstractVector, θ)
    ctx = _filter_context(m, θ)
    ll = _init_logpdf(ctx, xs[1])
    (ll == -Inf || isnan(ll)) && return -Inf
    obs1 = _step_obs_logpdf(ctx, xs[1], 1)
    (obs1 == -Inf || isnan(obs1)) && return -Inf
    ll += obs1
    for t in 2:length(m)
        tl = _step_transition_logpdf(ctx, xs[t - 1], xs[t], t)
        (tl == -Inf || isnan(tl)) && return -Inf
        ol = _step_obs_logpdf(ctx, xs[t], t)
        (ol == -Inf || isnan(ol)) && return -Inf
        ll += tl + ol
    end
    return ll
end
