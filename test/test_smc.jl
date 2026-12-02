# Sequential Monte Carlo (BootstrapParticleFilter / smc_filter / particle_filter):
# 1. Exact log-marginal-likelihood unbiasedness and filtering accuracy against an exact
#    analytical 2-state discrete Hidden Markov Model forward algorithm.
# 2. Live CellularAutomataCore CAProblem + Observation particle filtering.

# Exact forward algorithm for a 2-state symmetric HMM:
#   x_1 ~ Uniform({1, 2}), P(x_t = x_{t-1}) = p, y_t | x_t = k ~ Normal(μ[k], σ)
function hmm_exact_forward(
        y::AbstractVector{Float64}, p::Real;
        μ = (-1.0, 1.0), σ = 0.8
    )
    T = length(y)
    P = [p 1 - p; 1 - p p]
    α = [0.5, 0.5]
    loglik = 0.0
    filt = Matrix{Float64}(undef, T, 2)
    for t in 1:T
        pred = t == 1 ? α : P' * α
        em = [pdf(Normal(μ[1], σ), y[t]), pdf(Normal(μ[2], σ), y[t])]
        u = pred .* em
        c = sum(u)
        loglik += log(c)
        α = u ./ c
        filt[t, :] = α
    end
    return loglik, filt
end

function make_hmm_ssm(y::AbstractVector{Float64}; μ = (-1.0, 1.0), σ = 0.8)
    init = (rng, θ) -> rand(rng) < 0.5 ? 1 : 2
    transition = (rng, x, θ, t) -> rand(rng) < θ.p ? x : (3 - x)
    obs_ll = (yt, x, θ, t) -> logpdf(Normal(μ[x], σ), yt)
    init_ll = (x, θ) -> -log(2.0)
    trans_ll = (xp, xc, θ, t) -> log(xp == xc ? θ.p : 1 - θ.p)
    return StateSpaceModel(
        init, transition, obs_ll, y; init_logpdf = init_ll,
        transition_logpdf = trans_ll
    )
end

@testset "SMC particle filtering" begin
    # Simulate a deterministic HMM dataset
    rng_data = Xoshiro(101)
    T = 15
    p_true = 0.8
    μ_hmm = (-1.0, 1.0)
    σ_hmm = 0.8
    x_true = Vector{Int}(undef, T)
    y_hmm = Vector{Float64}(undef, T)
    x_true[1] = rand(rng_data) < 0.5 ? 1 : 2
    y_hmm[1] = μ_hmm[x_true[1]] + σ_hmm * randn(rng_data)
    for t in 2:T
        x_true[t] = rand(rng_data) < p_true ? x_true[t - 1] : (3 - x_true[t - 1])
        y_hmm[t] = μ_hmm[x_true[t]] + σ_hmm * randn(rng_data)
    end
    hmm = make_hmm_ssm(y_hmm; μ = μ_hmm, σ = σ_hmm)

    @testset "exact HMM log-marginal-likelihood and filtering accuracy" begin
        exact_ll, exact_filt = hmm_exact_forward(y_hmm, p_true; μ = μ_hmm, σ = σ_hmm)

        for method in (:systematic, :stratified, :multinomial)
            pf = BootstrapParticleFilter(;
                nparticles = 2_000, resampling = method,
                ess_threshold = 0.5, store_trajectories = true
            )
            res = smc_filter(Xoshiro(202), hmm, (p = p_true,), pf)
            @test res isa SMCResult{Int}
            @test loglikelihood(res) == res.loglikelihood
            @test abs(loglikelihood(res) - exact_ll) < 0.08
            @test sum(res.incremental_loglik) ≈ loglikelihood(res)
            @test sum(res.weights) ≈ 1.0
            @test length(res.ess) == T && all(e -> 1 <= e <= 2_000 + 1.0e-6, res.ess)
            # Final filtered state probability matches exact HMM forward distribution
            p_state2 = sum(
                res.weights[i]
                    for i in eachindex(res.particles)
                    if res.particles[i] == 2
            )
            @test abs(p_state2 - exact_filt[T, 2]) < 0.05
            # Trajectory sampling works
            path = sample_trajectory(Xoshiro(203), res)
            @test length(path) == T && all(x -> x in (1, 2), path)
        end

        # Unbiasedness of p̂(y_{1:T} | θ) on the probability scale across 300 seeded runs
        # with moderate particle count (N = 40) and adaptive resampling (ess_threshold = 0.5)
        exact_lik = exp(exact_ll)
        R = 300
        lik_ests = Vector{Float64}(undef, R)
        rng_u = Xoshiro(204)
        pf_u = BootstrapParticleFilter(;
            nparticles = 40, resampling = :systematic,
            ess_threshold = 0.5
        )
        for r in 1:R
            lik_ests[r] = exp(loglikelihood(smc_filter(rng_u, hmm, (p = p_true,), pf_u)))
        end
        se = std(lik_ests) / sqrt(R)
        @test abs(mean(lik_ests) - exact_lik) < 3.5 * se

        # Reproducibility and particle_filter alias
        r1 = smc_filter(Xoshiro(205), hmm, (p = 0.7,); nparticles = 200)
        r2 = particle_filter(Xoshiro(205), hmm, (p = 0.7,); nparticles = 200)
        @test loglikelihood(r1) == loglikelihood(r2)
        @test r1.weights == r2.weights && r1.particles == r2.particles
        @test startswith(sprint(show, r1), "SMCResult(200 particles, 15 steps")
        @test startswith(
            sprint(show, BootstrapParticleFilter()),
            "BootstrapParticleFilter("
        )

        # Adaptive resampling boundary modes
        # Never resampling (SIS): test on a shorter horizon so SIS ESS remains healthy
        hmm_short = make_hmm_ssm(y_hmm[1:6]; μ = μ_hmm, σ = σ_hmm)
        exact_ll_short, _ = hmm_exact_forward(y_hmm[1:6], p_true; μ = μ_hmm, σ = σ_hmm)
        r_never = smc_filter(
            Xoshiro(206), hmm_short, (p = p_true,); nparticles = 4_000,
            ess_threshold = 0.0
        )
        @test !any(r_never.resampled)
        @test abs(loglikelihood(r_never) - exact_ll_short) < 0.1

        r_always = smc_filter(
            Xoshiro(207), hmm, (p = p_true,); nparticles = 2_000,
            ess_threshold = 1.0
        )
        @test !r_always.resampled[1] && all(r_always.resampled[2:end])
        @test abs(loglikelihood(r_always) - exact_ll) < 0.08

        # Trajectory error when store_trajectories=false
        @test_throws ArgumentError sample_trajectory(Xoshiro(1), r1)

        # Graceful collapse when all particles have -Inf likelihood
        bad_ssm = StateSpaceModel(
            (r, θ) -> 1, (r, x, θ, t) -> 1, (y, x, θ, t) -> -Inf,
            [1.0, 2.0]
        )
        r_bad = smc_filter(
            Xoshiro(1), bad_ssm, (p = 0.5,); nparticles = 20,
            store_trajectories = true
        )
        @test loglikelihood(r_bad) == -Inf
        @test_throws ArgumentError sample_trajectory(Xoshiro(1), r_bad)

        # Invalid arguments
        @test_throws ArgumentError BootstrapParticleFilter(; nparticles = 0)
        @test_throws ArgumentError BootstrapParticleFilter(; resampling = :bogus)
        @test_throws ArgumentError BootstrapParticleFilter(; ess_threshold = 1.5)
    end

    @testset "live CAProblem + Observation particle filter" begin
        si = ProbabilisticRule(VonNeumann(1)) do c, n, ctx
            c == 1 && return (Int8(1) => 1.0,)
            q = 1 - (1 - ctx.p.β)^count(==(1), n)
            return (Int8(0) => 1 - q, Int8(1) => q)
        end
        u0 = zeros(Int8, 5, 5)
        u0[3, 3] = 1
        prob = CAProblem(si, u0, 6, (β = 0.35,); seed = 77)
        sol = solve(prob)
        obs = Observation(Detection(0.05, 0.9); signal = s -> s == 1)
        ys = [
            simulate_observation(obs, sol.u[k], k - 1; seed = 400 + k)
                for k in 2:length(sol.u)
        ]

        res_true = smc_filter(
            Xoshiro(301), prob, obs, ys, (β = 0.35,); nparticles = 200,
            store_trajectories = true
        )
        res_low = smc_filter(Xoshiro(302), prob, obs, ys, (β = 0.02,); nparticles = 200)
        res_high = smc_filter(Xoshiro(303), prob, obs, ys, (β = 0.95,); nparticles = 200)
        @test isfinite(loglikelihood(res_true))
        @test loglikelihood(res_true) > loglikelihood(res_low)
        @test loglikelihood(res_true) > loglikelihood(res_high)
        @test sum(res_true.weights) ≈ 1.0
        traj = sample_trajectory(Xoshiro(304), res_true)
        @test length(traj) == 6 && all(u -> size(u) == (5, 5), traj)

        # Multi-step survey gaps vs nothing-padded unit steps give consistent estimates
        u0_small = zeros(Int8, 3, 3)
        u0_small[2, 2] = 1
        prob_small = CAProblem(si, u0_small, 4, (β = 0.35,); seed = 78)
        sol_small = solve(prob_small)
        ys_small = [
            simulate_observation(obs, sol_small.u[k], k - 1; seed = 420 + k)
                for k in 2:length(sol_small.u)
        ]
        ys_sparse = ys_small[[2, 4]]
        ys_padded = Any[nothing, ys_small[2], nothing, ys_small[4]]
        r_sparse = particle_filter(
            Xoshiro(305), prob_small, obs, ys_sparse, (β = 0.35,);
            obs_times = [2, 4], nparticles = 800
        )
        r_padded = particle_filter(
            Xoshiro(306), prob_small, obs, ys_padded, (β = 0.35,);
            nparticles = 800
        )
        @test abs(loglikelihood(r_sparse) - loglikelihood(r_padded)) < 0.35
    end
end
