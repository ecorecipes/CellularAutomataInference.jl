# Particle MCMC (PMMH, Particle Gibbs with CSMC / PGAS) and SMC²:
# 1. Posterior and marginal-evidence recovery on an exact analytical 2-state HMM
#    (exact posterior mean, SD and marginal evidence computed by fine quadrature).
# 2. Live CellularAutomataCore CAProblem + Observation recovery (1D and 2D joint
#    dynamics + observation inference).

function hmm_exact_posterior(y::AbstractVector{Float64}; μ = (-1.0, 1.0), σ = 0.8, ngrid = 1_000)
    h = 1.0 / ngrid
    ps = [(i - 0.5) * h for i in 1:ngrid]
    lls = [hmm_exact_forward(y, p; μ, σ)[1] for p in ps]
    m_ll = maximum(lls)
    ws = exp.(lls .- m_ll)
    Z_norm = sum(ws)
    logZ = m_ll + log(Z_norm * h)
    post = ws ./ Z_norm
    post_mean = sum(post .* ps)
    post_sd = sqrt(sum(post .* (ps .- post_mean) .^ 2))
    return (mean = post_mean, sd = post_sd, logZ = logZ)
end

@testset "PMMH, Particle Gibbs (CSMC / PGAS) and SMC2" begin
    # Exact analytical HMM benchmark
    rng_data = Xoshiro(501)
    T_hmm = 16
    p_true = 0.8
    μ_hmm = (-1.0, 1.0)
    σ_hmm = 0.8
    x_hmm = Vector{Int}(undef, T_hmm)
    y_hmm = Vector{Float64}(undef, T_hmm)
    x_hmm[1] = rand(rng_data) < 0.5 ? 1 : 2
    y_hmm[1] = μ_hmm[x_hmm[1]] + σ_hmm * randn(rng_data)
    for t in 2:T_hmm
        x_hmm[t] = rand(rng_data) < p_true ? x_hmm[t - 1] : (3 - x_hmm[t - 1])
        y_hmm[t] = μ_hmm[x_hmm[t]] + σ_hmm * randn(rng_data)
    end
    hmm = make_hmm_ssm(y_hmm; μ = μ_hmm, σ = σ_hmm)
    priors_hmm = (p = Uniform(0, 1),)
    exact = hmm_exact_posterior(y_hmm; μ = μ_hmm, σ = σ_hmm)

    @testset "PMMH on exact HMM" begin
        res = pmmh_sample(
            Xoshiro(601), hmm, priors_hmm, 600; burnin = 150, nparticles = 60,
            adapt_after = 40, initial_params = (p = 0.5,),
            store_trajectories = true
        )
        @test res isa PMMHResult
        @test length(res) == 600 && res.burnin == 150 && res.nparticles == 60
        @test length(res.trajectories) == 600
        @test length(res.loglikelihood) == 600 && length(res.logposterior) == 600
        @test 0.1 < res.acceptance < 0.9
        @test res.ess.p > 10
        @test startswith(sprint(show, res), "PMMHResult: 600 iterations of p")
        sm = posterior_summary(res)
        @test abs(sm.p.mean - exact.mean) < 0.05
        @test abs(sm.p.sd - exact.sd) < 0.35 * exact.sd
        @test effective_sample_size(res, :p) == res.ess.p

        # Seeded reproducibility
        again = pmmh_sample(
            Xoshiro(601), hmm, priors_hmm, 600; burnin = 150, nparticles = 60,
            adapt_after = 40, initial_params = (p = 0.5,),
            store_trajectories = true
        )
        @test again[:p] == res[:p] && again.loglikelihood == res.loglikelihood

        # Fixed proposal covariance and AbstractMCMC interface returning MCMCSamples
        chain = sample(
            Xoshiro(602), PMMHModel(hmm, priors_hmm),
            PMMH(; nparticles = 50, proposal_cov = 0.5), 300;
            discard_initial = 50, initial_params = (p = 0.5,), progress = false
        )
        @test chain isa MCMCSamples && length(chain) == 300
        @test abs(mean(chain[:p]) - exact.mean) < 0.07

        # Multi-chain diagnostics on Vector{PMMHResult}
        res2 = pmmh_sample(
            Xoshiro(603), hmm, priors_hmm, 600; burnin = 150, nparticles = 60,
            adapt_after = 40, initial_params = (p = 0.7,)
        )
        @test rhat([res, res2], :p) < 1.1
        sm2 = posterior_summary([res, res2])
        @test abs(sm2.p.mean - exact.mean) < 0.04

        # Error handling
        @test_throws ArgumentError PMMH(; nparticles = 0)
        @test_throws ArgumentError PMMH(; proposal_cov = -1.0)
        @test_throws ArgumentError PMMH(; proposal_cov = [0.1, -0.2])
        @test_throws ArgumentError pmmh_sample(Xoshiro(1), hmm, priors_hmm, 0)
        @test_throws SupportError pmmh_sample(
            Xoshiro(1), hmm, priors_hmm, 5;
            initial_params = (p = 1.5,)
        )
    end

    @testset "Particle Gibbs (CSMC and PGAS) on exact HMM" begin
        # Direct csmc_step across all three exact conditional resampling schemes
        init_res = smc_filter(
            Xoshiro(700), hmm, (p = p_true,); nparticles = 30,
            store_trajectories = true
        )
        ref0 = sample_trajectory(Xoshiro(701), init_res)
        for method in (:systematic, :stratified, :multinomial), as_flag in (true, false)
            path = csmc_step(
                Xoshiro(702), hmm, (p = p_true,), ref0; nparticles = 20,
                resampling = method, ancestor_sampling = as_flag
            )
            @test length(path) == T_hmm && all(x -> x in (1, 2), path)
        end

        # PGAS with automatic MH-within-Gibbs parameter updates
        pg_mh = particle_gibbs_sample(
            Xoshiro(703), hmm, priors_hmm, 600; burnin = 150,
            nparticles = 25, ancestor_sampling = true,
            parameter_steps = 2, initial_params = (p = 0.5,)
        )
        @test pg_mh isa ParticleGibbsResult
        @test length(pg_mh) == 600 && pg_mh.ancestor_sampling && pg_mh.burnin == 150
        @test length(pg_mh.trajectories) == 600
        @test startswith(sprint(show, pg_mh), "ParticleGibbsResult(PGAS, 25 particles)")
        sm_mh = posterior_summary(pg_mh)
        @test abs(sm_mh.p.mean - exact.mean) < 0.05
        @test abs(sm_mh.p.sd - exact.sd) < 0.35 * exact.sd

        # Exact conjugate Gibbs step: p | x_{1:T} ~ Beta(1 + n_stay, 1 + n_switch)
        function hmm_gibbs(rng, θ, traj)
            stays = count(t -> traj[t] == traj[t - 1], 2:length(traj))
            switches = (length(traj) - 1) - stays
            return (p = rand(rng, Beta(1 + stays, 1 + switches)),)
        end

        # PGAS + exact conjugate Gibbs
        pg_as = particle_gibbs_sample(
            Xoshiro(704), hmm, priors_hmm, 500; burnin = 100,
            nparticles = 20, ancestor_sampling = true,
            param_step = hmm_gibbs, initial_params = (p = 0.5,)
        )
        @test pg_as.acceptance == 1.0
        @test abs(posterior_summary(pg_as).p.mean - exact.mean) < 0.05
        @test abs(posterior_summary(pg_as).p.sd - exact.sd) < 0.35 * exact.sd

        # Plain CSMC (ancestor_sampling=false) + exact conjugate Gibbs
        pg_csmc = particle_gibbs_sample(
            Xoshiro(705), hmm, priors_hmm, 500; burnin = 100,
            nparticles = 25, ancestor_sampling = false,
            param_step = hmm_gibbs, initial_params = (p = 0.5,)
        )
        @test !pg_csmc.ancestor_sampling
        @test startswith(sprint(show, pg_csmc), "ParticleGibbsResult(CSMC, 25 particles)")
        @test abs(posterior_summary(pg_csmc).p.mean - exact.mean) < 0.05

        # AbstractMCMC interface returns MCMCSamples and multi-chain rhat works
        pg_chain = sample(
            Xoshiro(706),
            ParticleGibbsModel(
                hmm, priors_hmm;
                param_step = hmm_gibbs
            ),
            ParticleGibbs(; nparticles = 20, ancestor_sampling = true), 200;
            discard_initial = 50, initial_params = (p = 0.5,), progress = false
        )
        @test pg_chain isa MCMCSamples && length(pg_chain) == 200
        @test rhat([pg_as, pg_csmc], :p) < 1.15
        @test effective_sample_size(pg_as, :p) == pg_as.ess.p

        # Validation errors
        hmm_notrans = StateSpaceModel(
            hmm.init, hmm.transition, hmm.obs_logpdf,
            hmm.observations
        )
        @test_throws ArgumentError ParticleGibbsModel(hmm_notrans, priors_hmm)
        @test_throws ArgumentError csmc_step(
            Xoshiro(1), hmm_notrans, (p = 0.5,), ref0;
            ancestor_sampling = true
        )
        @test_throws ArgumentError ParticleGibbs(; nparticles = 1)
    end

    @testset "SMC2 on exact HMM" begin
        res = smc2_sample(
            Xoshiro(801), hmm, priors_hmm; ntheta = 120, nx = 40,
            ess_threshold = 0.5, rejuvenation_steps = 2
        )
        @test res isa SMC2Result
        @test length(res) == 120 && res.names == [:p]
        @test sum(res.weights) ≈ 1.0
        @test length(res.ess) == T_hmm
        @test length(res.nx_history) == T_hmm
        @test sum(res.incremental_logevidence) ≈ res.logevidence
        @test startswith(sprint(show, res), "SMC2Result: 120 parameter particles for p")
        # Posterior mean, SD and exact marginal model evidence recovery
        @test abs(res.mean.p - exact.mean) < 0.05
        @test abs(sqrt(res.cov[1, 1]) - exact.sd) < 0.35 * exact.sd
        @test abs(res.logevidence - exact.logZ) < 0.3
        @test res.quantiles.p[1] < res.quantiles.p[2] < res.quantiles.p[3]

        sm = posterior_summary(res)
        @test sm.p.mean ≈ res.mean.p
        @test sm.p.sd ≈ sqrt(res.cov[1, 1])

        # Seeded reproducibility
        again = smc2_sample(
            Xoshiro(801), hmm, priors_hmm; ntheta = 120, nx = 40,
            ess_threshold = 0.5, rejuvenation_steps = 2
        )
        @test again.values == res.values && again.weights == res.weights
        @test again.logevidence == res.logevidence

        # Automatic Nx doubling triggered when min_acceptance is high
        res_adapt = smc2_sample(
            Xoshiro(802), hmm, priors_hmm; ntheta = 40, nx = 10,
            max_nx = 40, ess_threshold = 0.9, adapt_nx = true,
            min_acceptance = 0.99, rejuvenation_steps = 1
        )
        @test maximum(res_adapt.nx_history) > 10
        @test !isempty(res_adapt.rejuvenation_times)
        @test length(res_adapt.acceptance_rates) == length(res_adapt.rejuvenation_times)

        # Validation errors
        @test_throws ArgumentError SMC2(; ntheta = 1)
        @test_throws ArgumentError SMC2(; nx = 1)
        @test_throws ArgumentError SMC2(; nx = 20, max_nx = 10)
        @test_throws ArgumentError res[:nonexistent]
    end

    @testset "live CAProblem + Observation recovery (PMMH, PGAS, SMC2)" begin
        si = ProbabilisticRule(VonNeumann(1)) do c, n, ctx
            c == 1 && return (Int8(1) => 1.0,)
            q = 1 - (1 - ctx.p.β)^count(==(1), n)
            return (Int8(0) => 1 - q, Int8(1) => q)
        end
        u0 = zeros(Int8, 3, 3)
        u0[2, 2] = 1
        prob = CAProblem(si, u0, 5, (β = 0.35,); seed = 91)
        sol = solve(prob)
        obs = Observation(Detection(0.1, 0.9); signal = s -> s == 1)
        ys = [
            simulate_observation(obs, sol.u[k], k - 1; seed = 500 + k)
                for k in 2:length(sol.u)
        ]
        priors_ca = (β = Uniform(0, 1),)

        # PMMH directly on CAProblem + Observation
        pmmh_ca = pmmh_sample(
            Xoshiro(901), prob, obs, ys, priors_ca, 250; burnin = 80,
            nparticles = 60, adapt_after = 30, initial_params = (β = 0.5,)
        )
        @test pmmh_ca isa PMMHResult && length(pmmh_ca) == 250
        @test all(isfinite, pmmh_ca.loglikelihood)
        @test 0.15 < pmmh_ca.acceptance < 0.85
        @test 0.2 < mean(pmmh_ca[:β]) < 0.8

        # Particle Gibbs (PGAS) directly on CAProblem + Observation using automatic
        # CellularAutomataCore.transition_logpdf
        pg_ca = particle_gibbs_sample(
            Xoshiro(902), prob, obs, ys, priors_ca, 250;
            burnin = 80, nparticles = 25, ancestor_sampling = true,
            adapt_after = 30, initial_params = (β = 0.5,)
        )
        @test pg_ca isa ParticleGibbsResult && pg_ca.ancestor_sampling
        @test length(pg_ca.trajectories) == 250
        @test all(tr -> length(tr) == 5 && size(tr[1]) == (3, 3), pg_ca.trajectories)
        @test 0.2 < mean(pg_ca[:β]) < 0.8

        # SMC² directly on CAProblem + Observation
        smc2_ca = smc2_sample(
            Xoshiro(903), prob, obs, ys, priors_ca; ntheta = 50, nx = 30,
            rejuvenation_steps = 2
        )
        @test smc2_ca isa SMC2Result && isfinite(smc2_ca.logevidence)
        @test 0.2 < smc2_ca.mean.β < 0.8

        # Tight consistency across PMMH, PGAS and SMC² on the same CA dataset
        @test abs(mean(pmmh_ca[:β]) - mean(pg_ca[:β])) < 0.08
        @test abs(smc2_ca.mean.β - mean(pg_ca[:β])) < 0.08
        @test abs(smc2_ca.mean.β - mean(pmmh_ca[:β])) < 0.08

        # 2D joint inference: dynamics parameter β + observation sensitivity sens
        obs_param = θ -> Observation(Detection(0.1, θ.sens); signal = s -> s == 1)
        priors_2d = (β = Uniform(0, 1), sens = Beta(8, 2))
        smc2_2d = smc2_sample(
            Xoshiro(904), prob, obs_param, ys, priors_2d;
            parameters = θ -> (β = θ.β,), ntheta = 40, nx = 25,
            rejuvenation_steps = 1
        )
        @test smc2_2d.names == [:β, :sens] && size(smc2_2d.cov) == (2, 2)
        @test isfinite(smc2_2d.logevidence)
        @test 0.2 < smc2_2d.mean.β < 0.8 && 0.5 < smc2_2d.mean.sens < 1.0

        # Aggregated Footprint + GaussianError Observation directly through SMC²
        u0_4 = zeros(Int8, 4, 4)
        u0_4[2, 2] = 1
        prob_4 = CAProblem(si, u0_4, 5, (β = 0.35,); seed = 95)
        sol_4 = solve(prob_4)
        fp = footprint(MapGrid((4, 4)), MapGrid((2, 2); spacing = 2))
        obs_fp = Observation(GaussianError(0.2); signal = s -> Float64(s), footprint = fp)
        ys_fp = [
            simulate_observation(obs_fp, sol_4.u[k], k - 1; seed = 550 + k)
                for k in 2:length(sol_4.u)
        ]
        smc2_fp = smc2_sample(
            Xoshiro(905), prob_4, obs_fp, ys_fp, priors_ca;
            ntheta = 30, nx = 25, rejuvenation_steps = 1
        )
        @test isfinite(smc2_fp.logevidence)
        @test 0.1 < smc2_fp.mean.β < 0.8
    end
end
