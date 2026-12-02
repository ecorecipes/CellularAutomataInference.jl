# Direct CellularAutomataCore.Observation and path_logpdf wiring, ca_loglikelihood,
# StateSpaceModel and CAStateSpaceModel.

@testset "state-space models and Observation wiring" begin
    si = ProbabilisticRule(VonNeumann(1)) do c, n, ctx
        c == 1 && return (Int8(1) => 1.0,)
        q = 1 - (1 - ctx.p.β)^count(==(1), n)
        return (Int8(0) => 1 - q, Int8(1) => q)
    end
    u0 = zeros(Int8, 4, 4)
    u0[2, 2] = 1
    prob = CAProblem(si, u0, 5, (β = 0.35,); seed = 42)
    sol = solve(prob)

    obs_det = Observation(Detection(0.05, 0.9); signal = s -> s == 1)
    ys_det = [
        simulate_observation(obs_det, sol.u[k], k - 1; seed = 100 + k)
            for k in 2:length(sol.u)
    ]

    @testset "ca_loglikelihood agrees with CellularAutomataCore" begin
        @test ca_loglikelihood(prob, sol) ≈ path_logpdf(prob, sol)
        @test ca_loglikelihood(prob, sol.u; p = (β = 0.4,)) ≈
            path_logpdf(prob, sol.u; p = (β = 0.4,))

        obs_sum = sum(
            observation_logpdf(obs_det, ys_det[k], sol.u[k + 1])
                for k in eachindex(ys_det)
        )
        @test ca_loglikelihood(obs_det, ys_det, sol.u[2:end]) ≈ obs_sum
        @test ca_loglikelihood(obs_det, ys_det, sol.u[2:end], (β = 0.35,)) ≈ obs_sum

        joint_expected = path_logpdf(prob, sol) + obs_sum
        @test ca_loglikelihood(prob, sol, obs_det, ys_det) ≈ joint_expected
        @test ca_loglikelihood(prob, sol.u, obs_det, ys_det) ≈ joint_expected
        @test ca_loglikelihood(prob, sol, obs_det, ys_det; include_path = false) ≈ obs_sum
        @test ca_loglikelihood(prob, sol.u, obs_det, ys_det; include_path = false) ≈ obs_sum

        # Explicit obs_times alignment
        @test ca_loglikelihood(prob, sol, obs_det, ys_det[1:2:5]; obs_times = [1, 3, 5]) ≈
            path_logpdf(prob, sol) +
            sum(observation_logpdf(obs_det, ys_det[k], sol(k)) for k in (1, 3, 5))

        # Parameterised observation builder θ -> Observation
        obs_fn = θ -> Observation(Detection(0.05, θ.sens); signal = s -> s == 1)
        @test ca_loglikelihood(obs_fn, ys_det, sol.u[2:end], (sens = 0.9,)) ≈ obs_sum

        # Unobserved steps (nothing) contribute 0.0
        ys_gap = Any[ys_det[1], nothing, ys_det[3], nothing, ys_det[5]]
        @test ca_loglikelihood(obs_det, ys_gap, sol.u[2:end]) ≈
            sum(observation_logpdf(obs_det, ys_det[k], sol.u[k + 1]) for k in (1, 3, 5))

        # Footprint + GaussianError + Misclassification through CellularAutomataCore
        cg = MapGrid((4, 4))
        ug = MapGrid((2, 2); spacing = 2)
        fp = footprint(cg, ug)
        obs_gauss = Observation(GaussianError(0.15); signal = s -> Float64(s), footprint = fp)
        ys_gauss = [
            simulate_observation(obs_gauss, sol.u[k], k - 1; seed = 200 + k)
                for k in 2:length(sol.u)
        ]
        @test ca_loglikelihood(obs_gauss, ys_gauss, sol.u[2:end]) ≈
            sum(
            observation_logpdf(obs_gauss, ys_gauss[k], sol.u[k + 1])
                for k in eachindex(ys_gauss)
        )

        M = [0.9 0.1; 0.15 0.85]
        obs_mis = Observation(Misclassification(M; classes = (Int8(0), Int8(1))))
        ys_mis = [
            simulate_observation(obs_mis, sol.u[k], k - 1; seed = 300 + k)
                for k in 2:length(sol.u)
        ]
        @test ca_loglikelihood(obs_mis, ys_mis, sol.u[2:end]) ≈
            sum(
            observation_logpdf(obs_mis, ys_mis[k], sol.u[k + 1])
                for k in eachindex(ys_mis)
        )

        # Seamless wiring to PosteriorDensity
        ℓ = PosteriorDensity(θ -> ca_loglikelihood(prob, sol; p = θ), (β = Uniform(0, 1),))
        @test isfinite(LogDensityProblems.logdensity(ℓ, unconstrain(ℓ, (β = 0.35,))))

        # Validation errors
        @test_throws ArgumentError ca_loglikelihood(obs_det, Any[], Any[])
        @test_throws ArgumentError ca_loglikelihood(obs_det, ys_det[1:3], sol.u[2:end])
        @test_throws ArgumentError ca_loglikelihood(prob, sol, obs_det, ys_det[1:2])
        @test_throws ArgumentError ca_loglikelihood(
            θ -> :not_an_obs, ys_det, sol.u[2:end],
            (β = 0.3,)
        )
    end

    @testset "CAStateSpaceModel & StateSpaceModel" begin
        ssm = CAStateSpaceModel(prob, obs_det, ys_det)
        @test ssm isa AbstractStateSpaceModel
        @test length(ssm) == 5
        @test ssm.obs_times == [1, 2, 3, 4, 5]
        @test startswith(sprint(show, ssm), "CAStateSpaceModel(")
        @test observation_logpdf(ssm, ys_det[1], sol.u[2], (β = 0.35,), 1) ≈
            observation_logpdf(obs_det, ys_det[1], sol.u[2])
        @test observation_logpdf(ssm, nothing, sol.u[2], (β = 0.35,), 1) == 0.0
        @test CellularAutomataInference._has_transition_logpdf(ssm)
        @test CellularAutomataInference._has_joint_logpdf(ssm)
        @test CellularAutomataInference._joint_logpdf(ssm, sol.u[2:end], (β = 0.35,)) ≈
            ca_loglikelihood(prob, sol, obs_det, ys_det)

        # Multi-step obs_times disables 1-step transition_logpdf
        ssm_gap = CAStateSpaceModel(prob, obs_det, ys_det[1:2:5]; obs_times = [1, 3, 5])
        @test !CellularAutomataInference._has_transition_logpdf(ssm_gap)

        # LocalRule has no exact transition_logpdf
        lr = LocalRule(VonNeumann(1)) do c, n, ctx
            c == 1 && return Int8(1)
            q = 1 - (1 - ctx.p.β)^count(==(1), n)
            return bernoulli(ctx, q) ? Int8(1) : Int8(0)
        end
        ssm_lr = CAStateSpaceModel(CAProblem(lr, u0, 5, (β = 0.35,)), obs_det, ys_det)
        @test !CellularAutomataInference._has_transition_logpdf(ssm_lr)

        # Observation directly inside generic StateSpaceModel
        generic_ca = StateSpaceModel(
            (rng, θ) -> copy(u0), (rng, x, θ, t) -> copy(x),
            obs_det, ys_det
        )
        @test observation_logpdf(generic_ca, ys_det[1], u0, (β = 0.35,), 1) ≈
            observation_logpdf(obs_det, ys_det[1], u0)
        @test startswith(sprint(show, generic_ca), "StateSpaceModel(5 steps)")

        # Validation errors
        @test_throws ArgumentError StateSpaceModel(
            (r, θ) -> 0, (r, x, θ, t) -> x,
            (y, x, θ, t) -> 0.0, Float64[]
        )
        @test_throws ArgumentError CAStateSpaceModel(prob, obs_det, Any[])
        @test_throws ArgumentError CAStateSpaceModel(
            prob, obs_det, ys_det[1:2];
            obs_times = [1, 2, 3]
        )
        @test_throws ArgumentError CAStateSpaceModel(
            prob, obs_det, ys_det[1:2];
            obs_times = [2, 2]
        )
        @test_throws ArgumentError CAStateSpaceModel(
            prob, obs_det, ys_det[1:2];
            obs_times = [-1, 1]
        )
        @test_throws ArgumentError CAStateSpaceModel(
            prob, obs_det, ys_det[1:2];
            obs_times = [0.5, 1.5]
        )
    end
end
