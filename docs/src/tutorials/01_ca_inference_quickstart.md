# Quickstart: fitting a spatial SI cellular automaton with PMMH and ABC-SMC
Simon Frost

- [Ecological question](#ecological-question)
- [1. Simulate a noisy epidemic on a small
  grid](#1-simulate-a-noisy-epidemic-on-a-small-grid)
- [2. Fit $\beta$ by Particle Marginal Metropolis–Hastings
  (PMMH)](#2-fit-beta-by-particle-marginal-metropolishastings-pmmh)
- [3. Fit $\beta$ by Approximate Bayesian Computation
  (ABC-SMC)](#3-fit-beta-by-approximate-bayesian-computation-abc-smc)
- [4. Check parameter recovery](#4-check-parameter-recovery)
- [Larger ecological case studies](#larger-ecological-case-studies)

## Ecological question

Suppose a plant pathogen spreads across a small grid of trees from a
single central focus. Each time step, every susceptible tree (`0`)
becomes infected (`1`) independently with per-neighbour transmission
probability $\beta$ across its four nearest neighbours (von Neumann
neighbourhood). Field surveys detect infected trees with sensitivity
`0.90` and false-positive rate `0.05`.

Can we recover the true transmission parameter $\beta$ from noisy survey
snapshots—both by **Particle Marginal Metropolis–Hastings (PMMH)** using
the full observation likelihood and by **Approximate Bayesian
Computation SMC (ABC-SMC)** using summary statistics?

## 1. Simulate a noisy epidemic on a small grid

We build a `ProbabilisticRule` and `CAProblem` from
`CellularAutomataCore`, simulate six steps with
$\beta_{\text{true}} = 0.35$, and generate noisy binary survey maps via
`Observation(Detection(0.05, 0.90))`.

``` julia
using CellularAutomataCore
using CellularAutomataInference
using Distributions: Uniform
using Markdown: Markdown
using Plots
using Random: Xoshiro
using Statistics: mean, quantile, std

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
Plots.default(;
    size = (640, 360), dpi = 200, framestyle = :box,
    titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 9,
    left_margin = 4Plots.mm, bottom_margin = 4Plots.mm, linewidth = 2,
)

si_rule = ProbabilisticRule(VonNeumann(1)) do c, nbrs, ctx
    c == 1 && return (Int8(1) => 1.0,)
    q = 1.0 - (1.0 - ctx.p.β)^count(==(1), nbrs)
    return (Int8(0) => 1.0 - q, Int8(1) => q)
end

u0 = zeros(Int8, 4, 4)
u0[2, 2] = 1
β_true = 0.35
prob = CAProblem(si_rule, u0, 6, (β = β_true,); seed = 7)
sol = solve(prob)

obs_model = Observation(Detection(0.05, 0.90); signal = s -> s == 1)
ys = [simulate_observation(obs_model, sol.u[k], k - 1; seed = 200 + k) for k in 2:length(sol.u)]

true_counts = [count(==(1), sol.u[k]) for k in 2:length(sol.u)]
obs_counts = [count(y) for y in ys]

Markdown.parse(
    "| step | true infected | observed positives |\n|:--|--:|--:|\n" *
    join(["| $t | $(true_counts[t]) | $(obs_counts[t]) |" for t in eachindex(ys)], "\n")
)
```

| step | true infected | observed positives |
|:-----|--------------:|-------------------:|
| 1    |             4 |                  4 |
| 2    |             6 |                  4 |
| 3    |            10 |                 11 |
| 4    |            13 |                 12 |
| 5    |            15 |                 14 |
| 6    |            16 |                 13 |

## 2. Fit $\beta$ by Particle Marginal Metropolis–Hastings (PMMH)

`pmmh_sample` runs a bootstrap particle filter inside
Metropolis–Hastings directly on `(prob, obs_model, ys)` without needing
an analytical marginal likelihood:

``` julia
priors = (β = Uniform(0.0, 1.0),)

pmmh_res = pmmh_sample(
    Xoshiro(101), prob, obs_model, ys, priors, 500;
    burnin = 150, nparticles = 120, adapt_after = 40,
    initial_params = (β = 0.4,),
)
pmmh_sum = posterior_summary(pmmh_res)
```

    (β = (mean = 0.38760205890838983, sd = 0.07577118044534165, q = [0.2532653353879009, 0.3805629571545572, 0.5470259302076774], ess = 42.18234118859837),)

## 3. Fit $\beta$ by Approximate Bayesian Computation (ABC-SMC)

When an observation likelihood is hard to write down—or when we only
have summary counts rather than full spatial maps—`abc_smc` matches
simulated summaries directly to the observed trajectory. Here we match
the sequence of positive counts across time steps:

``` julia
function simulate_counts(θ, seed)
    s = solve(remake(prob; p = θ, seed = seed))
    return [count(simulate_observation(obs_model, s.u[k], k - 1; seed = seed + k)) for k in 2:length(s.u)]
end

count_distance(sim_c, obs_c) = sqrt(sum(abs2, sim_c .- obs_c))

abc_res = abc_smc(
    simulate_counts, priors, count_distance, obs_counts;
    tolerance = 2.5, nparticles = 150, rng = Xoshiro(202),
)
abc_sum = posterior_summary(abc_res)
```

    (β = (mean = 0.40973601152236994, sd = 0.1078477529947967, q = [0.2231967855873188, 0.3917971439015083, 0.6813598878731177], ess = 86.00000000000001),)

## 4. Check parameter recovery

Both samplers place the true value $\beta_{\text{true}} = 0.35$ squarely
inside their 95% credible intervals, with PMMH yielding a sharper
posterior because it uses the cell-by-cell spatial observation
likelihood rather than only total positive counts:

``` julia
rows = [
    ["True value", β_true, "-", "-", "-"],
    ["PMMH (spatial likelihood)", round(pmmh_sum.β.mean; digits = 3),
     round(pmmh_sum.β.sd; digits = 3),
     "($(round(pmmh_sum.β.q[1]; digits = 3)), $(round(pmmh_sum.β.q[3]; digits = 3)))",
     round(pmmh_sum.β.ess; digits = 1)],
    ["ABC-SMC (count summary)", round(abc_sum.β.mean; digits = 3),
     round(abc_sum.β.sd; digits = 3),
     "($(round(abc_sum.β.q[1]; digits = 3)), $(round(abc_sum.β.q[3]; digits = 3)))",
     round(abc_sum.β.ess; digits = 1)],
]

Markdown.parse(
    "| method | mean | sd | 95% CI | ESS |\n|:--|:--:|--:|:--:|--:|\n" *
    join(["| " * join(string.(r), " | ") * " |" for r in rows], "\n")
)
```

| method                    | mean  |    sd |     95% CI     |  ESS |
|:--------------------------|:-----:|------:|:--------------:|-----:|
| True value                | 0.35  |    \- |       \-       |   \- |
| PMMH (spatial likelihood) | 0.388 | 0.076 | (0.253, 0.547) | 42.2 |
| ABC-SMC (count summary)   | 0.41  | 0.108 | (0.223, 0.681) | 86.0 |

``` julia
p = histogram(
    pmmh_res[:β];
    bins = 20, normalize = :pdf, alpha = 0.45, color = :steelblue,
    label = "PMMH posterior", xlabel = "Transmission probability β",
    ylabel = "Posterior density",
    title = "Parameter recovery on a 4×4 noisy SI cellular automaton",
)
histogram!(
    p, vec(abc_res.values);
    weights = abc_res.weights, bins = 20, normalize = :pdf, alpha = 0.45,
    color = :darkorange, label = "ABC-SMC posterior",
)
vline!(p, [β_true]; color = :black, linestyle = :dash, label = "True β = 0.35")
p
```

![](01_ca_inference_quickstart_files/figure-commonmark/cell-6-output-1.svg)

## Larger ecological case studies

For full field-scale applications using `CellularAutomataInference.jl`,
see the worked case studies in `EcologicalCellularAutomata.jl`:

- [Vignette 32: Fitting Bahia bark scaling of
  citrus](https://github.com/ecorecipes/EcologicalCellularAutomata.jl/blob/main/vignettes/32_citrus_fitting/32_citrus_fitting.md)
- [Vignette 33: Fitting flavescence dorée in a
  vineyard](https://github.com/ecorecipes/EcologicalCellularAutomata.jl/blob/main/vignettes/33_flavescence_doree/33_flavescence_doree.md)
