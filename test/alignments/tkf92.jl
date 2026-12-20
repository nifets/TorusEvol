@testitem "TKF92 sequence lengths are stationary" setup=[Common] begin
    tkf = TKF92(λ=1.0, μ=1.1, r=0.4)
    stationary = TorusEvol.length_statdist(tkf)
    n = 20_000
    model = AlignmentHMM(tkf, [0.7])
    alignments = [Alignment(rand(model)) for _ in 1:n]
    for row in 1:2
        lengths = [sequence_lengths(alignment)[row] for alignment in alignments]
        for k in 0:5
            p = pdf(stationary, k)
            @test mean(==(k), lengths) ≈ p atol=5sqrt(p * (1 - p) / n)
        end
        @test mean(lengths) ≈ mean(stationary) rtol=0.05
    end
end

@testitem "TKF92 regimes don't change the indel process" setup=[Common] begin
    tkf = TKF92(λ=1.0, μ=1.1, r=0.4)
    ts = [1.0, 0.5]
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(substitution_process(:WAG),), (substitution_process(:LG),)])
    plain = AlignmentHMM(tkf, ts)
    regime = AlignmentHMM(tkf, regimes, ts)
    indels(state) = state
    indels(state::TorusEvol.TKF92State) = state.link
    index = Dict(indels(state) => i for (i, state) in enumerate(plain.states))
    for (i, from) in enumerate(regime.states)
        lumped = zeros(length(plain.states))
        for (j, to) in enumerate(regime.states)
            lumped[index[indels(to)]] += regime.transitions[i, j]
        end
        @test lumped ≈ plain.transitions[index[indels(from)], :]
    end
end

@testitem "TKF92 path logpdf is differentiable in the indel parameters" setup=[Common] begin
    using DifferentiationInterface, ForwardDiff, FiniteDifferences
    model(θ) = AlignmentHMM(TKF92(θ[1], θ[2], θ[3]),
                            RegimeProcess(switching_regimes([0.6, 0.4], θ[6]), [(substitution_process(:WAG),), (substitution_process(:LG),)]),
                            θ[4:5])
    θ = [0.5, 0.6, 0.4, 0.3, 0.8, 0.7]
    path = first(filter(path -> length(path) >= 5, [rand(model(θ)) for _ in 1:100]))
    f(θ) = logpdf(model(θ), path)
    @test gradient(f, AutoForwardDiff(), θ) ≈ grad(central_fdm(5, 1), f, θ)[1] rtol=1e-6
end

@testitem "TKF92 path logpdf gradient is finite at a branch length where a regime cannot jump back to itself" setup=[Common] begin
    using DifferentiationInterface, ForwardDiff
    model(θ) = AlignmentHMM(TKF92(θ[1], θ[2], θ[3]),
                            RegimeProcess(switching_regimes([0.6, 0.4], θ[6]), [(substitution_process(:WAG),), (substitution_process(:LG),)]),
                            θ[4:5])
    θ = [0.5, 0.6, 0.4, 1e-8, 0.8, 0.7]
    path = first(filter(path -> length(path) >= 5, [rand(model(θ)) for _ in 1:100]))
    @test all(isfinite, gradient(θ -> logpdf(model(θ), path), AutoForwardDiff(), θ))
end

@testitem "TKF92 path logpdf is -Inf for a path through a regime transition the model excludes" setup=[Common] begin
    sites = [(substitution_process(:WAG),), (substitution_process(:LG),)]
    switching = AlignmentHMM(TKF92(0.5, 0.6, 0.4), RegimeProcess(switching_regimes([0.6, 0.4], 0.7), sites), [0.3, 0.8])
    frozen = AlignmentHMM(TKF92(0.5, 0.6, 0.4), RegimeProcess(frozen_regimes([0.6, 0.4]), sites), [0.3, 0.8])
    path = first(filter(path -> any(state -> state.link.ancestor && any(transition -> transition.kind == TorusEvol.Jump, state.regimes[2]), path), [rand(switching) for _ in 1:1000]))
    @test logpdf(frozen, path) == -Inf
end
