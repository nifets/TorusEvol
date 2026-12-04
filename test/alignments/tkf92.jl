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
