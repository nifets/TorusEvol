@testitem "TKF92 sequence lengths are stationary" setup=[Common] begin
    tkf = TKF92(λ=1.0, μ=1.1, r=0.4)
    stationary = TorusEvol.statdist(tkf)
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
    indels(state::TorusEvol.TKF92State) = (state.ancestor, state.descendants, state.matched)
    index = Dict(indels(state) => i for (i, state) in enumerate(plain.states))
    for (i, from) in enumerate(regime.states)
        lumped = zeros(length(plain.states))
        for (j, to) in enumerate(regime.states)
            lumped[index[indels(to)]] += regime.transitions[i, j]
        end
        @test lumped ≈ plain.transitions[index[indels(from)], :]
    end
end

@testitem "TKF92 star branches are pairs" setup=[Common] begin
    tkf = TKF92(λ=1.0, μ=1.1, r=0.4)
    ts = [1.0, 0.5]
    n = 20_000
    frequencies(alignments) = foldl((counts, a) -> (counts[a] = get(counts, a, 0) + 1; counts), alignments; init=Dict{Alignment,Int}())
    star = AlignmentHMM(tkf, ts)
    stars = [Alignment(rand(star)) for _ in 1:n]
    for (branch, t) in enumerate(ts)
        star_freqs = frequencies(alignment[[1, branch + 1]] for alignment in stars)
        pair = AlignmentHMM(tkf, [t])
        pair_freqs = frequencies(Alignment(rand(pair)) for _ in 1:n)
        for alignment in first.(sort(collect(pair_freqs); by=last, rev=true)[1:20])
            p, q = get(star_freqs, alignment, 0) / n, pair_freqs[alignment] / n
            @test p ≈ q atol=5sqrt((p * (1 - p) + q * (1 - q)) / n)
        end
    end
end

@testitem "TKF92 γ series is continuous" setup=[Common] begin
    tkf = TKF92(λ=1.0, μ=1.1, r=0.4)
    threshold = 1e-5 / tkf.μ
    below, above = TorusEvol.fragment_probabilities(tkf, [threshold * (1 - 1e-9), threshold * (1 + 1e-9)]).γ
    @test below ≈ above rtol=1e-6
end

@testitem "TKF92 logpdf matches sampling frequencies" setup=[Common] begin
    model = AlignmentHMM(TKF92(λ=1.0, μ=1.1, r=0.4), [0.7])
    n = 20_000
    paths = [rand(model) for _ in 1:n]
    counts = foldl((counts, path) -> (counts[path] = get(counts, path, 0) + 1; counts), paths; init=Dict{eltype(paths),Int}())
    for (path, count) in first(sort(collect(counts); by=last, rev=true), 20)
        p = exp(logpdf(model, path))
        @test count / n ≈ p atol=5sqrt(p * (1 - p) / n)
    end
end
