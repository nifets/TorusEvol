@testitem "TKF91 γ series is continuous" setup=[Common] begin
    tkf = TKF91(λ=1.0, μ=1.1)
    threshold = 1e-5 / tkf.μ
    below, above = TorusEvol.fragment_logprobabilities(tkf, [threshold * (1 - 1e-9), threshold * (1 + 1e-9)]).lγ
    @test exp(below) ≈ exp(above) rtol=1e-6
end

@testitem "TKF91 fragment probabilities are valid when the insertion rate is far below or close to the deletion rate" setup=[Common] begin
    for μ in (1e-4, 1.0, 1e3), κ in (1e-8, 1 - 1e-8)
        (; lβ, lγ) = TorusEvol.fragment_logprobabilities(TKF91(λ=κ * μ, μ=μ), [0.3, 0.8])
        @test all(<=(0), [lβ; lγ])
    end
end

@testitem "TKF91 star branches are pairs" setup=[Common] begin
    tkf = TKF91(λ=1.0, μ=1.1)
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
