@testitem "SequenceProcess transdist preserves statdist" setup=[Common] begin
    tkf = TKF92(λ=1.0, μ=1.1, r=0.4)
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(substitution_process(:WAG),), (substitution_process(:LG),)])
    process = SequenceProcess(tkf, regimes)
    stationary = TorusEvol.length_statdist(tkf)
    n = 5_000
    descendants = [rand(transdist(process, 0.5, rand(statdist(process)))) for _ in 1:n]
    lengths = length.(descendants)
    for k in 0:5
        p = pdf(stationary, k)
        @test mean(==(k), lengths) ≈ p atol=5sqrt(p * (1 - p) / n)
    end
    descendant_regimes = [site.regime for descendant in descendants for site in descendant]
    weights = probs(TorusEvol.regime_statdist(regimes))
    @test [mean(==(r), descendant_regimes) for r in 1:2] ≈ weights atol=0.02
end

@testitem "SequenceProcess transdist at small t keeps the ancestor" setup=[Common] begin
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(substitution_process(:WAG),), (substitution_process(:LG),)])
    process = SequenceProcess(TKF92(λ=1.0, μ=1.1, r=0.4), regimes)
    ancestors = [rand(statdist(process)) for _ in 1:200]
    @test mean(rand(transdist(process, 1e-6, ancestor)) == ancestor for ancestor in ancestors) > 0.99
end

@testitem "SequenceProcess stardist logpdf matches its simulated frequencies with observed and hidden regimes" setup=[Common] begin
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(TorusEvol.CTMC([0.5, 0.5], [-1.0 1.0; 1.0 -1.0]),),
                             (TorusEvol.CTMC([0.8, 0.2], [-0.4 0.4; 1.6 -1.6]),)])
    process = SequenceProcess(TKF92(λ=0.5, μ=1.0, r=0.3), regimes)
    ts = [0.3, 1.2]
    n = 20_000
    star = stardist(process, ts)
    stars = [rand(star) for _ in 1:n]
    masked(sequence) = RegimeSequence(Vector{Union{Int,Missing}}(missing, length(sequence)), sequence.coordinates)
    frequencies(samples) = foldl((counts, sample) -> (counts[sample] = get(counts, sample, 0) + 1; counts), samples; init=Dict{eltype(samples),Int}())
    for samples in (stars, [masked.(descendants) for descendants in stars])
        for (descendants, count) in first(sort(collect(frequencies(samples)); by=last, rev=true), 20)
            p = exp(logpdf(star, descendants))
            @test count / n ≈ p atol=5sqrt(p * (1 - p) / n)
        end
    end
end
