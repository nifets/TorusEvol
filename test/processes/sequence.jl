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
    sites = reduce(vcat, descendants)
    weights = probs(TorusEvol.regime_statdist(regimes))
    @test [mean(==(r), first.(sites)) for r in 1:2] ≈ weights atol=0.02
end

@testitem "SequenceProcess transdist at small t keeps the ancestor" setup=[Common] begin
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(substitution_process(:WAG),), (substitution_process(:LG),)])
    process = SequenceProcess(TKF92(λ=1.0, μ=1.1, r=0.4), regimes)
    ancestors = [rand(statdist(process)) for _ in 1:200]
    @test mean(rand(transdist(process, 1e-6, ancestor)) == ancestor for ancestor in ancestors) > 0.99
end
