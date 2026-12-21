@testsnippet UninformativeEmissions begin
    using TorusEvol: ULogarithmic
    struct UninformativeEmissions <: TorusEvol.ColumnEmissions{ULogarithmic{Float64}} end
    Distributions.pdf(::UninformativeEmissions, s, positions) = one(ULogarithmic{Float64})
end

@testitem "AlignmentPosterior evidence gives length marginals" setup=[Common, UninformativeEmissions] begin
    tkf = TKF92(λ=0.5, μ=1.0, r=0.4)
    model = AlignmentHMM(tkf, [0.7])
    posterior = AlignmentPosterior(model, UninformativeEmissions(), (40, 40))
    joint = float.(posterior.forward_matrix[:, :, end])
    stationary = TorusEvol.length_statdist(tkf)
    @test sum(joint) ≈ 1 atol=1e-5
    @test vec(sum(joint; dims=2))[1:11] ≈ pdf.(stationary, 0:10) atol=1e-6
    @test vec(sum(joint; dims=1))[1:11] ≈ pdf.(stationary, 0:10) atol=1e-6
end

@testitem "AlignmentPosterior samples the conditioned prior" setup=[Common, UninformativeEmissions] begin
    model = AlignmentHMM(TKF92(λ=1.0, μ=1.1, r=0.4), [0.7])
    posterior = AlignmentPosterior(model, UninformativeEmissions(), (3, 2))
    n = 20_000
    paths = [rand(posterior) for _ in 1:n]
    @test all(sequence_lengths(Alignment(path)) == [3, 2] for path in paths)
    counts = foldl((counts, path) -> (counts[path] = get(counts, path, 0) + 1; counts), paths; init=Dict{eltype(paths),Int}())
    for (path, count) in first(sort(collect(counts); by=last, rev=true), 20)
        p = exp(logpdf(model, path) - TorusEvol.log_evidence(posterior))
        @test count / n ≈ p atol=5sqrt(p * (1 - p) / n)
    end
end

@testitem "AlignmentHMM logpdf matches sampling frequencies" setup=[Common] begin
    model = AlignmentHMM(TKF92(λ=1.0, μ=1.1, r=0.4), [0.7])
    n = 20_000
    paths = [rand(model) for _ in 1:n]
    counts = foldl((counts, path) -> (counts[path] = get(counts, path, 0) + 1; counts), paths; init=Dict{eltype(paths),Int}())
    for (path, count) in first(sort(collect(counts); by=last, rev=true), 20)
        p = exp(logpdf(model, path))
        @test count / n ≈ p atol=5sqrt(p * (1 - p) / n)
    end
end
