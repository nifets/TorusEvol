@testitem "marginal gives the distribution of projected paths" setup=[Common] begin
    model = AlignmentHMM(TKF92(λ=1.0, μ=1.1, r=0.4), [0.7, 0.3])
    observed = (2, 3)
    observed_model = marginal(model, observed)
    project(path) = ObservedState{eltype(path),length(observed)}[ObservedState(state, observed) for state in path if any(TorusEvol.column(ObservedState(state, observed)))]
    n = 20_000
    paths = [rand(model) for _ in 1:n]
    @test all(sequence_lengths(Alignment(project(path))) == sequence_lengths(Alignment(path))[collect(observed)] for path in paths)
    projected = project.(paths)
    counts = foldl((counts, path) -> (counts[path] = get(counts, path, 0) + 1; counts), projected; init=Dict{eltype(projected),Int}())
    for (path, count) in first(sort(collect(counts); by=last, rev=true), 20)
        p = exp(logpdf(observed_model, path))
        @test count / n ≈ p atol=5sqrt(p * (1 - p) / n)
    end
    @test marginal(model, (1, 2, 3)).transitions ≈ model.transitions
end

@testitem "PathConditional recovers paths from their projection" setup=[Common] begin
    model = AlignmentHMM(TKF92(λ=1.0, μ=1.1, r=0.4), [0.7, 0.3])
    observed = (2, 3)
    observed_model = marginal(model, observed)
    n = 20_000
    draws = map(1:n) do _
        observed_path = rand(observed_model)
        d = PathConditional(model, observed, observed_path)
        (observed_path, d, rand(d))
    end
    @test all(logpdf(observed_model, observed_path) + logpdf(d, path) ≈ logpdf(model, path) for (observed_path, d, path) in draws)
    paths = last.(draws)
    counts = foldl((counts, path) -> (counts[path] = get(counts, path, 0) + 1; counts), paths; init=Dict{eltype(paths),Int}())
    for (path, count) in first(sort(collect(counts); by=last, rev=true), 20)
        p = exp(logpdf(model, path))
        @test count / n ≈ p atol=5sqrt(p * (1 - p) / n)
    end
end
