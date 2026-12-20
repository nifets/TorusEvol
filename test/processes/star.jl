@testsnippet Fallbacks begin
    fallback_logpdf(d, ys) = invoke(logpdf, Tuple{TorusEvol.StarDistribution,AbstractVector}, d, ys)
    fallback_posterior(d, ys) = invoke(ancestral_posterior, Tuple{TorusEvol.StarDistribution,AbstractVector}, d, ys)
end

@testitem "stardist CTMC" setup=[Common] begin
    ts = [0.4, 1.0, 2.5]
    substitution = substitution_process(:WAG)
    states = [3, 3, 17]
    P = [TorusEvol.transmat(substitution, t) for t in ts]
    bruteforce = log(sum(probs(statdist(substitution))[x] * prod(P[k][x, states[k]] for k in eachindex(ts)) for x in 1:20))
    @test logpdf(stardist(substitution, ts), states) ≈ bruteforce
    @test logpdf(stardist(substitution, Float64[]), Int[]) ≈ 0 atol=1e-12
    @test sum(probs(ancestral_posterior(stardist(substitution, ts), states))) ≈ 1
end

@testitem "stardist OU" setup=[Common, Fallbacks] begin
    ts = [0.4, 1.0, 2.5]
    ou_iso = OrnsteinUhlenbeck([0.5, -1.0], 1.5, 0.7)
    ys = [rand(transdist(ou_iso, t, [0.0, 0.0])) for t in ts]
    star = stardist(ou_iso, ts; quadrature_rule=Grid(30))
    @test logpdf(star, ys) ≈ fallback_logpdf(star, ys) rtol=1e-8
    @test logpdf(stardist(ou_iso, ts[1:1]), ys[1:1]) ≈ logpdf(statdist(ou_iso), ys[1])

    posterior = ancestral_posterior(star, ys)
    grid = fallback_posterior(star, ys)
    nodes, weights = support(grid), probs(grid)
    grid_mean = sum(w .* x for (x, w) in zip(nodes, weights))
    grid_cov = sum(w .* (x .- grid_mean) * (x .- grid_mean)' for (x, w) in zip(nodes, weights))
    @test mean(posterior) ≈ grid_mean rtol=1e-8
    @test cov(posterior) ≈ grid_cov rtol=1e-8

    ou = OrnsteinUhlenbeck(ou_iso.μ, 2 * 0.7 * 1.5 * Matrix(1.0I, 2, 2), 0.7 * Matrix(1.0I, 2, 2))
    @test fallback_logpdf(stardist(ou, ts; quadrature_rule=Grid(30)), ys) ≈ logpdf(star, ys) rtol=1e-8
end

@testitem "coordinate_stardist factorises over coordinates and transitions" setup=[Common] begin
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(substitution_process(:WAG), substitution_process(:LG)),
                             (substitution_process(:LG), substitution_process(:WAG))])
    ts = [0.3, 0.8, 1.5]
    transitions = TorusEvol.RegimeTransition[TorusEvol.RegimeTransition(TorusEvol.Stay), TorusEvol.RegimeTransition(TorusEvol.Jump, 2), TorusEvol.RegimeTransition(TorusEvol.Stay)]
    descendants = [(3, 7), (12, 1), (3, 9)]
    bruteforce = logsumexp(logpdf(TorusEvol.coordinate_statdist(regimes, 1), x) +
                           sum(logpdf(TorusEvol.coordinate_transdist(regimes, t, x, 1, transition), y)
                               for (t, transition, y) in zip(ts, transitions, descendants))
                           for x in ((a, b) for a in 1:20 for b in 1:20))
    @test logpdf(TorusEvol.coordinate_stardist(regimes, ts, 1, transitions), descendants) ≈ bruteforce
end

@testitem "stardist of a RegimeProcess sums over hidden descendant regimes" setup=[Common] begin
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(TorusEvol.CTMC([0.5, 0.5], [-1.0 1.0; 1.0 -1.0]),),
                             (TorusEvol.CTMC([0.8, 0.2], [-0.4 0.4; 1.6 -1.6]),)])
    ts = [0.3, 1.2]
    coordinates = [(1,), (2,)]
    ancestors = [RegimeState(r, (a,)) for r in 1:2 for a in 1:2]
    bruteforce = logsumexp(logpdf(statdist(regimes), x) +
                           sum(logsumexp(logpdf(transdist(regimes, t, x), RegimeState(r, y)) for r in 1:2)
                               for (t, y) in zip(ts, coordinates))
                           for x in ancestors)
    @test logpdf(stardist(regimes, ts), [RegimeState(missing, y) for y in coordinates]) ≈ bruteforce
end
