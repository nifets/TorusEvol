@testitem "Marginalise closed forms match quadrature" setup=[Common] begin
    generic(d, x, marginalise) = invoke(logpdf, Tuple{MultivariateDistribution,AbstractVector{Union{Missing,Float64}},Marginalise}, d, x, marginalise)
    x = [missing, 0.7]
    wn = WrappedNormal([0.5, -1.0], [1.0 0.3; 0.3 0.8])
    @test logpdf(wn, x, Marginalise()) ≈ generic(wn, x, Marginalise(Grid(200))) rtol=1e-8
    normal = MvNormal([0.5, -1.0], [1.0 0.3; 0.3 0.8])
    @test logpdf(normal, x, Marginalise()) ≈ generic(normal, x, Marginalise(Grid(30))) rtol=1e-8
end

@testitem "Marginalise integrates hidden angles of a diffusion transition" setup=[Common] begin
    transition = transdist(WrappedDiffusion(-1.0, -0.8, 1.0, 1.0, 1.0, 1.0, 0.5), 0.5, [0.2, 0.3])
    integrated = integrate(φ -> pdf(transition, [only(φ), 0.4]), TorusEvol.PeriodicInterval(-π, π), Grid(200))
    @test logpdf(transition, [missing, 0.4], Marginalise()) ≈ log(integrated) rtol=1e-8
end

@testitem "Marginalise sums missing regimes and coordinates" setup=[Common] begin
    regimes = RegimeProcess(switching_regimes([0.3, 0.7], 0.7),
                            [(substitution_process(:WAG), WrappedDiffusion(-1.0, -0.8, 1.0, 1.0, 1.0, 1.0, 0.5)),
                             (substitution_process(:LG), WrappedDiffusion(-2.0, 2.2, 1.0, 3.0, 1.0, 2.0, 0.5))])
    stationary = statdist(regimes)
    angles = [0.3, -0.5]
    bruteforce = logsumexp(logpdf(stationary, RegimeState(regime, (aa, angles))) for regime in 1:2 for aa in 1:20)
    @test logpdf(stationary, RegimeState(missing, (missing, angles)), Marginalise()) ≈ bruteforce
end
