@testitem "WrappedNormal logpdf, randomised parameters" setup=[Common, Properties, TorusHelpers] begin
    for seed in 1:30
        rng = Xoshiro(TEST_SEED + seed)
        μ = rand(rng, Uniform(-π, π), 2)
        σ = sqrt.(rand(rng, InverseGamma(), 2)) ./ π
        Σ = Hermitian(σ .* rand(rng, LKJ(2, 1.0)) .* σ')
        wn = WrappedNormal(μ, Σ)
        x = rand(rng, Uniform(-π, π), 2, 50)
        expected = accurate_logpdf(wn, x)
        result = similar(expected)
        @test logpdf!(result, wn, x) === result
        @test result ≈ expected atol=1e-12
        test_normalised(wn; atol=1e-4)
    end
end

@testitem "WrappedNormal properties" setup=[Common, Properties, TorusHelpers] begin
    wn = WrappedNormal([0.4, -1.2], [1.2 0.4; 0.4 0.8])
    test_distribution(wn; statistics=torus_statistics(wn))
    test_periodic(wn)
end

@testitem "WrappedNormal lattice tolerance" setup=[Common] begin
    tol = 1e-2
    wn = WrappedNormal([0.4, -1.2], [1.2 0.4; 0.4 0.8]; tol)
    mass = integrate(x -> pdf(wn, x), domain(wn), Grid(300))
    @test 1 - tol - 2e-4 <= mass <= 1 + 2e-4
end

@testitem "WrappedNormal AD" setup=[Common] begin
    using ForwardDiff, FiniteDifferences
    wn = WrappedNormal([0.2, -0.4], [0.8 0.2; 0.2 1.1]; tol=1e-12)
    f = x -> logpdf(wn, x)
    x = [0.2, -0.1]
    @test ForwardDiff.gradient(f, x) ≈ grad(central_fdm(5, 1), f, x)[1] rtol=1e-6
end
