@testitem "WrappedDiffusion properties" setup=[Common, Properties, TorusHelpers] tags=[:property] begin
    for process in (WrappedDiffusion(0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.5),
                    WrappedDiffusion(0.5, -1.0, 1.0, 3.0, 1.0, 2.0, 0.5))
        test_process(process; statistics=torus_statistics(process), semigroup_rtol=0.15)
        test_periodic(statdist(process))
        test_periodic(transdist(process, 0.5, rand(statdist(process))))
        test_concentrates(process)
    end
end

@testitem "WrappedDiffusion drift and covariance" setup=[Common] begin
    for process in (WrappedDiffusion(0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.5),
                    WrappedDiffusion(0.5, -1.0, 1.0, 3.0, 1.0, 2.0, 0.5))
        for t in (0.01, 0.5, 3.0, 1e4)
            @test TorusEvol.drift_coefficient(process, t) ≈ exp(-t * process.A)
        end
        @test Matrix(process.statcov) ≈ 0.5 * inv(process.A) * Matrix(process.Σ)
    end
    repeated = WrappedDiffusion([0.0, 0.0], [1.0 0.0; 0.0 1.0], [1.0 0.0; 0.0 1.0])
    @test TorusEvol.drift_coefficient(repeated, 0.5) ≈ exp(-0.5 * repeated.A)
    @test_throws ArgumentError WrappedDiffusion(0.0, 0.0, -1.0, 1.0, 1.0, 1.0, 0.5)
    @test_throws ArgumentError WrappedDiffusion(0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0)
end

@testitem "WrappedDiffusion drift coefficient is differentiable at a repeated drift eigenvalue" setup=[Common] begin
    using DifferentiationInterface, ForwardDiff, FiniteDifferences
    f(θ) = sum(TorusEvol.drift_coefficient(WrappedDiffusion(θ...), 0.7))
    θ = [-1.5, 1.0, 1.4, 1.6, 0.8, 0.8, 0.0]
    @test gradient(f, AutoForwardDiff(), θ) ≈ grad(central_fdm(5, 1), f, θ)[1] rtol=1e-6
end

@testitem "WrappedDiffusion batched transition logpdf is differentiable in the diffusion parameters and time" setup=[Common] begin
    using DifferentiationInterface, ForwardDiff, FiniteDifferences
    X = [3.0 -3.1 0.2; -2.9 3.05 -1.0]
    f(θ) = sum(logpdf(transdist(WrappedDiffusion(θ[1:7]...), θ[8], [3.1, -3.0]), X))
    θ = [-1.5, 1.0, 1.4, 1.6, 0.8, 0.8, 0.3, 0.7]
    @test gradient(f, AutoForwardDiff(), θ) ≈ grad(central_fdm(5, 1), f, θ)[1] rtol=1e-6
end

@testitem "WrappedDiffusion transition density near the ±π boundary matches a sum over windings" setup=[Common] begin
    process = WrappedDiffusion(-1.5, 1.0, 1.4, 1.6, 0.8, 0.8, 0.0)
    windings = [2π .* [a, b] for a in -6:6, b in -6:6]
    function winding_sum(t, x₀, y)
        B = TorusEvol.drift_coefficient(process, t)
        Γ = Matrix(TorusEvol.transition_covariance(process, t))
        stationary = TorusEvol.unwrapped(statdist(process))
        weights = [pdf(stationary, x₀ .+ k) for k in windings]
        return log(sum(weight * sum(pdf(MvNormal(mean(process) .+ B * (x₀ .+ k .- mean(process)), Γ), y .+ j) for j in windings)
                       for (weight, k) in zip(weights ./ sum(weights), windings)))
    end
    x₀ = [3.0, -3.0]
    ys = [[a, b] for a in (-3.1, -2.8, 2.9, 3.1) for b in (-3.1, 2.9, 3.1)]
    expected = [winding_sum(t, x₀, y) for t in (0.05, 0.4), y in ys]
    @test [logpdf(transdist(process, t, x₀), y) for t in (0.05, 0.4), y in ys] ≈ expected rtol=1e-9
end

@testitem "ResettingProcess properties" setup=[Common, Properties, TorusHelpers] tags=[:property] begin
    process = TorusEvol.resetting(WrappedDiffusion(0.5, -1.0, 1.0, 3.0, 1.0, 2.0, 0.5), 0.7)
    test_process(process; statistics=torus_statistics(process), semigroup_rtol=0.15)
    test_periodic(transdist(process, 0.5, rand(statdist(process))))
    test_concentrates(process)
end

@testitem "ResettingProcess limits and joint" setup=[Common] begin
    raw = WrappedDiffusion(0.5, -1.0, 1.0, 3.0, 1.0, 2.0, 0.5)
    process = TorusEvol.resetting(raw, 0.7)
    nodes, _ = quadrature(domain(raw))
    x₀ = [1.0, -1.0]
    @test logpdf(transdist(TorusEvol.resetting(raw, 0.0), 0.5, x₀), nodes) ≈ logpdf(transdist(raw, 0.5, x₀), nodes)
    @test logpdf(transdist(TorusEvol.resetting(raw, 1e6), 0.5, x₀), nodes) ≈ logpdf(statdist(raw), nodes)

    stat = statdist(raw)
    X, Y = rand(stat, 5), rand(stat, 4)
    joint = zeros(5, 4); jointlogpdf!(joint, process, 0.5, X, Y)
    @test joint ≈ [logpdf(stat, y) + logpdf(transdist(process, 0.5, y), x) for x in eachcol(X), y in eachcol(Y)]
end
