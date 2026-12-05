@testsnippet Regimes begin
    helix = (substitution_process(:WAG), WrappedDiffusion(-1.0, -0.8, 1.0, 1.0, 1.0, 1.0, 0.5))
    sheet = (substitution_process(:WAG; r=2.0), WrappedDiffusion(-2.0, 2.2, 1.0, 3.0, 1.0, 2.0, 0.5))
    site_statistics = [[x -> x.regime == regime for regime in 1:2];
                       [x -> x.coordinates[1] == state for state in (1, 8, 14)];
                       [x -> cos(x.coordinates[2][1]), x -> sin(x.coordinates[2][2]), x -> cos(x.coordinates[2][1] - x.coordinates[2][2])]]
end

@testitem "product process" setup=[Common, Regimes] begin
    product = ProductProcess(helix...)
    x = rand(statdist(product))
    @test logpdf(statdist(product), x) ≈ logpdf(statdist(helix[1]), x.coordinates[1]) + logpdf(statdist(helix[2]), x.coordinates[2])
    @test logpdf(transdist(product, 0.5, x), x) ≈
          logpdf(transdist(helix[1], 0.5, x.coordinates[1]), x.coordinates[1]) + logpdf(transdist(helix[2], 0.5, x.coordinates[2]), x.coordinates[2])
end

@testitem "frozen regimes properties" setup=[Common, Properties, Regimes] tags=[:property, :slow] begin
    frozen = RegimeProcess(frozen_regimes([0.3, 0.7]), [helix, sheet])
    test_process(frozen; statistics=site_statistics, ts=(0.5, 2.0), rule=Grid(40), grid=Grid(40),
                 converges=false, semigroup_rtol=0.15)
end

@testitem "switching regimes properties" setup=[Common, Properties, Regimes] tags=[:property, :slow] begin
    switching = RegimeProcess(switching_regimes([0.3, 0.7], 0.7), [helix, sheet])
    test_process(switching; statistics=site_statistics, ts=(0.5, 2.0), rule=Grid(40), grid=Grid(40),
                 semigroup_rtol=0.15)
end

@testitem "instant switching is stationary" setup=[Common, Properties, Regimes] begin
    instant = RegimeProcess(switching_regimes([0.3, 0.7], 1e6), [helix, sheet])
    x = rand(statdist(instant))
    nodes, _ = quadrature(Grid(10), domain(instant))
    @test batchlogpdf(transdist(instant, 0.5, x), nodes) ≈ batchlogpdf(statdist(instant), nodes)
    @test_throws DimensionMismatch RegimeProcess(frozen_regimes([1.0]), [helix, sheet])
end

@testitem "regime primitives recompose transdist" setup=[Common, Regimes] begin
    process = RegimeProcess(switching_regimes([0.3, 0.7], 0.7), [helix, sheet])
    t = 0.5
    x, y = rand(statdist(process)), rand(statdist(process))
    (; regime, coordinates) = x
    transitions = TorusEvol.regime_transdist(process, t, regime)
    @test sum(probs(transitions)) ≈ 1
    recomposed = sum(pdf(transitions, transition) *
                     pdf(TorusEvol.coordinate_transdist(process, t, coordinates, regime, transition), y.coordinates)
                     for transition in support(transitions) if TorusEvol.destination(regime, transition) == y.regime)
    @test recomposed ≈ pdf(transdist(process, t, x), y)
end
