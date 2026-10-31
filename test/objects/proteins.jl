@testitem "ProteinChains round trip" setup=[Common] tags=[:extension] begin
    using ProteinChains
    observed = [(rand(1:20), [2π * rand() - π, 2π * rand() - π], zeros(3)) for _ in 1:30]
    rebuilt = sites(protein_chain(observed))
    @test first.(rebuilt) == first.(observed)
    @test [s[2][1] for s in rebuilt][2:end] ≈ [s[2][1] for s in observed][2:end] atol=1e-6
    @test [s[2][2] for s in rebuilt][1:end-1] ≈ [s[2][2] for s in observed][1:end-1] atol=1e-6
end
