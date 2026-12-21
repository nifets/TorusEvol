@testsnippet RowConditionalSetup begin
    process = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(substitution_process(:WAG),), (substitution_process(:LG),)])
    tkf = TKF92(λ=0.5, μ=0.6, r=0.3)
    ts = [0.4, 0.9]
    sp = SequenceProcess(tkf, process)
    sequences = rand(stardist(sp, ts))
    while !all(in(2:3), length.(sequences))
        global sequences = rand(stardist(sp, ts))
    end
    star = AlignmentHMM(tkf, process, ts)
    observed = (2, 3)
    posterior = AlignmentPosterior(sp, ts, sequences)
    draw() = rand(PathConditional(star, observed, rand(posterior)))
    present(state, row) = TorusEvol.column(TorusEvol.unobserved(state))[row]
    function observed_positions(path, row)
        observed_path = filter(state -> any(TorusEvol.column(state)), TorusEvol.drop_row.(path, row))
        return TorusEvol.site_positions(observed_path)
    end
    descendant_logpdf(state, positions) =
        column_logpdf(process, ts, sequences, state isa ObservedState ? state : ObservedState(state, observed), positions)
    struct ReferenceRowEmissions{P}
        positions::P
        row::Int
    end
    function reference_positions(e::ReferenceRowEmissions, k, i)
        positions = k == 0 ? (0, 0) : Base.tail(e.positions[k])
        return e.row == 1 ? positions : Base.setindex(positions, i, e.row - 1)
    end
    Distributions.pdf(e::ReferenceRowEmissions, state, k, i) = exp(ULogarithmic, descendant_logpdf(state, reference_positions(e, k, i)))
    n = 3000
    proportions(values) = Dict(value => count(==(value), values) / n for value in unique(values))
end

@testitem "row_conditional of a descendant leaves the alignment posterior invariant" setup=[Common, ColumnReference, RowConditionalSetup] begin
    function move(path)
        constrained = TorusEvol.ConstrainedAlignmentHMM(tkf, process, ts, path, 3)
        conditional = TorusEvol.row_conditional(constrained, path, ReferenceRowEmissions(observed_positions(path, 3), 3), length(sequences[2]))
        return [c.state for c in rand(PathConditional(constrained, (1, 2), rand(conditional)))]
    end
    matches(path) = count(state -> present(state, 2) && present(state, 3), path)
    before, after = proportions(matches.(draw() for _ in 1:n)), proportions(matches.(move(draw()) for _ in 1:n))
    for value in union(keys(before), keys(after))
        @test get(before, value, 0.0) ≈ get(after, value, 0.0) atol=0.04
    end
end

@testitem "row_conditional of the ancestor leaves the alignment posterior invariant" setup=[Common, ColumnReference, RowConditionalSetup] begin
    function move(path)
        constrained = TorusEvol.ConstrainedAlignmentHMM(tkf, process, ts, path, 1)
        conditional = TorusEvol.row_conditional(constrained, path, ReferenceRowEmissions(observed_positions(path, 1), 1), 0)
        return [c.state for c in rand(PathConditional(constrained, (1, 2), rand(conditional)))]
    end
    first_regime_ancestral(path) = count(state -> present(state, 1) && first(state.regimes) == 1, path)
    before, after = proportions(first_regime_ancestral.(draw() for _ in 1:n)), proportions(first_regime_ancestral.(move(draw()) for _ in 1:n))
    for value in union(keys(before), keys(after))
        @test get(before, value, 0.0) ≈ get(after, value, 0.0) atol=0.04
    end
end

@testitem "row_column_emissions matches the reference column_logpdf" setup=[Common, ColumnReference, RowConditionalSetup] begin
    quadrature = TorusEvol.RegimeStarQuadrature(process, ts, sequences)
    for _ in 1:20, row in (1, 3)
        path = draw()
        emissions = TorusEvol.row_column_emissions(quadrature, path, row)
        constrained = TorusEvol.ConstrainedAlignmentHMM(tkf, process, ts, path, row)
        reference = ReferenceRowEmissions(observed_positions(path, row), row)
        observed_path = filter(state -> any(TorusEvol.column(state)), TorusEvol.drop_row.(path, row))
        sites = row == 1 ? (0:0) : (1:length(sequences[2]))
        for state in (c.state for c in constrained.states if c isa TorusEvol.ConstrainedState), k in 0:length(observed_path), i in sites
            projection = TorusEvol.drop_row(state, row)
            (any(TorusEvol.column(projection)) ? k > 0 && projection == observed_path[k] : row != 1) || continue
            @test log(pdf(emissions, state, k, i)) ≈ log(pdf(reference, state, k, i)) atol=1e-8
        end
    end
end

@testitem "row_column_emissions is differentiable in the site parameters" setup=[Common] begin
    using DifferentiationInterface, ForwardDiff, FiniteDifferences
    function regimes(θ)
        reset, μ_𝜙, σ_𝜙 = θ[4:6]
        return RegimeProcess(switching_regimes([0.6, 0.4], 0.7),
                             [(substitution_process(:WAG), ResettingProcess(WrappedDiffusion(μ_𝜙, -0.7, σ_𝜙, 0.6, 1.0, 1.0, 0.3), reset)),
                              (substitution_process(:LG), ResettingProcess(WrappedDiffusion(-2.1, 2.3, 0.7, 0.7, 1.0, 1.0, -0.3), 0.5))])
    end
    θ = [0.3, 0.8, 1.2, 0.5, -1.1, 0.6]
    star = stardist(SequenceProcess(TKF92(λ=0.5, μ=0.6, r=0.4), regimes(θ)), θ[1:3])
    (; alignment_path, descendants) = first(filter(draw -> all(3 .<= length.(draw.descendants) .<= 8),
                                                   [TorusEvol.rand_with_alignment(star) for _ in 1:100]))
    observed_path = filter(state -> any(TorusEvol.column(state)), TorusEvol.drop_row.(alignment_path, 2))
    function f(θ)
        quadrature = TorusEvol.RegimeStarQuadrature(regimes(θ), θ[1:3], descendants; quadrature_rule=Grid(20))
        emissions = TorusEvol.row_column_emissions(quadrature, alignment_path, 2)
        return sum(filter(isfinite, [log(pdf(emissions, state, k, i)) for (k, state) in enumerate(observed_path) for i in eachindex(descendants[1])]))
    end
    @test gradient(f, AutoForwardDiff(), θ) ≈ grad(central_fdm(5, 1), f, θ)[1] rtol=1e-6
end
