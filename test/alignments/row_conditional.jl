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
        TorusEvol.column_logpdf(process, ts, sequences, state isa ObservedState ? state : ObservedState(state, observed), positions)
    n = 3000
    proportions(values) = Dict(value => count(==(value), values) / n for value in unique(values))
end

@testitem "row_conditional of a descendant leaves the alignment posterior invariant" setup=[Common, RowConditionalSetup] begin
    function move(path)
        positions = observed_positions(path, 3)
        site_logpdf(state, k, i) = descendant_logpdf(state, (k == 0 ? 0 : positions[k][2], i))
        constrained = TorusEvol.ConstrainedAlignmentHMM(tkf, process, ts, path, 3)
        conditional = TorusEvol.row_conditional(constrained, path, site_logpdf, length(sequences[2]))
        return [c.state for c in rand(PathConditional(constrained, (1, 2), rand(conditional)))]
    end
    matches(path) = count(state -> present(state, 2) && present(state, 3), path)
    before, after = proportions(matches.(draw() for _ in 1:n)), proportions(matches.(move(draw()) for _ in 1:n))
    for value in union(keys(before), keys(after))
        @test get(before, value, 0.0) ≈ get(after, value, 0.0) atol=0.04
    end
end

@testitem "row_conditional of the ancestor leaves the alignment posterior invariant" setup=[Common, RowConditionalSetup] begin
    function move(path)
        positions = observed_positions(path, 1)
        site_logpdf(state, k, i) = descendant_logpdf(state, positions[k][2:3])
        constrained = TorusEvol.ConstrainedAlignmentHMM(tkf, process, ts, path, 1)
        conditional = TorusEvol.row_conditional(constrained, path, site_logpdf, 0)
        return [c.state for c in rand(PathConditional(constrained, (1, 2), rand(conditional)))]
    end
    first_regime_ancestral(path) = count(state -> present(state, 1) && first(state.regimes) == 1, path)
    before, after = proportions(first_regime_ancestral.(draw() for _ in 1:n)), proportions(first_regime_ancestral.(move(draw()) for _ in 1:n))
    for value in union(keys(before), keys(after))
        @test get(before, value, 0.0) ≈ get(after, value, 0.0) atol=0.04
    end
end

@testitem "row_column_logpdf matches the reference column_logpdf" setup=[Common, RowConditionalSetup] begin
    quadrature = TorusEvol.RegimeStarQuadrature(process, ts, sequences)
    for _ in 1:20, row in (1, 3)
        path = draw()
        site_logpdf = TorusEvol.row_column_logpdf(quadrature, path, row)
        constrained = TorusEvol.ConstrainedAlignmentHMM(tkf, process, ts, path, row)
        positions = observed_positions(path, row)
        observed_path = filter(state -> any(TorusEvol.column(state)), TorusEvol.drop_row.(path, row))
        sites = row == 1 ? (0:0) : (1:length(sequences[2]))
        for state in (c.state for c in constrained.states if c isa TorusEvol.ConstrainedState), k in 0:length(observed_path), i in sites
            projection = TorusEvol.drop_row(state, row)
            (any(TorusEvol.column(projection)) ? k > 0 && projection == observed_path[k] : row != 1) || continue
            reference_positions = k == 0 ? (0, 0) : Base.tail(positions[k])
            row == 1 || (reference_positions = Base.setindex(reference_positions, i, row - 1))
            @test site_logpdf(state, k, i) ≈ descendant_logpdf(state, reference_positions) atol=1e-8
        end
    end
end
