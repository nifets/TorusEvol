@testitem "SequenceProcess stardist logpdf matches the per-column star with hidden regimes and missing angles" setup=[Common, ColumnReference] begin
    struct ReferenceColumnEmissions{P,T,S,M,Q} <: TorusEvol.ColumnEmissions{ULogarithmic{Float64}}
        process::P
        ts::T
        sequences::S
        model::M
        quadrature_rule::Q
    end
    Distributions.pdf(e::ReferenceColumnEmissions, s, positions) =
        exp(ULogarithmic, column_logpdf(e.process, e.ts, e.sequences, e.model.states[s], positions; e.quadrature_rule))
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(substitution_process(:WAG), TorusEvol.resetting(WrappedDiffusion(-1.5, 1.0, 1.4, 1.6, 0.8, 0.8, 0.0), 0.5)),
                             (substitution_process(:LG), TorusEvol.resetting(WrappedDiffusion(1.0, -0.5, 1.0, 1.2, 1.0, 0.7, 0.2), 0.5))])
    process = SequenceProcess(TKF92(λ=0.5, μ=0.55, r=0.3), regimes)
    ts = [0.3, 1.2]
    quadrature_rule = Grid(8)
    star = stardist(process, ts; quadrature_rule)
    model = TorusEvol.marginal(TorusEvol.AlignmentHMM(process.indel_model, regimes, ts), (2, 3))
    hidden(sequence) = RegimeSequence(Union{Int,Missing}[isodd(i) ? missing : r for (i, r) in enumerate(sequence.regimes)],
                                      [(c, Union{Missing,Float64}[isodd(i) ? missing : x[1], x[2]]) for (i, (c, x)) in enumerate(sequence.coordinates)])
    samples = first(filter(descendants -> all(length.(descendants) .>= 3), [rand(star) for _ in 1:50]), 2)
    for descendants in samples, sequences in (descendants, hidden.(descendants))
        emissions = ReferenceColumnEmissions(regimes, ts, sequences, model, quadrature_rule)
        @test logpdf(star, sequences) ≈ TorusEvol.log_evidence(AlignmentPosterior(model, emissions, Tuple(length.(sequences))))
    end
end

@testitem "SequenceProcess transdist preserves statdist" setup=[Common] begin
    tkf = TKF92(λ=1.0, μ=1.1, r=0.4)
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(substitution_process(:WAG),), (substitution_process(:LG),)])
    process = SequenceProcess(tkf, regimes)
    stationary = TorusEvol.length_statdist(tkf)
    n = 5_000
    descendants = [rand(transdist(process, 0.5, rand(statdist(process)))) for _ in 1:n]
    lengths = length.(descendants)
    for k in 0:5
        p = pdf(stationary, k)
        @test mean(==(k), lengths) ≈ p atol=5sqrt(p * (1 - p) / n)
    end
    descendant_regimes = [site.regime for descendant in descendants for site in descendant]
    weights = probs(TorusEvol.regime_statdist(regimes))
    @test [mean(==(r), descendant_regimes) for r in 1:2] ≈ weights atol=0.02
end

@testitem "SequenceProcess transdist at small t keeps the ancestor" setup=[Common] begin
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(substitution_process(:WAG),), (substitution_process(:LG),)])
    process = SequenceProcess(TKF92(λ=1.0, μ=1.1, r=0.4), regimes)
    ancestors = [rand(statdist(process)) for _ in 1:200]
    @test mean(rand(transdist(process, 1e-6, ancestor)) == ancestor for ancestor in ancestors) > 0.99
end

@testitem "SequenceProcess stardist logpdf matches its simulated frequencies with observed and hidden regimes" setup=[Common] begin
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0),
                            [(TorusEvol.CTMC([0.5, 0.5], [-1.0 1.0; 1.0 -1.0]),),
                             (TorusEvol.CTMC([0.8, 0.2], [-0.4 0.4; 1.6 -1.6]),)])
    process = SequenceProcess(TKF92(λ=0.5, μ=1.0, r=0.3), regimes)
    ts = [0.3, 1.2]
    n = 20_000
    star = stardist(process, ts)
    stars = [rand(star) for _ in 1:n]
    masked(sequence) = RegimeSequence(Vector{Union{Int,Missing}}(missing, length(sequence)), sequence.coordinates)
    frequencies(samples) = foldl((counts, sample) -> (counts[sample] = get(counts, sample, 0) + 1; counts), samples; init=Dict{eltype(samples),Int}())
    for samples in (stars, [masked.(descendants) for descendants in stars])
        for (descendants, count) in first(sort(collect(frequencies(samples)); by=last, rev=true), 20)
            p = exp(logpdf(star, descendants))
            @test count / n ≈ p atol=5sqrt(p * (1 - p) / n)
        end
    end
end

@testitem "rand_with_alignment draws descendants consistent with its alignment path" setup=[Common] begin
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 1.0), [(substitution_process(:WAG),), (substitution_process(:LG),)])
    star = stardist(SequenceProcess(TKF92(λ=0.9, μ=1.0, r=0.6), regimes), [0.4, 0.9, 1.3])
    for _ in 1:200
        (; alignment_path, ancestor, descendants) = TorusEvol.rand_with_alignment(star)
        @test [length(ancestor); length.(descendants)] == TorusEvol.sequence_lengths(TorusEvol.Alignment(alignment_path))
        for (branch, descendant) in enumerate(descendants)
            states = filter(state -> TorusEvol.column(state)[branch + 1], alignment_path)
            expected = [state.link.ancestor ? TorusEvol.destination(state.regimes[1], state.regimes[2][branch]) : TorusEvol.inserted_regime(state.regimes, branch)
                        for state in states]
            @test descendant.regimes == expected
        end
    end
end

@testitem "SequenceProcess stardist logpdf is differentiable in the site parameters" setup=[Common] begin
    using DifferentiationInterface, ForwardDiff, FiniteDifferences
    function star(θ)
        t₁, t₂, reset, μ_𝜙, σ_𝜙 = θ
        regimes = RegimeProcess(switching_regimes([0.6, 0.4], 0.7),
                                [(substitution_process(:WAG), ResettingProcess(WrappedDiffusion(μ_𝜙, -0.7, σ_𝜙, 0.6, 1.0, 1.0, 0.3), reset)),
                                 (substitution_process(:LG), ResettingProcess(WrappedDiffusion(-2.1, 2.3, 0.7, 0.7, 1.0, 1.0, -0.3), 0.5))])
        return stardist(SequenceProcess(TKF92(λ=0.5, μ=0.6, r=0.4), regimes), [t₁, t₂]; quadrature_rule=Grid(20))
    end
    θ = [0.3, 0.8, 0.5, -1.1, 0.6]
    descendants = first(filter(sequences -> all(3 .<= length.(sequences) .<= 8), [rand(star(θ)) for _ in 1:100]))
    f(θ) = logpdf(star(θ), descendants)
    @test gradient(f, AutoForwardDiff(), θ) ≈ grad(central_fdm(5, 1), f, θ)[1] rtol=1e-6
end

@testitem "SequenceProcess log evidence rrule matches finite differences" setup=[Common] begin
    using Zygote, FiniteDifferences
    regimes = RegimeProcess(switching_regimes([0.6, 0.4], 0.7),
                            [(substitution_process(:WAG), ResettingProcess(WrappedDiffusion(-1.1, -0.7, 0.6, 0.6, 1.0, 1.0, 0.3), 0.5)),
                             (substitution_process(:LG), ResettingProcess(WrappedDiffusion(-2.1, 2.3, 0.7, 0.7, 1.0, 1.0, -0.3), 0.5))])
    process = SequenceProcess(TKF92(λ=0.5, μ=0.6, r=0.4), regimes)
    ts = [0.3, 0.8]
    descendants = first(filter(sequences -> all(3 .<= length.(sequences) .<= 8), [rand(stardist(process, ts)) for _ in 1:100]))
    model = TorusEvol.marginal(TorusEvol.AlignmentHMM(process.indel_model, regimes, ts), (2, 3))
    columns = TorusEvol.column_emissions(process, ts, descendants, model; quadrature_rule=Grid(20)).columns
    using TorusEvol: ULogarithmic
    scaled(pdfs, logscale) = map(pdf -> pdf * exp(ULogarithmic, logscale), pdfs)
    emissions(θ) = TorusEvol.RegimeColumnEmissions([TorusEvol.RegimeColumnEmission(column.stayed, scaled(column.stardist_pdfs, θ[1]),
                                                    [(d, scaled(pdfs, θ[2])) for (d, pdfs) in column.statdist_pdfs])
                                                   for column in columns])
    f(θ) = TorusEvol.log_evidence(model, emissions(θ), Tuple(length.(descendants)))
    θ = [0.0, 0.0]
    @test only(Zygote.gradient(f, θ)) ≈ grad(central_fdm(5, 1), f, θ)[1] rtol=1e-6
end
