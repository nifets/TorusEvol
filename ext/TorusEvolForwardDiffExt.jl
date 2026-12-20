module TorusEvolForwardDiffExt

using TorusEvol, ForwardDiff
using ForwardDiff: Dual, value, partials
using TorusEvol: Distributions, WrappedDiffusionTransition, winding_exponents, unwrapped, lattice, cmod
using TorusEvol.LinearAlgebra: cholesky, logdet, LowerTriangular, ldiv!
using TorusEvol.LogExpFunctions: logsumexp
using TorusEvol.Statistics: mean
import TorusEvol: AlignmentPosterior, AlignmentHMM, ColumnEmissions, log_evidence, posterior_marginals!, expected_logjoint

function log_evidence(model::AlignmentHMM, column_logpdf::ColumnEmissions{D}, lengths::Tuple) where {T,D<:Dual{T,Float64}}
    value_logpdf(s, positions) = value(column_logpdf(s, positions))
    value_model = AlignmentHMM(model.states, value.(model.transitions))
    posterior = AlignmentPosterior(value_model, value_logpdf, lengths)
    (; backward_matrix, transition_counts) = posterior_marginals!(similar(posterior.forward_matrix), posterior, value_logpdf)
    return Dual{T}(posterior.log_evidence, partials(expected_logjoint(model, column_logpdf, posterior, backward_matrix, transition_counts)))
end

function Distributions._logpdf!(r::AbstractArray{<:Dual{T}}, d::WrappedDiffusionTransition, X::AbstractVecOrMat{<:Real}) where {T}
    drift = first(d.driftdists)
    Σ = unwrapped(drift).Σ
    shifts = lattice(drift)
    lower = cholesky(Σ).L
    means = stack(mean.(d.driftdists))
    value_exponents = winding_exponents(LowerTriangular(value.(parent(lower))), value.(means), shifts, value.(d.logweights))
    normaliser = (size(X, 1) * log(2π) + logdet(Σ)) / 2
    whitened_lattice = lower \ shifts
    whitened = similar(means, promote_type(eltype(means), eltype(X)))
    exponent(m, l) = d.logweights[m] - sum(k -> abs2(whitened[k, m] + whitened_lattice[k, l]), axes(whitened, 1)) / 2
    for (i, x) in enumerate(eachcol(X))
        exponents = value_exponents(value.(x))
        log_density = logsumexp(exponents)
        ldiv!(lower, whitened .= cmod.(x .- means))
        score = sum(exp(e - log_density) * exponent(Tuple(index)...)
                    for (index, e) in pairs(IndexCartesian(), exponents) if e - log_density > log(eps()))
        r[i] = Dual{T}(log_density - value(normaliser), partials(score - normaliser))
    end
    return r
end

end
