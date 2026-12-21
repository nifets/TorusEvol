module TorusEvolForwardDiffExt

using TorusEvol, ForwardDiff
using ForwardDiff: Dual, value, partials
using TorusEvol: Distributions, WrappedDiffusionTransition, winding_exponents, unwrapped, lattice, cmod
using TorusEvol.LinearAlgebra: cholesky, logdet, LowerTriangular, ldiv!
using TorusEvol.LogExpFunctions: logsumexp
using TorusEvol.Statistics: mean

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
