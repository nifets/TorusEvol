struct StarVariate <: VariateForm end

struct StarDistribution{P<:AbstractProcess,T<:AbstractVector{<:Real},R<:QuadratureRule} <: Distribution{StarVariate, ValueSupport}
    process::P
    ts::T
    quadrature_rule::R
end

stardist(p::AbstractProcess, ts::AbstractVector{<:Real}; quadrature_rule::QuadratureRule=Grid()) = StarDistribution(p, ts, quadrature_rule)

function Base.rand(rng::AbstractRNG, d::StarDistribution)
    anc = rand(rng, statdist(d.process))
    return [rand(rng, transdist(d.process, t, anc)) for t in d.ts]
end

function ancestral_logjoint(d::StarDistribution, descendants::AbstractVector)
    nodes, weights = quadrature(d.quadrature_rule, domain(d.process))
    logps = [log(w) + logpdf(statdist(d.process), x) +
             sum(logpdf(transdist(d.process, t, x), y) for (t, y) in zip(d.ts, descendants); init=0.0)
             for (x, w) in zip(eachpoint(nodes), weights)]
    return collect(eachpoint(nodes)), logps
end

Distributions.logpdf(d::StarDistribution, descendants::AbstractVector) =
    logsumexp(last(ancestral_logjoint(d, descendants)))

function Distributions.logpdf(d::StarDistribution{<:IsotropicOU}, descendants::AbstractVector)
    p = d.process
    decays = exp.(-p.A.λ .* d.ts)
    var = p.statcov.value
    cov = var .* (decays * decays')
    cov[diagind(cov)] .= var
    joint = MvNormal(PDMat(Symmetric(cov)))
    return sum(logpdf(joint, getindex.(descendants, i) .- p.μ[i]) for i in eachindex(p.μ))
end

function ancestral_posterior(d::StarDistribution, descendants::AbstractVector)
    nodes, logps = ancestral_logjoint(d, descendants)
    return LabelledCategorical(nodes, softmax(logps))
end

function ancestral_posterior(d::StarDistribution{<:IsotropicOU}, descendants::AbstractVector)
    p = d.process
    decays = exp.(-p.A.λ .* d.ts)
    var = p.statcov.value
    precisions = decays .^ 2 ./ (var .* (1 .- decays .^ 2))
    precision = 1 / var + sum(precisions)
    shift = sum(λ / b .* (y .- p.μ) for (λ, b, y) in zip(precisions, decays, descendants))
    return MvNormal(p.μ .+ shift ./ precision, ScalMat(length(p), 1 / precision))
end
