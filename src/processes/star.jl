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
    marginalise = Marginalise(d.quadrature_rule)
    logps = [log(w) + logpdf(statdist(d.process), x) +
             sum(logpdf(transdist(d.process, t, x), y, marginalise) for (t, y) in zip(d.ts, descendants); init=0.0)
             for (x, w) in zip(eachpoint(nodes), weights)]
    return collect(eachpoint(nodes)), logps
end

Distributions.logpdf(d::StarDistribution, descendants::AbstractVector) =
    logsumexp(last(ancestral_logjoint(d, descendants)))

function ancestral_posterior(d::StarDistribution, descendants::AbstractVector)
    nodes, logps = ancestral_logjoint(d, descendants)
    return LabelledCategorical(nodes, softmax(logps))
end

transdist_pdfs(p::AbstractProcess, t::Real, nodes::AbstractVector, observations::AbstractVector, marginalise::Marginalise) =
    (transdists = [transdist(p, t, node) for node in nodes];
     Float64[exp(logpdf(d,y,marginalise)) for d in transdists, y in observations])

struct StarQuadrature{W<:AbstractVector{<:Real}, D<:AbstractVector{<:AbstractMatrix{<:Real}}}
    ancestor_weights::W
    transdist_pdfs::D
end

function StarQuadrature(p::AbstractProcess, ts::AbstractVector{<:Real}, descendants::AbstractVector{<:AbstractVector}; quadrature_rule::QuadratureRule=Grid())
    points, weights = quadrature(quadrature_rule, domain(p))
    nodes = collect(eachpoint(points))
    ancestor_weights = [w * pdf(statdist(p), node) for (node, w) in zip(nodes, weights)]
    marginalise = Marginalise(quadrature_rule)
    return StarQuadrature(ancestor_weights,
        [transdist_pdfs(p, t, nodes, observations, marginalise) for (t, observations) in zip(ts, descendants)])
end

function star_pdfs(q::StarQuadrature, descendants::AbstractVector{Int})
    densities = q.transdist_pdfs[descendants]
    return [sum(w * prod(density[n, i] for (density, i) in zip(densities, Tuple(sites)); init=1.0)
        for (n, w) in enumerate(q.ancestor_weights))
        for sites in CartesianIndices(Tuple(size.(densities, 2)))]
end
