struct Marginalise{R<:QuadratureRule}
    quadrature_rule::R
end
Marginalise() = Marginalise(Grid())

domain(d::Distribution, dims::AbstractVector{Int}) = domain(domain(d), dims)
domain(product::DomainSets.ProductDomain, dims::AbstractVector{Int}) =
    DomainSets.ProductDomain(DomainSets.components(product)[dims]...)
domain(gaussian::GaussianDomain, dims::AbstractVector{Int}) = GaussianDomain(marginal(gaussian.reference, dims))

Distributions.logpdf(d::Distribution, x, ::Marginalise) = logpdf(d, x)
Distributions.logpdf(d::Distribution, ::Missing, ::Marginalise) = 0.0

function marginal_logpdf(logdensity, d::Distribution, x::AbstractVector, marginalise::Marginalise)
    observed, hidden = findall(!ismissing, x), findall(ismissing, x)
    isempty(hidden) && return logdensity(identity.(x))
    nodes, weights = quadrature(marginalise.quadrature_rule, domain(d, hidden))
    completed(values) = (y = zeros(nonmissingtype(eltype(x)), length(x)); y[observed] .= x[observed]; y[hidden] .= values; y)
    return logsumexp(log(weight) + logdensity(completed(node)) for (node, weight) in zip(eachpoint(nodes), weights))
end

function Distributions.logpdf(d::MultivariateDistribution, x::AbstractVector{Union{Missing,T}}, marginalise::Marginalise) where {T<:Real}
    all(ismissing, x) && return 0.0
    return marginal_logpdf(y -> logpdf(d, y), d, x, marginalise)
end
