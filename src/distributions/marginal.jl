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

function Distributions.logpdf(d::MultivariateDistribution, x::AbstractVector{Union{Missing,T}}, marginalise::Marginalise) where {T<:Real}
    observed, hidden = findall(!ismissing, x), findall(ismissing, x)
    isempty(observed) && return 0.0
    isempty(hidden) && return logpdf(d, T.(x))
    nodes, weights = quadrature(marginalise.quadrature_rule, domain(d, hidden))
    completed(values) = (y = zeros(T, length(x)); y[observed] .= x[observed]; y[hidden] .= values; y)
    return logsumexp(log(weight) + logpdf(d, completed(node)) for (node, weight) in zip(eachpoint(nodes), weights))
end
