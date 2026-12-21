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

function Distributions.logpdf(d::StarDistribution, descendants::AbstractVector)
    marginalise = Marginalise(d.quadrature_rule)
    isempty(descendants) && return 0.0
    length(descendants) == 1 && return logpdf(statdist(d.process), only(descendants), marginalise)
    if length(descendants) == 2 && all(y -> y isa Union{Missing,Real,AbstractVector}, descendants)
        ancestor, other = sort(descendants; by=y -> y isa Missing ? typemax(Int) : count(ismissing, y))
        ancestor isa Missing && return logpdf(statdist(d.process), other, marginalise)
        pulley(x) = logpdf(statdist(d.process), x) + logpdf(transdist(d.process, sum(d.ts), x), other, marginalise)
        ancestor isa Real && return pulley(ancestor)
        return marginal_logpdf(pulley, statdist(d.process), ancestor, marginalise)
    end
    return logsumexp(last(ancestral_logjoint(d, descendants)))
end

function ancestral_posterior(d::StarDistribution, descendants::AbstractVector)
    nodes, logps = ancestral_logjoint(d, descendants)
    return LabelledCategorical(nodes, softmax(logps))
end

transdist_logpdfs(p::AbstractProcess, t::Real, nodes::AbstractVector, observations::AbstractVector, marginalise::Marginalise) =
    (transdists = [transdist(p, t, node) for node in nodes];
     [logpdf(d,y,marginalise) for d in transdists, y in observations])

function transdist_logpdfs(p::AbstractProcess, t::Real, nodes::AbstractVector, observations::AbstractVector{<:Union{Real,AbstractVector{<:Real}}}, ::Marginalise)
    T = typeof(logpdf(transdist(p, t, first(nodes)), first(nodes)))
    isempty(observations) && return zeros(T, length(nodes), 0)
    logpdfs = jointlogpdf!(zeros(T, length(observations), length(nodes)), p, t, stack(observations), stack(nodes))
    return permutedims(logpdfs .-= [logpdf(statdist(p), node) for node in nodes]')
end

struct StarQuadrature{W<:AbstractVector, P<:AbstractVector{<:AbstractMatrix}}
    ancestor_weights::W
    transdist_pdfs::P
end

function StarQuadrature(p::AbstractProcess, ts::AbstractVector{<:Real}, observations::AbstractVector{<:AbstractVector}; quadrature_rule::QuadratureRule=Grid())
    points, weights = quadrature(quadrature_rule, domain(p))
    nodes = collect(eachpoint(points))
    ancestor_weights = [exp(ULogarithmic, log(w) + logpdf(statdist(p), node)) for (node, w) in zip(nodes, weights)]
    marginalise = Marginalise(quadrature_rule)
    return StarQuadrature(ancestor_weights,
        [exp.(ULogarithmic, transdist_logpdfs(p, t, nodes, descendant_observations, marginalise)) for (t, descendant_observations) in zip(ts, observations)])
end

node_weights(q::StarQuadrature, descendants, observation_indices) =
    broadcast(*, q.ancestor_weights, (view(q.transdist_pdfs[d], :, i) for (d, i) in zip(descendants, observation_indices))...)

stardist_pdfs(q::StarQuadrature, node_weights::AbstractMatrix, descendant) = node_weights * q.transdist_pdfs[descendant]

stardist_pdfs(q::StarQuadrature, descendants::AbstractVector{Int}) =
    [sum(node_weights(q, descendants, Tuple(sites))) for sites in CartesianIndices(Tuple(size.(q.transdist_pdfs[descendants], 2)))]

function stardist_pdfs(d::StarDistribution, sites::AbstractVector)
    marginalise = Marginalise(d.quadrature_rule)
    isempty(sites) && return fill(one(ULogarithmic{Float64}))
    length(sites) == 1 && return [exp(ULogarithmic, logpdf(statdist(d.process), y, marginalise)) for y in only(sites)]
    length(sites) == 2 || return stardist_pdfs(StarQuadrature(d.process, d.ts, sites; d.quadrature_rule), collect(eachindex(sites)))
    first_sites, second_sites = sites
    observed(y) = !(y isa Missing) && !any(ismissing, y)
    rows, other_rows = findall(observed, first_sites), findall(!observed, first_sites)
    ancestors = [identity.(y) for y in first_sites[rows]]
    pulley = isempty(rows) ? zeros(0, length(second_sites)) :
        [logpdf(statdist(d.process), y) for y in ancestors] .+ transdist_logpdfs(d.process, sum(d.ts), ancestors, second_sites, marginalise)
    others = [logpdf(d, [a, b]) for a in first_sites[other_rows], b in second_sites]
    table = zeros(promote_type(eltype(pulley), isempty(others) ? eltype(pulley) : eltype(others)), length(first_sites), length(second_sites))
    table[rows, :] .= pulley
    table[other_rows, :] .= others
    return exp.(ULogarithmic, table)
end
