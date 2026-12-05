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
    complete = findfirst(y -> y isa Union{Real,AbstractVector} && !any(ismissing, y), descendants)
    if length(descendants) == 2 && !isnothing(complete)
        ancestor = identity.(descendants[complete])
        return logpdf(statdist(d.process), ancestor) + logpdf(transdist(d.process, sum(d.ts), ancestor), descendants[3 - complete], marginalise)
    end
    return logsumexp(last(ancestral_logjoint(d, descendants)))
end

function ancestral_posterior(d::StarDistribution, descendants::AbstractVector)
    nodes, logps = ancestral_logjoint(d, descendants)
    return LabelledCategorical(nodes, softmax(logps))
end

transdist_logpdfs(p::AbstractProcess, t::Real, nodes::AbstractVector, observations::AbstractVector, marginalise::Marginalise) =
    (transdists = [transdist(p, t, node) for node in nodes];
     Float64[logpdf(d,y,marginalise) for d in transdists, y in observations])

function transdist_logpdfs(p::AbstractProcess, t::Real, nodes::AbstractVector, observations::AbstractVector{<:Union{Real,AbstractVector{<:Real}}}, ::Marginalise)
    isempty(observations) && return zeros(length(nodes), 0)
    logpdfs = jointlogpdf!(zeros(length(observations), length(nodes)), p, t, stack(observations), stack(nodes))
    return permutedims(logpdfs .- [logpdf(statdist(p), node) for node in nodes]')
end

struct StarQuadrature{W<:AbstractVector{<:Real}, L<:AbstractVector{<:AbstractMatrix{<:Real}}}
    ancestor_weights::W
    transdist_logpdfs::L
end

function StarQuadrature(p::AbstractProcess, ts::AbstractVector{<:Real}, descendants::AbstractVector{<:AbstractVector}; quadrature_rule::QuadratureRule=Grid())
    points, weights = quadrature(quadrature_rule, domain(p))
    nodes = collect(eachpoint(points))
    ancestor_weights = [w * pdf(statdist(p), node) for (node, w) in zip(nodes, weights)]
    marginalise = Marginalise(quadrature_rule)
    return StarQuadrature(ancestor_weights,
        [transdist_logpdfs(p, t, nodes, observations, marginalise) for (t, observations) in zip(ts, descendants)])
end

function stardist_logpdfs(q::StarQuadrature, descendants::AbstractVector{Int})
    logpdfs = q.transdist_logpdfs[descendants]
    scales = [[isfinite(m) ? m : 0.0 for m in vec(maximum(l; dims=1, init=-Inf))] for l in logpdfs]
    pdfs = [exp.(l .- s') for (l, s) in zip(logpdfs, scales)]
    return [log(sum(w * prod(pdf[n, i] for (pdf, i) in zip(pdfs, Tuple(sites)); init=1.0)
        for (n, w) in enumerate(q.ancestor_weights))) + sum(s[i] for (s, i) in zip(scales, Tuple(sites)); init=0.0)
        for sites in CartesianIndices(Tuple(size.(logpdfs, 2)))]
end

function stardist_logpdfs(d::StarDistribution, sites::AbstractVector)
    marginalise = Marginalise(d.quadrature_rule)
    isempty(sites) && return fill(0.0)
    length(sites) == 1 && return [logpdf(statdist(d.process), y, marginalise) for y in only(sites)]
    length(sites) == 2 || return stardist_logpdfs(StarQuadrature(d.process, d.ts, sites; d.quadrature_rule), collect(eachindex(sites)))
    first_sites, second_sites = sites
    observed(y) = !any(ismissing, y)
    rows, other_rows = findall(observed, first_sites), findall(!observed, first_sites)
    cols, other_cols = findall(observed, second_sites), findall(!observed, second_sites)
    pulley(ancestors, others) = [logpdf(statdist(d.process), y) for y in ancestors] .+ transdist_logpdfs(d.process, sum(d.ts), ancestors, others, marginalise)
    complete(sites) = [identity.(y) for y in sites]
    table = zeros(length(first_sites), length(second_sites))
    isempty(rows) || (table[rows, :] .= pulley(complete(first_sites[rows]), second_sites))
    isempty(other_rows) || isempty(cols) || (table[other_rows, cols] .= permutedims(pulley(complete(second_sites[cols]), first_sites[other_rows])))
    isempty(other_rows) || isempty(other_cols) ||
        (table[other_rows, other_cols] .= stardist_logpdfs(StarQuadrature(d.process, d.ts, [first_sites[other_rows], second_sites[other_cols]]; d.quadrature_rule), [1, 2]))
    return table
end
