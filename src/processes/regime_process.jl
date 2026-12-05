struct RegimeState{R<:Union{Integer,Missing},C<:Tuple}
    regime::R
    coordinates::C
end

struct RegimeVariate <: VariateForm end

struct RegimeDomain{C<:Tuple}
    regimes::Base.OneTo{Int}
    coordinates::C
end

function quadrature(rule::Grid, d::RegimeDomain)
    nodes, weights = quadrature(rule, d.coordinates)
    return [RegimeState(regime, x) for regime in d.regimes for x in eachpoint(nodes)], repeat(weights, length(d.regimes))
end

integrate(f, d::RegimeDomain, rule::Grid) =
    sum(f(x) * weight for (x, weight) in zip(quadrature(rule, d)...))
integrate(f, d::RegimeDomain, rule::Adaptive) =
    sum(integrate(x -> f(RegimeState(regime, x)), d.coordinates, rule) for regime in d.regimes)

struct RegimeMixture{W<:AbstractVector{<:Real},D<:AbstractVector} <: Distribution{RegimeVariate,ValueSupport}
    logweights::W
    components::D
end

Base.length(d::RegimeMixture) = 1 + length(first(d.components))

Distributions.logpdf(d::RegimeMixture, x::RegimeState) = d.logweights[x.regime] + logpdf(d.components[x.regime], x.coordinates)
Distributions.pdf(d::RegimeMixture, x::RegimeState) = exp(logpdf(d, x))

Distributions.logpdf(d::RegimeMixture, x::RegimeState, marginalise::Marginalise) =
    d.logweights[x.regime] + logpdf(d.components[x.regime], x.coordinates, marginalise)
Distributions.logpdf(d::RegimeMixture, x::RegimeState{Missing}, marginalise::Marginalise) =
    logsumexp(d.logweights .+ [logpdf(component, x.coordinates, marginalise) for component in d.components])

function Base.rand(rng::AbstractRNG, d::RegimeMixture)
    regime = rand(rng, Categorical(exp.(d.logweights)))
    return RegimeState(regime, rand(rng, d.components[regime]))
end
Base.rand(rng::AbstractRNG, d::RegimeMixture, n::Int) = [rand(rng, d) for _ in 1:n]

domain(d::RegimeMixture) = RegimeDomain(eachindex(d.components), domain(first(d.components)))

Distributions.logpdf(d::MixtureModel{TupleVariate}, x::Tuple) =
    logsumexp(log(prior) + logpdf(component, x) for (prior, component) in zip(probs(d), components(d)) if prior > 0)
Distributions.pdf(d::MixtureModel{TupleVariate}, x::Tuple) = exp(logpdf(d, x))
Distributions.logpdf(d::MixtureModel{TupleVariate}, x::Tuple, marginalise::Marginalise) =
    logsumexp(log(prior) + logpdf(component, x, marginalise) for (prior, component) in zip(probs(d), components(d)) if prior > 0)
domain(d::MixtureModel) = domain(first(components(d)))

Base.rand(rng::AbstractRNG, d::MixtureModel{TupleVariate}) = rand(rng, component(d, rand(rng, d.prior)))
Base.rand(rng::AbstractRNG, d::MixtureModel{TupleVariate}, n::Int) = [rand(rng, d) for _ in 1:n]

struct RegimeProcess{C<:CTMC,R<:AbstractVector{<:Tuple}} <: AbstractProcess{RegimeMixture,RegimeMixture}
    regime_chain::C
    regimes::R
    function RegimeProcess(regime_chain::C, regimes::R) where {C,R}
        num_states(regime_chain) == length(regimes) || throw(DimensionMismatch("the regime process components and regimes should match"))
        new{C,R}(regime_chain, regimes)
    end
end

frozen_regimes(weights::AbstractVector) = CTMC(weights ./ sum(weights), zeros(length(weights), length(weights)))

function switching_regimes(weights::AbstractVector, rate::Real)
    normalised = weights ./ sum(weights)
    return CTMC(normalised, rate .* (ones(length(normalised)) * normalised' - I))
end

ProductProcess(processes::AbstractProcess...) = RegimeProcess(frozen_regimes([1.0]), [processes])

num_regimes(p::RegimeProcess) = num_states(p.regime_chain)
num_coords(p::RegimeProcess) = length(first(p.regimes))

coordinate_statdist(regime::Tuple) = TupleProduct(map(statdist, regime))
coordinate_transdist(regime::Tuple, t, x::Tuple) = TupleProduct(map((process, coordinate) -> transdist(process, t, coordinate), regime, x))
struct Stay end
struct Jump
    destination::Int
end

destination(regime::Integer, ::Stay) = regime
destination(regime::Integer, jump::Jump) = jump.destination

coordinate_statdist(p::RegimeProcess, regime) = coordinate_statdist(p.regimes[regime])
coordinate_transdist(p::RegimeProcess, t, x::Tuple, regime::Integer, ::Stay) = coordinate_transdist(p.regimes[regime], t, x)
coordinate_transdist(p::RegimeProcess, t, x::Tuple, regime::Integer, jump::Jump) = coordinate_statdist(p, jump.destination)

regime_statdist(p::RegimeProcess) = statdist(p.regime_chain)
function regime_transdist(p::RegimeProcess, t, regime)
    destinations = probs(transdist(p.regime_chain, t, regime))
    staying = holding_probability(p.regime_chain, t, regime)
    jumps = copy(destinations)
    jumps[regime] = max(jumps[regime] - staying, 0)
    return LabelledCategorical(Union{Stay,Jump}[Stay(); Jump.(eachindex(jumps))], [staying; jumps])
end

statdist(p::RegimeProcess) =
    RegimeMixture(log.(probs(regime_statdist(p))), [coordinate_statdist(regime) for regime in p.regimes])

function transdist(p::RegimeProcess, t, x::RegimeState)
    (; regime, coordinates) = x
    destinations = probs(transdist(p.regime_chain, t, regime))
    staying = holding_probability(p.regime_chain, t, regime)
    components = Distribution{TupleVariate,ValueSupport}[coordinate_statdist(other) for other in p.regimes]
    components[regime] = MixtureModel(
        Distribution{TupleVariate,ValueSupport}[coordinate_transdist(p.regimes[regime], t, coordinates), components[regime]],
        [staying, max(destinations[regime] - staying, 0)] ./ destinations[regime])
    return RegimeMixture(log.(destinations), components)
end

function regime_posterior(p::RegimeProcess, coordinates::Tuple)
    stationary = statdist(p)
    logprobs = [stationary.logweights[r] + logpdf(component, coordinates, Marginalise()) for (r, component) in enumerate(stationary.components)]
    return Categorical(softmax(logprobs))
end

Base.show(io::IO, p::RegimeProcess) =
    print(io, "RegimeProcess(regimes: ", num_regimes(p), ", coords: ", num_coords(p), ", weights: ", probs(regime_statdist(p)), ")")

function stardist_logpdfs(p::RegimeProcess, ts::AbstractVector{<:Real}, sequences::AbstractVector, regime::Integer, descendants::AbstractVector{Int};
                      quadrature_rule::QuadratureRule=Grid())
    axis(values, k) = reshape(values, ntuple(j -> j == k ? length(values) : 1, length(descendants)))
    star = sum(stardist_logpdfs(stardist(process, ts[descendants]; quadrature_rule), [[site.coordinates[c] for site in sequences[d]] for d in descendants])
               for (c, process) in enumerate(p.regimes[regime]))
    pinned = [axis([coalesce(site.regime, regime) == regime ? 0.0 : -Inf for site in sequences[d]], k) for (k, d) in enumerate(descendants)]
    return reduce((table, terms) -> table .+ terms, pinned; init=star)
end

statdist_logpdfs(p::RegimeProcess, sequence, regime::Integer; quadrature_rule::QuadratureRule=Grid()) =
    [coalesce(site.regime, regime) == regime ? logpdf(coordinate_statdist(p, regime), site.coordinates, Marginalise(quadrature_rule)) : -Inf
     for site in sequence]

struct CoordinateStar{P<:RegimeProcess,T<:AbstractVector{<:Real},S<:AbstractVector{<:Union{Stay,Jump}},R<:QuadratureRule} <: Distribution{StarVariate,ValueSupport}
    process::P
    ts::T
    regime::Int
    transitions::S
    quadrature_rule::R
end

coordinate_stardist(p::RegimeProcess, ts::AbstractVector{<:Real}, regime::Integer, transitions::AbstractVector{<:Union{Stay,Jump}};
                    quadrature_rule::QuadratureRule=Grid()) =
    CoordinateStar(p, ts, regime, transitions, quadrature_rule)

function Base.rand(rng::AbstractRNG, d::CoordinateStar)
    ancestor = rand(rng, coordinate_statdist(d.process, d.regime))
    return [rand(rng, coordinate_transdist(d.process, t, ancestor, d.regime, transition))
            for (t, transition) in zip(d.ts, d.transitions)]
end

function Distributions.logpdf(d::CoordinateStar, descendants::AbstractVector{<:Tuple})
    staying = findall(transition -> transition isa Stay, d.transitions)
    jumping = findall(transition -> transition isa Jump, d.transitions)
    stay = sum(logpdf(stardist(process, d.ts[staying]; d.quadrature_rule), getindex.(descendants[staying], c))
               for (c, process) in enumerate(d.process.regimes[d.regime]))
    jump = sum(logpdf(coordinate_statdist(d.process, d.transitions[k].destination), descendants[k], Marginalise(d.quadrature_rule)) for k in jumping; init=0.0)
    return stay + jump
end
